"""Hyperparameter tuning with Optuna (TPE sampler + median pruning), logged to MLflow."""
import logging
import pathlib

import hydra
import mlflow
import optuna
import tensorflow as tf
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras

from flower.data import load_datasets
from flower.model import MlflowEpochLogger, build_model

log = logging.getLogger(__name__)


class OptunaPruningCallback(keras.callbacks.Callback):
    """Report validation accuracy to Optuna each epoch and stop unpromising trials."""

    def __init__(self, trial: optuna.Trial, monitor: str = "val_accuracy"):
        super().__init__()
        self.trial = trial
        self.monitor = monitor

    def on_epoch_end(self, epoch, logs=None):
        """Report the monitored metric and raise TrialPruned if Optuna says so."""
        self.trial.report(float(logs[self.monitor]), step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()


def suggest_params(trial: optuna.Trial, space: DictConfig) -> dict:
    """Sample one set of model hyperparameters from the configured search space."""
    return {
        "learning_rate": trial.suggest_float("learning_rate", *space.learning_rate, log=True),
        "dropout": trial.suggest_float("dropout", *space.dropout),
        "dense_units": trial.suggest_categorical("dense_units", list(space.dense_units)),
        "fine_tune_layers": trial.suggest_categorical(
            "fine_tune_layers", list(space.fine_tune_layers)
        ),
    }


def make_objective(cfg: DictConfig, train_set, val_set, num_classes: int):
    """Create the Optuna objective: train one model, return its best validation accuracy."""

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, cfg.tuning.search_space)
        trial_cfg = OmegaConf.merge(
            cfg, {"model": params, "train": {"epochs": cfg.tuning.epochs_per_trial}}
        )
        keras.utils.set_random_seed(cfg.seed)
        pruned = False
        best = 0.0
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.log_params(params)
            dnn_model = build_model(trial_cfg, num_classes)
            try:
                history = dnn_model.fit(
                    train_set,
                    validation_data=val_set,
                    epochs=trial_cfg.train.epochs,
                    verbose=2,
                    callbacks=[MlflowEpochLogger(), OptunaPruningCallback(trial)],
                )
                best = float(max(history.history["val_accuracy"]))
                mlflow.log_metric("best_val_accuracy", best)
            except optuna.TrialPruned:
                pruned = True  # Handled outside the run so MLflow marks it as finished.
                mlflow.set_tag("pruned", "true")
        keras.backend.clear_session()
        if pruned:
            raise optuna.TrialPruned()
        return best

    return objective


def save_best_config(best_params: dict, path: str) -> pathlib.Path:
    """Write the best hyperparameters as a Hydra experiment config."""
    out = pathlib.Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = OmegaConf.to_yaml(OmegaConf.create({"model": best_params}))
    out.write_text("# @package _global_\n" + body)
    return out


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Run the Optuna study on the validation set and save the best parameters."""
    train_set, val_set, _, class_names = load_datasets(
        cfg.paths.processed_dir, cfg.data.image_size, cfg.data.batch_size, cfg.seed
    )  # The test set is deliberately not used while tuning.
    train_set = train_set.prefetch(tf.data.AUTOTUNE)
    val_set = val_set.prefetch(tf.data.AUTOTUNE)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=cfg.seed),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=3, n_warmup_steps=1),
    )
    with mlflow.start_run(run_name="optuna_study"):
        study.optimize(
            make_objective(cfg, train_set, val_set, len(class_names)),
            n_trials=cfg.tuning.n_trials,
        )
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_accuracy", study.best_value)
        best_path = save_best_config(study.best_params, cfg.tuning.best_config_path)
        mlflow.log_artifact(str(best_path))
    log.info("Best val accuracy %.4f with %s", study.best_value, study.best_params)


if __name__ == "__main__":
    main()
