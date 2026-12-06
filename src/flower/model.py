"""Model building, training, evaluation and MLflow tracking for the flower classifier."""
import json
import logging
import pathlib

import cv2
import hydra
import mlflow
import numpy as np
import seaborn as sns
import tensorflow as tf
from matplotlib.figure import Figure
from omegaconf import DictConfig, OmegaConf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow import keras
from tensorflow.keras import layers

from flower.data import load_datasets

log = logging.getLogger(__name__)
MODEL_FILENAME = "flower_model.keras"
CLASSES_FILENAME = "class_names.json"


class MlflowEpochLogger(keras.callbacks.Callback):
    """Keras callback that logs the metrics of every epoch to MLflow."""

    def on_epoch_end(self, epoch, logs=None):
        """Log all epoch metrics to the active MLflow run."""
        mlflow.log_metrics({k: float(v) for k, v in (logs or {}).items()}, step=epoch)


def _flatten(prefix: str, value, out: dict) -> dict:
    """Flatten a nested config dict into dotted keys for MLflow params."""
    if isinstance(value, dict):
        for key, item in value.items():
            _flatten(f"{prefix}.{key}" if prefix else key, item, out)
    else:
        out[prefix] = value
    return out


def build_model(cfg: DictConfig, num_classes: int) -> keras.Model:
    """Build and compile the transfer-learning model based on MobileNetV2.

    MobileNetV2 is a much smaller and lighter backbone than ResNet101. The model takes
    raw RGB pixels (0-255) and rescales them internally, so inference needs no extra
    preprocessing.
    """
    size = cfg.data.image_size
    backbone = keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(size, size, 3),
        pooling="avg",
        weights="imagenet",
    )
    backbone.trainable = False  # Freeze the pretrained layers.
    n_unfrozen = cfg.model.fine_tune_layers
    if n_unfrozen > 0:  # Optionally unfreeze the last layers for fine-tuning.
        backbone.trainable = True
        for layer in backbone.layers[:-n_unfrozen]:
            layer.trainable = False

    inputs = keras.Input(shape=(size, size, 3))
    x = layers.Rescaling(1 / 127.5, offset=-1)(inputs)  # MobileNetV2 expects [-1, 1].
    x = backbone(x, training=False)  # Keep batch-norm layers in inference mode.
    x = layers.Dropout(cfg.model.dropout)(x)
    x = layers.Dense(cfg.model.dense_units, activation="relu")(x)
    x = layers.Dropout(cfg.model.dropout)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    dnn_model = keras.Model(inputs, outputs, name="flower_classifier")
    dnn_model.compile(
        optimizer=keras.optimizers.Adam(cfg.model.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return dnn_model


def train_model(dnn_model, train_set, validation_set, cfg: DictConfig):
    """Train the model with early stopping and MLflow logging; return the history."""
    history = dnn_model.fit(
        train_set,
        validation_data=validation_set,
        epochs=cfg.train.epochs,
        callbacks=[
            MlflowEpochLogger(),
            keras.callbacks.EarlyStopping(
                monitor=cfg.train.monitor,
                patience=cfg.train.early_stopping_patience,
                restore_best_weights=True,
            ),
        ],
    )
    return history


def predict_image(dnn_model, image_path, class_names: list):
    """Run inference on a single image file; return the predicted class and confidence."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    size = dnn_model.input_shape[1]
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # OpenCV reads BGR, training used RGB.
    image = cv2.resize(image, (size, size))
    batch = np.expand_dims(image.astype("float32"), axis=0)

    probabilities = dnn_model.predict(batch, verbose=0)[0]
    index = int(np.argmax(probabilities))
    return class_names[index], float(probabilities[index])


def plot_history(history, path: pathlib.Path) -> None:
    """Save accuracy and loss curves of the training run."""
    fig = Figure(figsize=(10, 4))
    acc_ax, loss_ax = fig.subplots(1, 2)
    for key in ("accuracy", "val_accuracy"):
        acc_ax.plot(history.history[key], label=key)
    for key in ("loss", "val_loss"):
        loss_ax.plot(history.history[key], label=key)
    acc_ax.set_title("Accuracy")
    loss_ax.set_title("Loss")
    acc_ax.legend()
    loss_ax.legend()
    fig.savefig(path, bbox_inches="tight")


def plot_confusion_matrix(cm: np.ndarray, class_names: list, path: pathlib.Path) -> None:
    """Save a confusion matrix heatmap."""
    fig = Figure(figsize=(6, 5))
    ax = fig.subplots()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=class_names, yticklabels=class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    fig.savefig(path, bbox_inches="tight")


def evaluate_model(dnn_model, test_set, class_names: list, report_dir: pathlib.Path):
    """Evaluate on the test set; return accuracy plus the saved report and matrix paths."""
    y_true = np.concatenate([labels.numpy() for _, labels in test_set])
    y_pred = np.argmax(dnn_model.predict(test_set, verbose=0), axis=1)
    report = classification_report(y_true, y_pred, target_names=class_names)
    report_path = report_dir / "classification_report.txt"
    report_path.write_text(report)
    matrix_path = report_dir / "confusion_matrix.png"
    plot_confusion_matrix(confusion_matrix(y_true, y_pred), class_names, matrix_path)
    return float(np.mean(y_true == y_pred)), report_path, matrix_path


def run_training(cfg: DictConfig, nested: bool = False) -> dict:
    """Train, evaluate and log one run to MLflow; return the final metrics."""
    keras.utils.set_random_seed(cfg.seed)
    train_set, validation_set, test_set, class_names = load_datasets(
        cfg.paths.processed_dir, cfg.data.image_size, cfg.data.batch_size, cfg.seed
    )
    train_set = train_set.prefetch(tf.data.AUTOTUNE)
    validation_set = validation_set.prefetch(tf.data.AUTOTUNE)

    report_dir = pathlib.Path(cfg.paths.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment_name)
    with mlflow.start_run(run_name=cfg.run_name, nested=nested):
        mlflow.log_params(_flatten("", OmegaConf.to_container(cfg, resolve=True), {}))

        dnn_model = build_model(cfg, len(class_names))
        history = train_model(dnn_model, train_set, validation_set, cfg)

        test_accuracy, report_path, matrix_path = evaluate_model(
            dnn_model, test_set, class_names, report_dir
        )
        curves_path = report_dir / "training_curves.png"
        plot_history(history, curves_path)
        best_val_accuracy = float(max(history.history["val_accuracy"]))
        mlflow.log_metrics({"test_accuracy": test_accuracy,
                            "best_val_accuracy": best_val_accuracy})

        model_dir = pathlib.Path(cfg.paths.model_dir)
        model_dir.mkdir(parents=True, exist_ok=True)
        model_path = model_dir / MODEL_FILENAME
        dnn_model.save(str(model_path))
        classes_path = model_dir / CLASSES_FILENAME
        classes_path.write_text(json.dumps(class_names))

        for artifact in (report_path, matrix_path, curves_path, model_path,
                         classes_path, pathlib.Path(cfg.paths.dvc_file)):
            mlflow.log_artifact(str(artifact))

        log.info("Test accuracy: %.4f", test_accuracy)
    return {"test_accuracy": test_accuracy, "best_val_accuracy": best_val_accuracy}


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Hydra entry point: train, evaluate and track one model."""
    run_training(cfg)


if __name__ == "__main__":
    main()