"""Data pipeline: download, split, augment (train only) and load flower photos."""
import logging
import pathlib
import random
import shutil

import cv2
import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers

log = logging.getLogger(__name__)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def download_flowers_data(url: str, dataset_name: str, raw_dir: str) -> pathlib.Path:
    """Download and extract the flower photos; return the folder with the class subfolders."""
    raw_path = pathlib.Path(raw_dir).resolve()
    raw_path.mkdir(parents=True, exist_ok=True)
    extracted = pathlib.Path(
        tf.keras.utils.get_file(
            dataset_name, origin=url, untar=True, cache_dir=str(raw_path), cache_subdir=""
        )
    )
    nested = extracted / dataset_name
    return nested if nested.is_dir() else extracted


def build_augmentation(cfg: DictConfig) -> keras.Sequential:
    """Build the augmentation pipeline from the Hydra augmentation config."""
    return keras.Sequential(
        [
            layers.RandomFlip(cfg.flip),
            layers.RandomRotation(cfg.rotation),
            layers.RandomZoom(cfg.zoom),
            layers.RandomBrightness(cfg.brightness, value_range=(0, 255)),
            layers.RandomContrast(cfg.contrast),
        ],
        name="data_augmentation",
    )


def split_files(files: list, val_fraction: float, test_fraction: float, seed: int) -> dict:
    """Shuffle files reproducibly and split them into train, val and test lists."""
    files = sorted(files)
    random.Random(seed).shuffle(files)
    n_test = int(len(files) * test_fraction)
    n_val = int(len(files) * val_fraction)
    return {
        "test": files[:n_test],
        "val": files[n_test:n_test + n_val],
        "train": files[n_test + n_val:],
    }


def _read_resized(path: pathlib.Path, size: int):
    """Read an image from disk and resize it to size x size; return None if unreadable."""
    image = cv2.imread(str(path))
    if image is None:
        return None
    return cv2.resize(image, (size, size))


def build_processed_dataset(source_dir: pathlib.Path, cfg: DictConfig) -> pathlib.Path:
    """Split originals into train/val/test, then augment the train split only."""
    out_dir = pathlib.Path(cfg.paths.processed_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    size = cfg.data.image_size
    augmentation = build_augmentation(cfg.augmentation)

    for class_dir in sorted(d for d in source_dir.iterdir() if d.is_dir()):
        images = [p for p in class_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS]
        splits = split_files(images, cfg.data.val_fraction, cfg.data.test_fraction, cfg.seed)
        for split_name, paths in splits.items():
            target = out_dir / split_name / class_dir.name
            target.mkdir(parents=True, exist_ok=True)
            for path in paths:
                image = _read_resized(path, size)
                if image is None:
                    continue
                cv2.imwrite(str(target / path.name), image)
                if split_name != "train":
                    continue
                batch = np.expand_dims(image.astype("float32"), axis=0)
                for i in range(cfg.augmentation.copies_per_image):
                    aug = augmentation(batch, training=True).numpy()[0]
                    aug = np.clip(aug, 0, 255).astype(np.uint8)
                    cv2.imwrite(str(target / f"{path.stem}_aug{i}{path.suffix}"), aug)
        log.info("Processed class %s", class_dir.name)
    return out_dir


def load_datasets(processed_dir: str, image_size: int, batch_size: int, seed: int):
    """Load train, val and test tf.data datasets plus the class names."""
    root = pathlib.Path(processed_dir)
    common = {"image_size": (image_size, image_size), "batch_size": batch_size}
    train = keras.utils.image_dataset_from_directory(root / "train", seed=seed, **common)
    val = keras.utils.image_dataset_from_directory(root / "val", shuffle=False, **common)
    test = keras.utils.image_dataset_from_directory(root / "test", shuffle=False, **common)
    return train, val, test, train.class_names


@hydra.main(version_base=None, config_path="../../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Download the raw photos and build the processed train/val/test dataset."""
    source = download_flowers_data(cfg.data.url, cfg.data.dataset_name, cfg.paths.raw_dir)
    out_dir = build_processed_dataset(source, cfg)
    log.info("Processed dataset written to %s", out_dir)


if __name__ == "__main__":
    main()
