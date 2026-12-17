"""Download, split, augment and load the flower photos dataset. Settings come from conf/config.yaml."""

import pathlib

import cv2
import hydra
import numpy as np
import tensorflow as tf
from omegaconf import DictConfig
from tensorflow import keras
from tensorflow.keras import layers

FLOWERS_URL = "https://storage.googleapis.com/download.tensorflow.org/example_images/flower_photos.tgz"
DATASET_DIRNAME = "flower_photos"
AUGMENTED_DIRNAME = "flower_photos_augmented"


def download_flowers_data():
    """Download the flower photos dataset and return its local path."""
    extracted_dir = tf.keras.utils.get_file(DATASET_DIRNAME, origin=FLOWERS_URL, untar=True)
    # The archive's top-level folder has the same name, so the class folders sit one level deeper.
    flowers_data = pathlib.Path(extracted_dir) / DATASET_DIRNAME
    print(flowers_data)
    return flowers_data


def load_size(cfg):
    """Height and width that images are loaded at, before the centre crop or random crop."""
    return cfg.data.height + cfg.data.load_margin, cfg.data.width + cfg.data.load_margin


def center_crop(image, height, width):
    """Crop an H x W x C numpy image to height x width around its centre."""
    top = (image.shape[0] - height) // 2
    left = (image.shape[1] - width) // 2
    return image[top:top + height, left:left + width]


def prepare_image_array(bgr_image, cfg):
    """Resize and centre-crop one OpenCV BGR image to model input size, and return it in RGB order."""
    load_h, load_w = load_size(cfg)
    resized = cv2.resize(bgr_image, (load_w, load_h))
    cropped = center_crop(resized, cfg.data.height, cfg.data.width)
    return cv2.cvtColor(cropped, cv2.COLOR_BGR2RGB)


def build_augmentation(cfg):
    """Random rotation and random crop used to create extra training images."""
    return keras.Sequential([
        layers.RandomRotation(cfg.data.rotation),
        layers.RandomCrop(cfg.data.height, cfg.data.width),
    ], name="data_augmentation")


def split_image_paths(image_paths, fractions, seed):
    """Shuffle one class's image paths with a fixed seed and split them into train, val and test."""
    rng = np.random.default_rng(seed)
    shuffled = list(image_paths)
    rng.shuffle(shuffled)
    n_test = round(len(shuffled) * fractions["test"])
    n_val = round(len(shuffled) * fractions["val"])
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test:n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def get_augmented_data_dir(cfg):
    """Folder where the split dataset is written. Does not create or download anything."""
    return pathlib.Path(cfg.data.root) / AUGMENTED_DIRNAME


def split_and_augment_dataset(cfg, flowers_data, output_dir=None):
    """Split the original photos into train, val and test, then write them to disk.

    Each photo is assigned to a split before any augmentation. Only training photos get
    augmented copies, so no photo's variants can appear in validation or test.
    Output layout: <output_dir>/<split>/<class>/<image>.
    """
    output_dir = pathlib.Path(output_dir) if output_dir else get_augmented_data_dir(cfg)
    augmentation = build_augmentation(cfg)
    load_h, load_w = load_size(cfg)

    class_dirs = sorted(d for d in flowers_data.iterdir() if d.is_dir())
    for class_dir in class_dirs:
        image_paths = sorted(p for p in class_dir.glob("*") if p.is_file())
        splits = split_image_paths(image_paths, cfg.data.split, cfg.data.seed)
        for split, split_paths in splits.items():
            # Create the folder even when it is empty, so every split has the same class names.
            out_class_dir = output_dir / split / class_dir.name
            out_class_dir.mkdir(parents=True, exist_ok=True)

            for image_path in split_paths:
                image = cv2.imread(str(image_path))  # OpenCV reads BGR, and imwrite expects BGR
                if image is None:
                    continue
                image_resized = cv2.resize(image, (load_w, load_h))
                original = center_crop(image_resized, cfg.data.height, cfg.data.width)
                cv2.imwrite(str(out_class_dir / image_path.name), original)

                if split != "train":
                    continue
                batch = np.expand_dims(image_resized, axis=0)
                for i in range(cfg.data.copies_per_image):
                    augmented = augmentation(batch, training=True).numpy()[0]
                    augmented = np.clip(augmented, 0, 255).astype(np.uint8)
                    augmented_path = out_class_dir / f"{image_path.stem}_aug{i}{image_path.suffix}"
                    cv2.imwrite(str(augmented_path), augmented)

    print(f"Split dataset saved to {output_dir}")
    return output_dir


def load_datasets(cfg, data_dir):
    """Build the train, validation and test datasets from a <split>/<class>/ directory tree."""
    data_dir = pathlib.Path(data_dir)

    def load(split, shuffle):
        return tf.keras.preprocessing.image_dataset_from_directory(
            data_dir / split,
            seed=cfg.data.seed,
            shuffle=shuffle,
            image_size=(cfg.data.height, cfg.data.width),
            batch_size=cfg.data.batch_size)

    train_set = load("train", shuffle=True)
    validation_set = load("val", shuffle=False)
    test_set = load("test", shuffle=False)

    image_cat = train_set.class_names
    if validation_set.class_names != image_cat or test_set.class_names != image_cat:
        raise ValueError("Train, validation and test splits do not have the same classes.")
    print(image_cat)

    return train_set, validation_set, test_set, image_cat


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """Download the flower photos and build the split dataset under data.root.

    Run with: python -m flower_classifier.flower_data
    """
    flowers_data = download_flowers_data()
    split_and_augment_dataset(cfg, flowers_data)


if __name__ == "__main__":
    main()
