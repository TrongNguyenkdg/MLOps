import cv2
import numpy as np

from flower_classifier.flower_data import (
    center_crop,
    load_datasets,
    prepare_image_array,
    split_and_augment_dataset,
    split_image_paths,
)

FRACTIONS = {"train": 0.7, "val": 0.2, "test": 0.1}


def make_flower_folder(root, classes=("daisy", "rose"), per_class=10):
    """Write small random JPEG photos into one folder per class."""
    for name in classes:
        folder = root / name
        folder.mkdir(parents=True)
        for i in range(per_class):
            pixels = np.random.default_rng(i).integers(0, 255, (60, 80, 3), dtype=np.uint8)
            cv2.imwrite(str(folder / f"{i}.jpg"), pixels)
    return root


def test_split_sizes_match_fractions():
    paths = [f"img_{i}.jpg" for i in range(100)]
    split = split_image_paths(paths, FRACTIONS, seed=123)
    assert len(split["test"]) == 10
    assert len(split["val"]) == 20
    assert len(split["train"]) == 70


def test_splits_do_not_overlap_and_cover_all_images():
    paths = [f"img_{i}.jpg" for i in range(57)]
    split = split_image_paths(paths, FRACTIONS, seed=123)
    combined = split["train"] + split["val"] + split["test"]
    assert sorted(combined) == sorted(paths)


def test_split_is_deterministic():
    paths = [f"img_{i}.jpg" for i in range(40)]
    assert split_image_paths(paths, FRACTIONS, seed=123) == split_image_paths(paths, FRACTIONS, seed=123)


def test_center_crop_returns_requested_size_from_centre():
    image = np.zeros((200, 200, 3), dtype=np.uint8)
    image[10:-10, 10:-10] = 255
    cropped = center_crop(image, 180, 180)
    assert cropped.shape == (180, 180, 3)
    assert cropped.min() == 255


def test_prepare_image_array_converts_bgr_to_rgb(cfg):
    bgr = np.zeros((200, 200, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in BGR order
    rgb = prepare_image_array(bgr, cfg)
    assert rgb.shape == (cfg.data.height, cfg.data.width, 3)
    assert rgb[90, 90].tolist() == [0, 0, 255]  # pure blue in RGB order


def test_split_and_augment_writes_split_layout(tmp_path, cfg):
    cfg.data.copies_per_image = 1
    source = make_flower_folder(tmp_path / "source")
    out = split_and_augment_dataset(cfg, source, output_dir=tmp_path / "out")

    for split in ("train", "val", "test"):
        assert (out / split / "daisy").is_dir()
    train_files = [p.name for p in (out / "train" / "daisy").iterdir()]
    test_files = [p.name for p in (out / "test" / "daisy").iterdir()]
    assert any("_aug0" in name for name in train_files)
    assert not any("_aug" in name for name in test_files)


def test_load_datasets_returns_three_splits_with_class_names(tmp_path, cfg):
    cfg.data.copies_per_image = 1
    source = make_flower_folder(tmp_path / "source")
    out = split_and_augment_dataset(cfg, source, output_dir=tmp_path / "out")

    train_set, validation_set, test_set, class_names = load_datasets(cfg, out)
    assert class_names == ["daisy", "rose"]
    assert train_set is not None and validation_set is not None and test_set is not None
