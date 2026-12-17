import cv2
import numpy as np
import pytest

from flower_classifier.flower_model import flatten_dict, load_image_for_model, predict_image


class DummyModel:
    """Stands in for the trained Keras model, so tests don't need TensorFlow training."""

    def predict(self, batch, verbose=0):
        return np.array([[0.1, 0.7, 0.2]])


def test_load_image_returns_model_input_shape(tmp_path, cfg):
    path = tmp_path / "flower.png"
    cv2.imwrite(str(path), np.zeros((300, 240, 3), dtype=np.uint8))
    batch = load_image_for_model(cfg, path)
    assert batch.shape == (1, cfg.data.height, cfg.data.width, 3)


def test_load_image_converts_bgr_to_rgb(tmp_path, cfg):
    path = tmp_path / "blue.png"
    blue_bgr = np.zeros((300, 300, 3), dtype=np.uint8)
    blue_bgr[..., 0] = 255
    cv2.imwrite(str(path), blue_bgr)
    pixel = load_image_for_model(cfg, path)[0, 90, 90]
    assert pixel.tolist() == [0.0, 0.0, 255.0]


def test_load_image_missing_file_raises(tmp_path, cfg):
    with pytest.raises(FileNotFoundError):
        load_image_for_model(cfg, tmp_path / "missing.png")


def test_predict_image_returns_highest_probability_class(tmp_path, cfg):
    path = tmp_path / "flower.png"
    cv2.imwrite(str(path), np.zeros((300, 300, 3), dtype=np.uint8))
    assert predict_image(cfg, DummyModel(), path, ["daisy", "rose", "tulip"]) == "rose"


def test_flatten_dict_uses_dotted_keys():
    nested = {"train": {"learning_rate": 0.001}, "epochs": 10}
    assert flatten_dict(nested) == {"train.learning_rate": 0.001, "epochs": 10}
