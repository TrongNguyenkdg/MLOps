"""Build, train, tune, evaluate and save the MobileNetV2 flower classifier. Settings come from conf/config.yaml."""

import json
import pathlib

import cv2
import hydra
import mlflow
import numpy as np
import tensorflow as tf
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam

from flower_classifier.flower_data import (
    get_augmented_data_dir, load_datasets, prepare_image_array)


def set_trainable_layers(base_model, fine_tune_layers):
    """Freeze the whole backbone, or unfreeze its top layers for fine-tuning. BatchNorm stays frozen."""
    base_model.trainable = fine_tune_layers > 0
    if fine_tune_layers > 0:
        for layer in base_model.layers[:-fine_tune_layers]:
            layer.trainable = False
    for layer in base_model.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False


def build_model(cfg, num_classes):
    """Build and compile a MobileNetV2 transfer-learning classifier.

    The model takes raw 0-255 pixels. Its first layer rescales them to [-1, 1], the range
    MobileNetV2 was trained on, so training and prediction feed the model the same way.
    """
    height, width = cfg.data.height, cfg.data.width
    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        input_shape=(height, width, 3),
        pooling="avg",
        weights="imagenet")
    set_trainable_layers(base_model, cfg.train.fine_tune_layers)

    model = keras.Sequential([
        layers.Input(shape=(height, width, 3)),
        layers.Rescaling(1.0 / 127.5, offset=-1),
        base_model,
        layers.Dense(cfg.model.dense_units, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(
        optimizer=Adam(learning_rate=cfg.train.learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model


def train_model(model, train_set, validation_set, epochs):
    """Train the model and return the Keras training history."""
    return model.fit(train_set, validation_data=validation_set, epochs=epochs)


def load_image_for_model(cfg, image_path):
    """Load one photo from disk in the same form the model saw during training."""
    image = cv2.imread(str(image_path))  # OpenCV reads BGR
    if image is None:
        raise FileNotFoundError(f"Could not read image: {image_path}")
    return np.expand_dims(prepare_image_array(image, cfg).astype(np.float32), axis=0)


def predict_image(cfg, dnn_model, image_path, image_cat):
    """Run inference on a single image and return the predicted class name."""
    batch = load_image_for_model(cfg, image_path)
    model_pred = dnn_model.predict(batch)
    predicted_class = image_cat[int(np.argmax(model_pred))]
    print("The predicted category is", predicted_class)
    return predicted_class


def flatten_dict(data, prefix=""):
    """Turn nested config into dotted keys, e.g. {"train": {"epochs": 10}} -> {"train.epochs": 10}."""
    flat = {}
    for key, value in data.items():
        name = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            flat.update(flatten_dict(value, name))
        else:
            flat[name] = value
    return flat


def plot_history(history, path):
    """Save loss and accuracy curves for training and validation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10, 4))
    for key, ax, title in (("loss", ax_loss, "Loss"), ("accuracy", ax_acc, "Accuracy")):
        ax.plot(history.history[key], label="train")
        ax.plot(history.history[f"val_{key}"], label="validation")
        ax.set_title(title)
        ax.set_xlabel("epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


@hydra.main(config_path="../../conf", config_name="config", version_base=None)
def main(cfg: DictConfig):
    """Train one configuration, log it to MLflow, and save its artifacts in the run's Hydra folder.

    Single run:   python -m flower_classifier.flower_model
    Tuning sweep: python -m flower_classifier.flower_model --multirun \
                      train.learning_rate=0.001,0.0001 model.dense_units=256,512
    """
    mlflow.set_tracking_uri(cfg.mlflow.tracking_uri)
    mlflow.set_experiment(cfg.mlflow.experiment)

    augmented_data = get_augmented_data_dir(cfg)
    train_set, validation_set, test_set, image_cat = load_datasets(cfg, augmented_data)
    model = build_model(cfg, num_classes=len(image_cat))

    run_dir = pathlib.Path(HydraConfig.get().runtime.output_dir)
    with mlflow.start_run():
        mlflow.log_params(flatten_dict(OmegaConf.to_container(cfg, resolve=True)))

        history = train_model(model, train_set, validation_set, cfg.train.epochs)
        for step in range(len(history.history["loss"])):
            mlflow.log_metrics(
                {key: float(values[step]) for key, values in history.history.items()}, step=step)

        test_loss, test_acc = model.evaluate(test_set, verbose=0)
        mlflow.log_metric("test_loss", float(test_loss))
        mlflow.log_metric("test_accuracy", float(test_acc))
        print(f"Test accuracy: {test_acc:.4f}")

        model_path = run_dir / "flower_model.keras"
        class_names_path = run_dir / "class_names.json"
        config_path = run_dir / "config.yaml"
        plot_path = run_dir / "training_curves.png"

        model.save(model_path)
        class_names_path.write_text(json.dumps(image_cat))
        OmegaConf.save(cfg, config_path)
        plot_history(history, plot_path)

        for artifact in (model_path, class_names_path, config_path, plot_path):
            mlflow.log_artifact(str(artifact))

    return float(test_acc)


if __name__ == "__main__":
    main()
