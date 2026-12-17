from types import SimpleNamespace

from tensorflow import keras
from tensorflow.keras import layers

from flower_classifier.flower_model import plot_history, set_trainable_layers


def tiny_backbone():
    """A small stand-in for MobileNetV2 with the same kinds of layers: conv and BatchNorm."""
    return keras.Sequential([
        layers.Input(shape=(8, 8, 3)),
        layers.Conv2D(4, 3),
        layers.BatchNormalization(),
        layers.Conv2D(4, 3),
        layers.BatchNormalization(),
    ])


def test_set_trainable_layers_freezes_everything_by_default():
    base = tiny_backbone()
    set_trainable_layers(base, 0)
    assert not any(layer.trainable for layer in base.layers)


def test_set_trainable_layers_unfreezes_top_conv_but_keeps_batchnorm_frozen():
    base = tiny_backbone()
    set_trainable_layers(base, 2)
    convs = [layer for layer in base.layers if isinstance(layer, layers.Conv2D)]
    batch_norms = [layer for layer in base.layers if isinstance(layer, layers.BatchNormalization)]

    assert not convs[0].trainable
    assert convs[1].trainable
    assert not any(layer.trainable for layer in batch_norms)


def test_plot_history_writes_png(tmp_path):
    history = SimpleNamespace(history={
        "loss": [1.0, 0.5],
        "val_loss": [1.1, 0.6],
        "accuracy": [0.4, 0.7],
        "val_accuracy": [0.3, 0.6],
    })
    path = tmp_path / "curves.png"
    plot_history(history, path)
    assert path.exists()
    assert path.stat().st_size > 0
