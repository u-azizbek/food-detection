"""Train a food / not-food classifier with Keras 3 and export it to TFLite.

Replaces the original `tflite_model_maker` script: Model Maker is no longer maintained and
does not install with current Python and TensorFlow versions.

Data layout (as produced by data_processing/data_splitting.py):
    data/train/food/*.jpg       data/train/not_food/*.jpg
    data/test/food/*.jpg        data/test/not_food/*.jpg
"""
from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import tensorflow as tf  # noqa: E402

BACKBONES = {
    "efficientnetv2b0": keras.applications.EfficientNetV2B0,
    "mobilenetv3small": keras.applications.MobileNetV3Small,
    "mobilenetv3large": keras.applications.MobileNetV3Large,
}


@dataclass
class TrainConfig:
    train_dir: Path
    test_dir: Path | None = None
    export_path: Path = Path("models/food_not_food.tflite")
    backbone: str = "efficientnetv2b0"
    weights: str | None = "imagenet"      # None: random initialisation (used by the tests)
    image_size: int = 224
    batch_size: int = 32
    epochs: int = 5
    fine_tune_epochs: int = 0             # > 0: unfreeze the backbone and train it at a low rate
    validation_split: float = 0.1
    learning_rate: float = 1e-3
    seed: int = 42


def build_model(num_classes: int, cfg: TrainConfig) -> tuple[keras.Model, keras.Model]:
    """Frozen ImageNet backbone + dropout + softmax head. Inputs are RGB pixels in [0, 255]."""
    if cfg.backbone not in BACKBONES:
        raise ValueError(f"unknown backbone {cfg.backbone!r}; choose from {sorted(BACKBONES)}")
    shape = (cfg.image_size, cfg.image_size, 3)
    base = BACKBONES[cfg.backbone](include_top=False, weights=cfg.weights, input_shape=shape,
                                   pooling="avg", include_preprocessing=True)
    base.trainable = False
    augment = keras.Sequential([keras.layers.RandomFlip("horizontal"),
                                keras.layers.RandomRotation(0.08),
                                keras.layers.RandomZoom(0.1)], name="augmentation")
    inputs = keras.Input(shape, name="image")
    x = augment(inputs)
    x = base(x, training=False)
    x = keras.layers.Dropout(0.2)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", name="probabilities")(x)
    return keras.Model(inputs, outputs, name=f"food_not_food_{cfg.backbone}"), base


def _datasets(cfg: TrainConfig):
    common = dict(image_size=(cfg.image_size, cfg.image_size), batch_size=cfg.batch_size, seed=cfg.seed)
    if cfg.validation_split > 0:
        train, val = keras.utils.image_dataset_from_directory(
            cfg.train_dir, validation_split=cfg.validation_split, subset="both", **common)
    else:
        train, val = keras.utils.image_dataset_from_directory(cfg.train_dir, **common), None
    test = (keras.utils.image_dataset_from_directory(cfg.test_dir, shuffle=False, **common)
            if cfg.test_dir else None)
    if test is not None and test.class_names != train.class_names:
        raise ValueError(f"test classes {test.class_names} differ from train classes {train.class_names}")
    auto = tf.data.AUTOTUNE
    prep = lambda ds: ds.prefetch(auto) if ds is not None else None  # noqa: E731
    return train.class_names, prep(train), prep(val), prep(test)



def inference_model(model: keras.Model) -> keras.Model:
    """The same network (shared weights) without the augmentation block.

    The random augmentation ops would otherwise be traced into the exported graph, and
    the TFLite converter does not support them.
    """
    inputs = keras.Input(model.input_shape[1:], name="image")
    x = inputs
    for layer in model.layers[1:]:
        if layer.name != "augmentation":
            x = layer(x)
    return keras.Model(inputs, x, name=model.name)


def export_tflite(model: keras.Model, path: Path, labels: list[str]) -> Path:
    """Export with dynamic-range quantisation (about 4x smaller, float32 input/output)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        inference_model(model).export(tmp, verbose=False)
        converter = tf.lite.TFLiteConverter.from_saved_model(tmp)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        path.write_bytes(converter.convert())
    path.with_suffix(".labels.txt").write_text("\n".join(labels) + "\n")
    return path


def train(cfg: TrainConfig) -> dict:
    keras.utils.set_random_seed(cfg.seed)
    labels, train_ds, val_ds, test_ds = _datasets(cfg)
    model, base = build_model(len(labels), cfg)
    callbacks = [keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)] if val_ds else []

    model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    model.fit(train_ds, validation_data=val_ds, epochs=cfg.epochs, callbacks=callbacks, verbose=2)

    if cfg.fine_tune_epochs > 0:
        base.trainable = True
        for layer in base.layers:  # keep BatchNorm statistics fixed while fine-tuning
            if isinstance(layer, keras.layers.BatchNormalization):
                layer.trainable = False
        model.compile(optimizer=keras.optimizers.Adam(cfg.learning_rate / 100),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        model.fit(train_ds, validation_data=val_ds, epochs=cfg.fine_tune_epochs,
                  callbacks=callbacks, verbose=2)

    result = {"labels": labels}
    if test_ds is not None:
        loss, accuracy = model.evaluate(test_ds, verbose=0)
        result.update(test_loss=float(loss), test_accuracy=float(accuracy))
    result["model_path"] = str(export_tflite(model, cfg.export_path, labels))
    return result
