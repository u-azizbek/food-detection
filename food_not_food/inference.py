"""Run a food / not-food TFLite model on images.

The interpreter comes from the lightest runtime that is installed: LiteRT
(`ai-edge-litert`), then `tflite-runtime`, then full TensorFlow. Images are prepared with
Pillow and NumPy, so inference itself does not need TensorFlow.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DEFAULT_MODEL = (Path(__file__).resolve().parents[1] / "models"
                 / "2022-03-18_food_not_food_model_efficientnet_lite0_v1.tflite")
DEFAULT_LABELS = ("food", "not_food")


def _interpreter_class():
    try:
        from ai_edge_litert.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        from tflite_runtime.interpreter import Interpreter
        return Interpreter
    except ImportError:
        pass
    try:
        import tensorflow as tf
        return tf.lite.Interpreter
    except ImportError as exc:
        raise ImportError("install a TFLite runtime: pip install ai-edge-litert "
                          "(Linux, Windows, Apple silicon) or tensorflow") from exc


@dataclass
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]


def read_labels(model_path: Path) -> tuple[str, ...]:
    """Labels from a `<model>.labels.txt` file next to the model, else food / not_food."""
    sidecar = model_path.with_suffix(".labels.txt")
    if sidecar.exists():
        return tuple(line.strip() for line in sidecar.read_text().splitlines() if line.strip())
    return DEFAULT_LABELS


class FoodClassifier:
    def __init__(self, model_path: str | Path = DEFAULT_MODEL, labels: tuple[str, ...] | None = None):
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"model not found: {self.model_path}")
        self.interpreter = _interpreter_class()(model_path=str(self.model_path))
        self.interpreter.allocate_tensors()
        self.input = self.interpreter.get_input_details()[0]
        self.output = self.interpreter.get_output_details()[0]
        self.height, self.width = (int(v) for v in self.input["shape"][1:3])
        self.labels = labels or read_labels(self.model_path)
        n_out = int(self.output["shape"][-1])
        if len(self.labels) != n_out:
            raise ValueError(f"model has {n_out} outputs but {len(self.labels)} labels were given")

    def preprocess(self, image: str | Path | Image.Image) -> np.ndarray:
        """RGB, rotated by its EXIF tag, resized to the model input, pixel values 0-255."""
        if not isinstance(image, Image.Image):
            image = Image.open(image)
        image = ImageOps.exif_transpose(image).convert("RGB")
        image = image.resize((self.width, self.height), Image.BILINEAR)
        return np.asarray(image, dtype=self.input["dtype"])[np.newaxis]

    def _scores(self, batch: np.ndarray) -> np.ndarray:
        self.interpreter.set_tensor(self.input["index"], batch)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self.output["index"])[0]
        scale, zero_point = self.output.get("quantization", (0.0, 0))
        scores = (raw.astype(np.float32) - zero_point) * scale if scale else raw.astype(np.float32)
        if scores.min() < 0 or not np.isclose(scores.sum(), 1.0, atol=0.05):
            scores = np.exp(scores - scores.max())  # logits -> probabilities
            scores /= scores.sum()
        return scores

    def predict(self, image: str | Path | Image.Image) -> Prediction:
        scores = self._scores(self.preprocess(image))
        best = int(scores.argmax())
        return Prediction(self.labels[best], float(scores[best]),
                          {label: float(s) for label, s in zip(self.labels, scores)})
