"""Evaluate a model on a folder with one sub-folder of images per class."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .inference import FoodClassifier

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


@dataclass
class Report:
    labels: tuple[str, ...]
    confusion: np.ndarray                     # rows: true class, columns: predicted class
    mistakes: list[tuple[str, str, str]] = field(default_factory=list)  # (file, true, predicted)

    @property
    def accuracy(self) -> float:
        return float(np.trace(self.confusion) / max(self.confusion.sum(), 1))

    def per_class(self) -> dict[str, dict[str, float]]:
        out = {}
        for i, label in enumerate(self.labels):
            tp = self.confusion[i, i]
            precision = tp / max(self.confusion[:, i].sum(), 1)
            recall = tp / max(self.confusion[i, :].sum(), 1)
            f1 = 2 * precision * recall / max(precision + recall, 1e-9)
            out[label] = {"precision": float(precision), "recall": float(recall), "f1": float(f1),
                          "support": int(self.confusion[i, :].sum())}
        return out

    def to_markdown(self) -> str:
        lines = [f"Accuracy: **{self.accuracy:.1%}** on {int(self.confusion.sum())} images", "",
                 "| class | precision | recall | F1 | images |", "|---|---|---|---|---|"]
        for label, m in self.per_class().items():
            lines.append(f"| {label} | {m['precision']:.1%} | {m['recall']:.1%} | {m['f1']:.1%} | {m['support']} |")
        lines += ["", "Confusion matrix (rows = true, columns = predicted):", "",
                  "| | " + " | ".join(self.labels) + " |", "|---" * (len(self.labels) + 1) + "|"]
        for label, row in zip(self.labels, self.confusion):
            lines.append(f"| **{label}** | " + " | ".join(str(int(v)) for v in row) + " |")
        return "\n".join(lines)


def evaluate_folder(directory: str | Path, classifier: FoodClassifier) -> Report:
    directory = Path(directory)
    labels = classifier.labels
    unknown = [d.name for d in directory.iterdir() if d.is_dir() and d.name not in labels]
    if unknown:
        raise ValueError(f"folders {unknown} do not match the model labels {list(labels)}")
    confusion = np.zeros((len(labels), len(labels)), np.int64)
    mistakes = []
    for t, label in enumerate(labels):
        folder = directory / label
        if not folder.is_dir():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            predicted = classifier.predict(path).label
            confusion[t, labels.index(predicted)] += 1
            if predicted != label:
                mistakes.append((str(path), label, predicted))
    if confusion.sum() == 0:
        raise ValueError(f"no images found in class folders under {directory}")
    return Report(labels, confusion, mistakes)
