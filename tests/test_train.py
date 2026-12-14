"""Smoke test: train for one epoch on a tiny synthetic dataset, export, reload, predict."""
import numpy as np
import pytest
from PIL import Image

tf = pytest.importorskip("tensorflow")

from food_not_food import FoodClassifier  # noqa: E402
from food_not_food.evaluate import evaluate_folder  # noqa: E402
from food_not_food.train import TrainConfig, train  # noqa: E402


def make_dataset(root, n=12, size=48):
    rng = np.random.default_rng(0)
    for label, channel in (("food", 0), ("not_food", 2)):
        (root / label).mkdir(parents=True)
        for i in range(n):
            img = rng.integers(0, 60, (size, size, 3), dtype=np.uint8)
            img[..., channel] = 220  # food = reddish, not_food = bluish
            Image.fromarray(img).save(root / label / f"{i}.png")


@pytest.mark.slow
def test_train_export_and_reload(tmp_path):
    make_dataset(tmp_path / "train")
    make_dataset(tmp_path / "test", n=4)
    cfg = TrainConfig(train_dir=tmp_path / "train", test_dir=tmp_path / "test",
                      export_path=tmp_path / "model.tflite", backbone="mobilenetv3small",
                      weights=None, image_size=64, batch_size=8, epochs=2, validation_split=0)
    result = train(cfg)
    assert result["labels"] == ["food", "not_food"]
    assert 0.0 <= result["test_accuracy"] <= 1.0

    clf = FoodClassifier(result["model_path"])          # labels come from model.labels.txt
    assert clf.labels == ("food", "not_food")
    assert clf.input["dtype"] == np.float32
    report = evaluate_folder(tmp_path / "test", clf)
    assert report.confusion.sum() == 8
