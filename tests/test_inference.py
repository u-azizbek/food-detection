import json

import numpy as np
import pytest
from PIL import Image

from conftest import ROOT
from food_not_food import FoodClassifier
from food_not_food.cli import main
from food_not_food.evaluate import evaluate_folder

IMAGES = ROOT / "test_food_not_food_images"
FOOD = ["chicken_wings.jpeg", "pizza-dad.jpeg", "ramen.jpeg", "steak.jpeg", "sushi.jpeg"]
NOT_FOOD = ["apple_macbook_pro.jpg", "hat.jpg", "tesla_cyber_truck.jpg", "tree.jpg"]
KNOWN_MISTAKE = "chair.jpg"  # the 2022 model calls this chair food (also with the original script)


@pytest.fixture(scope="module")
def clf():
    return FoodClassifier()


def test_model_signature(clf):
    assert clf.labels == ("food", "not_food")
    assert (clf.height, clf.width) == (224, 224)


@pytest.mark.parametrize("name", FOOD)
def test_food_images(clf, name):
    assert clf.predict(IMAGES / name).label == "food"


@pytest.mark.parametrize("name", NOT_FOOD)
def test_not_food_images(clf, name):
    assert clf.predict(IMAGES / name).label == "not_food"


def test_scores_are_probabilities(clf):
    p = clf.predict(IMAGES / "sushi.jpeg")
    assert sum(p.scores.values()) == pytest.approx(1.0, abs=0.01)
    assert p.confidence == max(p.scores.values())


def test_preprocess_handles_grayscale_and_png(clf, tmp_path):
    path = tmp_path / "gray.png"
    Image.fromarray(np.full((50, 80), 128, np.uint8)).save(path)
    batch = clf.preprocess(path)
    assert batch.shape == (1, 224, 224, 3) and batch.dtype == clf.input["dtype"]


def test_evaluate_folder(clf, tmp_path):
    for label, names in (("food", FOOD), ("not_food", NOT_FOOD + [KNOWN_MISTAKE])):
        (tmp_path / label).mkdir()
        for n in names:
            (tmp_path / label / n).symlink_to(IMAGES / n)
    report = evaluate_folder(tmp_path, clf)
    assert report.confusion.tolist() == [[5, 0], [1, 4]]
    assert report.accuracy == pytest.approx(0.9)
    assert report.mistakes[0][0].endswith(KNOWN_MISTAKE)


def test_cli_predict_json(capsys):
    assert main(["predict", str(IMAGES / "ramen.jpeg"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["label"] == "food"


def test_missing_model():
    with pytest.raises(FileNotFoundError):
        FoodClassifier("no-such-model.tflite")
