# Food Detection: Food vs. Not Food

![CI](https://github.com/u-azizbek/food-detection/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/Keras%203%20%2F%20TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![LiteRT](https://img.shields.io/badge/TFLite%20%2F%20LiteRT-on--device-425066)
![License](https://img.shields.io/badge/license-MIT-green)

A binary image classifier that decides whether a photo shows food. The model is small enough for phones and edge devices (4 MB TFLite), and the code covers the full lifecycle:
- building the dataset from Food-101 and Open Images;
- transfer-learning training with Keras 3;
- TFLite export;
- evaluation with per-class metrics;
- a command-line tool.

> **Origin.** This project is based on Daniel Bourke's [food-not-food](https://github.com/mrdbourke/food-not-food) (MIT License). From that project come:
> - the dataset scripts (`data_download/`, `data_processing/`, `extras/`, `utils/`);
> - the notebooks;
> - the word lists in `data/`;
> - the sample images;
> - the pre-trained 2022 model.
>
> This repository adds the `food_not_food` package. It replaces the original training script, which depended on TFLite Model Maker; Model Maker is no longer maintained and no longer installs on current Python and TensorFlow. The package also adds runtime-independent inference, folder evaluation, a CLI, tests and CI.

```console
$ food-not-food predict test_food_not_food_images/*
not_food   84.4%  test_food_not_food_images/apple_macbook_pro.jpg
food       66.0%  test_food_not_food_images/chair.jpg
food       92.2%  test_food_not_food_images/chicken_wings.jpeg
not_food   86.3%  test_food_not_food_images/hat.jpg
food       84.8%  test_food_not_food_images/pizza-dad.jpeg
food       98.0%  test_food_not_food_images/ramen.jpeg
food       96.9%  test_food_not_food_images/steak.jpeg
food       95.7%  test_food_not_food_images/sushi.jpeg
not_food   97.3%  test_food_not_food_images/tesla_cyber_truck.jpg
not_food   90.2%  test_food_not_food_images/tree.jpg
```

The bundled model gets 9 of the 10 sample images right. It calls the chair food, and the original evaluation script gives the same answer. Ten images are a sanity check, not a benchmark: use `food-not-food evaluate` on a held-out split for real numbers.

## Quick start

```bash
git clone https://github.com/u-azizbek/food-detection.git
cd food-detection
python -m venv .venv && source .venv/bin/activate

pip install -e ".[litert,dev]"     # inference only: LiteRT runtime (Linux, Windows, Apple silicon)
# or
pip install -e ".[train,dev]"      # training as well: TensorFlow (Intel Mac: tensorflow==2.16.2)
```

```bash
food-not-food predict photo.jpg another.png --json
food-not-food evaluate data/test                 # data/test/food/*.jpg, data/test/not_food/*.jpg
food-not-food train --train-dir data/train --test-dir data/test --epochs 5 --fine-tune-epochs 3
pytest -q                                        # 16 tests
```

From Python:

```python
from food_not_food import FoodClassifier

clf = FoodClassifier()                     # bundled 2022 model, or FoodClassifier("models/my.tflite")
p = clf.predict("ramen.jpeg")
print(p.label, p.confidence, p.scores)     # food 0.98 {'food': 0.98, 'not_food': 0.02}
```

## What the package does

| Module | Purpose |
|---|---|
| [`inference.py`](food_not_food/inference.py) | Loads any 2-class TFLite model with the lightest available runtime: LiteRT, then `tflite-runtime`, then TensorFlow. Handles uint8 and float inputs and de-quantises outputs. Images are prepared with Pillow (EXIF rotation, grayscale and PNG support), so inference does not need TensorFlow. |
| [`train.py`](food_not_food/train.py) | Keras 3 transfer learning on an ImageNet backbone (EfficientNetV2-B0, MobileNetV3-Small or MobileNetV3-Large). See below. |
| [`evaluate.py`](food_not_food/evaluate.py) | Accuracy, per-class precision, recall and F1, a confusion matrix and a list of misclassified files, for any folder of labelled images. |
| [`cli.py`](food_not_food/cli.py) | `food-not-food predict \| evaluate \| train` |

Training in `train.py` works like this:
- augmentation layers are used during training only;
- training starts with a frozen backbone, followed by optional fine-tuning with BatchNorm layers kept frozen;
- early stopping restores the best weights;
- the model is exported to TFLite with dynamic-range quantisation, with a `.labels.txt` file next to it.

The tests check:
- the bundled model on the sample images;
- preprocessing edge cases;
- evaluation and the CLI;
- a training smoke test: train a tiny network, export it to TFLite, reload it through the inference path and evaluate it.

CI runs the inference tests on LiteRT and the full suite on TensorFlow.

## Building the dataset

The dataset scripts are unchanged from the original project and need its older dependency versions (`requirements-data.txt`, Python ≤ 3.9). Run each from inside its folder.

```bash
cd data_download   && python download_food101.py                      # Food-101 (~5 GB)
cd data_download   && python download_open_images.py --num_samples 100 # Open Images via FiftyOne
cd data_processing && python extract_food101.py --num_samples 1000
cd data_processing && python extract_open_images.py                   # labels food / not_food with data/food_list.txt
cd data_processing && python move_images.py                           # -> data/food, data/not_food
cd data_processing && python data_splitting.py                        # -> data/train, data/test (80 / 20)
```

Open Images labels are sorted into food and not-food automatically, using a word list derived from NLTK (`data/food_list.txt`) instead of manual labelling.

## Project structure

```
food_not_food/            inference, training, evaluation, CLI  (this repository)
tests/                    pytest suite, incl. a train -> export -> reload smoke test
.github/workflows/ci.yml  LiteRT and TensorFlow jobs
models/                   2022 EfficientNet-Lite0 model (uint8 input, 224×224)
data_download/  data_processing/  extras/  utils/  notebooks/  data/   from food-not-food
test_food_not_food_images/  10 sample images
```

## Credits

- [Daniel Bourke, food-not-food](https://github.com/mrdbourke/food-not-food), MIT License: dataset pipeline, notebooks, word lists, sample images and the pre-trained model.
- Datasets: [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) and [Open Images V6](https://storage.googleapis.com/openimages/web/index.html).

Licensed under the MIT License; see [LICENSE](LICENSE), which keeps the original copyright notice.
