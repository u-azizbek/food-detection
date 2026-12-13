# Food Detection: Food vs. Not Food Classifier

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![TFLite](https://img.shields.io/badge/TensorFlow%20Lite-on--device-425066)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning pipeline that trains a lightweight binary image classifier to decide whether a photo contains food. The model is a fine-tuned **EfficientNet-Lite0** exported to **TensorFlow Lite** for fast, on-device inference.

**Highlights**

- **Complete pipeline**: dataset download → automatic labelling → train/test split → fine-tuning → TFLite export → single-image inference, each as a CLI script.
- **Automatic labelling**: Open Images classes are sorted into food / not food with an NLTK-derived word list instead of manual labels.
- **Built for mobile**: EfficientNet-Lite0 at 224 × 224 input keeps the model small and fast enough for phones and edge devices.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Setup](#setup)
- [Pipeline Walkthrough](#pipeline-walkthrough)
  - [1. Download Data](#1-download-data)
  - [2. Extract & Organize Images](#2-extract--organize-images)
  - [3. Split into Train / Test](#3-split-into-train--test)
  - [4. Train the Model](#4-train-the-model)
  - [5. Evaluate on a Single Image](#5-evaluate-on-a-single-image)
- [Pre-trained Model](#pre-trained-model)
- [Dataset Details](#dataset-details)
- [Model Architecture](#model-architecture)
- [Test Images](#test-images)
- [Acknowledgements](#acknowledgements)

---

## Overview

This project answers a simple question: **is this image food?**

It uses two public datasets — [Food-101](https://www.kaggle.com/dansbecker/food-101) (food images) and [Open Images V6](https://storage.googleapis.com/openimages/web/index.html) (mixed food/non-food images) — to build a balanced binary classifier with two output classes:

| Class | Description |
|-------|-------------|
| `food` | The image contains food |
| `not_food` | The image does not contain food |

The model is a fine-tuned **EfficientNet-Lite0** backbone, exported as a `.tflite` file suitable for mobile and edge deployment.

---

## Project Structure

```
food-detection/
├── data/                        # Data lists and metadata
│   ├── food_list.txt            # NLTK-derived food word list
│   ├── non_food_list.txt        # Non-food word list
│   ├── open_images_food_classes.csv
│   └── words.txt
├── data_download/               # Scripts to download raw datasets
│   ├── download_food101.py      # Downloads Food-101 from GCS
│   └── download_open_images.py  # Downloads Open Images via FiftyOne
├── data_processing/             # Scripts to prepare data for training
│   ├── extract_food101.py       # Samples images from Food-101
│   ├── extract_open_images.py   # Sorts Open Images into food/not_food
│   ├── move_images.py           # Consolidates images into data/food & data/not_food
│   └── data_splitting.py        # Creates 80/20 train/test split
├── extras/
│   └── extract_food_5k.py
├── model_building/
│   └── train_model.py           # Trains and exports TFLite model
├── model_eval/
│   └── model_eval.py            # Runs inference on a single image
├── models/                      # Saved TFLite model files
│   └── 2022-03-18_food_not_food_model_efficientnet_lite0_v1.tflite
├── notebooks/                   # Exploratory Jupyter notebooks
├── test_food_not_food_images/   # Sample images for quick testing
├── utils/
│   ├── cleanup.py               # Removes temporary data directories
│   └── helper_functions.py      # Shared utilities (image loading, confusion matrix)
└── requirements.txt
```

---

## Requirements

- Python 3.8+
- pip

Install all dependencies with:

```bash
pip install -r requirements.txt
```

Key dependencies:

| Package | Version | Purpose |
|---------|---------|---------|
| `tensorflow` | 2.6.2 | Core ML framework |
| `tflite_model_maker` | 0.3.2 | Fine-tuning & TFLite export |
| `fiftyone` | 0.14.0 | Open Images download & exploration |
| `pandas` | 1.3.4 | Label file processing |
| `scikit_learn` | 1.0.2 | Evaluation metrics |
| `matplotlib` | 3.4.3 | Plotting |
| `tqdm` | 4.62.3 | Progress bars |

> **Note:** `tflite_model_maker` requires TensorFlow 2.x and does not currently support Apple Silicon (M1/M2) natively. Use an x86_64 environment or Rosetta on macOS.

---

## Setup

```bash
git clone https://github.com/u-azizbek/food-detection.git
cd food-detection
pip install -r requirements.txt
```

---

## Pipeline Walkthrough

All data scripts are run from inside their respective directories (paths in the scripts are relative).

### 1. Download Data

**Food-101** (food images only):

```bash
cd data_download
python download_food101.py
```

Downloads and unzips `101_food_classes_all_data.zip` (~5 GB) into the current directory.

**Open Images** (mixed food and non-food images):

```bash
cd data_download
python download_open_images.py \
  --targ_dir ../data/open_images \
  --num_samples 100 \
  --seed 42
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--targ_dir` | `../data/open_images` | Where to save images |
| `--num_samples` | `100` | Samples per split (train/val/test), actual total = 3× |
| `--seed` | `42` | Reproducibility seed |

---

### 2. Extract & Organize Images

**Extract a random sample from Food-101:**

```bash
cd data_processing
python extract_food101.py \
  --targ_dir ../data/101_food_classes_all_data \
  --dest_dir ../data/101_food_classes_all_data_extracted \
  --num_samples 1000 \
  --seed 42
```

**Extract food/not_food images from Open Images:**

```bash
cd data_processing
python extract_open_images.py \
  --targ_dir ../data/open_images \
  --dest_dir ../data/open_images_extracted
```

This script uses `data/food_list.txt` (derived from NLTK) to automatically classify Open Images labels as food or non-food.

**Move all extracted images into unified food / not_food directories:**

```bash
cd data_processing
python move_images.py
```

After this step the layout will be:

```
data/
├── food/          ← all food images (*.jpg)
└── not_food/      ← all non-food images (*.jpg)
```

**Clean up temporary extraction folders (optional):**

```bash
cd utils
python cleanup.py
```

---

### 3. Split into Train / Test

Creates an 80/20 train/test split:

```bash
cd data_processing
python data_splitting.py
```

Output structure:

```
data/
├── train/
│   ├── food/
│   └── not_food/
└── test/
    ├── food/
    └── not_food/
```

---

### 4. Train the Model

```bash
cd model_building
python train_model.py \
  --train_dir ../data/train \
  --test_dir ../data/test \
  --export_dir ../models/ \
  --epochs 5 \
  --model_spec efficientnet_lite0 \
  --use_data_aug True
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--train_dir` | `../data/train` | Training data directory |
| `--test_dir` | `../data/test` | Test data directory |
| `--export_dir` | `../models/` | Where to save the trained model |
| `--epochs` | `5` | Number of training epochs |
| `--model_spec` | `efficientnet_lite0` | Backbone: `efficientnet_lite0` through `efficientnet_lite4` |
| `--use_data_aug` | `True` | Enable data augmentation |

The trained model is saved as:

```
models/YYYY-MM-DD_food_not_food_model_<spec>_v<N>.tflite
```

---

### 5. Evaluate on a Single Image

Run inference with a pre-trained TFLite model on any image:

```bash
cd model_eval
python model_eval.py \
  --model_path ../models/2022-03-18_food_not_food_model_efficientnet_lite0_v1.tflite \
  --image_path ../test_food_not_food_images/pizza-dad.jpeg
```

| Argument | Default | Description |
|----------|---------|-------------|
| `--model_path` | `../models/food_not_food_model_v5.tflite` | Path to `.tflite` model |
| `--image_path` | `../test_food_not_food_images/chicken_wings.jpeg` | Path to test image |

**Example output:**

```
[INFO] Loading model from '../models/2022-03-18_food_not_food_model_efficientnet_lite0_v1.tflite'...
[INFO] Loading image from ../test_food_not_food_images/pizza-dad.jpeg...
[INFO] Making prediction on image...
[INFO] Model prediction: food
[INFO] Model outputs: [[0.97 0.03]]
```

---

## Pre-trained Model

A pre-trained model is included in the `models/` directory:

| File | Backbone | Training date |
|------|----------|---------------|
| `2022-03-18_food_not_food_model_efficientnet_lite0_v1.tflite` | EfficientNet-Lite0 | 2022-03-18 |

---

## Dataset Details

| Dataset | Role | Source |
|---------|------|--------|
| [Food-101](https://www.kaggle.com/dansbecker/food-101) | Food images (positive class) | 101 food categories, 101,000 images total |
| [Open Images V6](https://storage.googleapis.com/openimages/web/index.html) | Food + non-food images (both classes) | ~9M images, accessed via FiftyOne |

Food/non-food classification of Open Images labels is performed automatically using a word list (`data/food_list.txt`) generated from the NLTK corpus.

---

## Model Architecture

| Property | Value |
|----------|-------|
| Backbone | EfficientNet-Lite0 |
| Input size | 224 × 224 × 3 (uint8) |
| Output classes | 2 (`food`, `not_food`) |
| Export format | TensorFlow Lite (`.tflite`) |
| Training framework | TFLite Model Maker |

EfficientNet-Lite0 is chosen for its balance of accuracy and small model size, making it suitable for mobile and embedded deployment.

---

## Test Images

Sample images for quick evaluation are in `test_food_not_food_images/`:

| Image | Expected class |
|-------|---------------|
| `chicken_wings.jpeg` | food |
| `pizza-dad.jpeg` | food |
| `ramen.jpeg` | food |
| `steak.jpeg` | food |
| `sushi.jpeg` | food |
| `apple_macbook_pro.jpg` | not_food |
| `chair.jpg` | not_food |
| `hat.jpg` | not_food |
| `tesla_cyber_truck.jpg` | not_food |
| `tree.jpg` | not_food |

---

## Acknowledgements

This project is based on Daniel Bourke's open-source [food-not-food](https://github.com/mrdbourke/food-not-food) project (MIT License). The pre-trained model in `models/` and the training logs in `notebooks/model_building.ipynb` come from that original work. Datasets: [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/) and [Open Images V6](https://storage.googleapis.com/openimages/web/index.html).
