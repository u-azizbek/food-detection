"""food-not-food: predict, evaluate and train.

    food-not-food predict IMAGE [IMAGE ...] [--model PATH] [--json]
    food-not-food evaluate DIR [--model PATH]          # DIR/food/*.jpg, DIR/not_food/*.jpg
    food-not-food train --train-dir data/train --test-dir data/test [--epochs 5] ...
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .inference import DEFAULT_MODEL


def cmd_predict(args) -> int:
    from .inference import FoodClassifier
    clf = FoodClassifier(args.model)
    results = []
    for image in args.images:
        p = clf.predict(image)
        results.append({"image": image, "label": p.label, "confidence": round(p.confidence, 4)})
        if not args.json:
            print(f"{p.label:<9} {p.confidence:6.1%}  {image}")
    if args.json:
        print(json.dumps(results, indent=2))
    return 0


def cmd_evaluate(args) -> int:
    from .evaluate import evaluate_folder
    from .inference import FoodClassifier
    report = evaluate_folder(args.directory, FoodClassifier(args.model))
    print(report.to_markdown())
    for path, true, predicted in report.mistakes:
        print(f"- {path}: {true} predicted as {predicted}")
    return 0


def cmd_train(args) -> int:
    from .train import TrainConfig, train
    cfg = TrainConfig(train_dir=Path(args.train_dir), test_dir=Path(args.test_dir) if args.test_dir else None,
                      export_path=Path(args.export), backbone=args.backbone, image_size=args.image_size,
                      batch_size=args.batch_size, epochs=args.epochs, fine_tune_epochs=args.fine_tune_epochs,
                      validation_split=args.validation_split)
    print(json.dumps(train(cfg), indent=2))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="food-not-food", description="Food / not-food image classifier.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify one or more images")
    p.add_argument("images", nargs="+")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_predict)

    p = sub.add_parser("evaluate", help="accuracy, per-class metrics and confusion matrix on a folder")
    p.add_argument("directory")
    p.add_argument("--model", default=str(DEFAULT_MODEL))
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("train", help="train with Keras and export a .tflite model (needs tensorflow)")
    p.add_argument("--train-dir", required=True)
    p.add_argument("--test-dir")
    p.add_argument("--export", default="models/food_not_food.tflite")
    p.add_argument("--backbone", default="efficientnetv2b0",
                   choices=["efficientnetv2b0", "mobilenetv3small", "mobilenetv3large"])
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--fine-tune-epochs", type=int, default=0)
    p.add_argument("--validation-split", type=float, default=0.1)
    p.set_defaults(func=cmd_train)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
