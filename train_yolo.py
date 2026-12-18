"""
IVDP - Train the YOLO mosquito recognition model
================================================

Standalone script (not imported by the web app). Trains an Ultralytics YOLO
model on your mosquito dataset and copies the best weights to
``models/mosquito_yolo.pt``, which is where the platform looks for them.

Two modes
---------
detect    (default) bounding-box detection, YOLO-format labels.
          Dataset config: datasets/mosquito/data.yaml
classify  whole-image species classification, folder-per-class images.
          Dataset folder: datasets/mosquito_cls/{train,val}/<class>/*.jpg

Examples
--------
python train_yolo.py
python train_yolo.py --epochs 150 --batch 8 --device 0
python train_yolo.py --task classify --imgsz 224
python train_yolo.py --model yolov8s.pt --imgsz 800
"""

import argparse
import shutil
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_WEIGHTS = BASE_DIR / "models" / "mosquito_yolo.pt"


def parse_args():

    p = argparse.ArgumentParser(description="Train IVDP mosquito YOLO model")

    p.add_argument("--task", choices=["detect", "classify"],
                   default="detect")
    p.add_argument("--data", default=None,
                   help="data.yaml (detect) or dataset folder (classify)")
    p.add_argument("--model", default=None,
                   help="starting weights (default: yolov8n.pt / "
                        "yolov8n-cls.pt, downloaded automatically)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=None,
                   help="default: 640 (detect) / 224 (classify)")
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", default=None,
                   help="'cpu', '0', '0,1' ... (default: auto)")
    p.add_argument("--patience", type=int, default=30,
                   help="early-stopping patience in epochs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--project", default=str(BASE_DIR / "runs" / "mosquito"))
    p.add_argument("--name", default="train")

    return p.parse_args()


def main():

    args = parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("ultralytics is not installed. "
                 "Run: pip install -r requirements.txt")

    if args.task == "detect":
        data = Path(args.data) if args.data else \
            BASE_DIR / "datasets" / "mosquito" / "data.yaml"
        model_name = args.model or "yolov8n.pt"
        imgsz = args.imgsz or 640
    else:
        data = Path(args.data) if args.data else \
            BASE_DIR / "datasets" / "mosquito_cls"
        model_name = args.model or "yolov8n-cls.pt"
        imgsz = args.imgsz or 224

    if not data.is_absolute():
        data = (Path.cwd() / data).resolve()

    if not data.exists():
        sys.exit(f"Dataset not found: {data}\n"
                 "See YOLO_SETUP.md for the expected dataset layout.")

    model = YOLO(model_name)

    train_args = dict(
        data=str(data),
        epochs=args.epochs,
        imgsz=imgsz,
        batch=args.batch,
        patience=args.patience,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
    )

    if args.device:
        train_args["device"] = args.device

    model.train(**train_args)

    best = Path(model.trainer.best)

    if not best.is_file():
        sys.exit(f"Training finished but best weights not found: {best}")

    OUTPUT_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, OUTPUT_WEIGHTS)

    print("\nClasses :", list(YOLO(str(OUTPUT_WEIGHTS)).names.values()))
    print("Weights :", OUTPUT_WEIGHTS)
    print("Start the app with 'python app.py' and open /mosquito.")


if __name__ == "__main__":
    main()
