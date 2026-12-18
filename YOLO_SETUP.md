# Mosquito Recognition (YOLO) – Setup Guide

This adds species recognition to the **Mosquito Detection** page (`/mosquito`).
Nothing else in the platform was changed; if YOLO is not set up yet, the
other pages work exactly as before and the Mosquito page shows a clear message.

## What was added

| File | Purpose |
|---|---|
| `mosquito_detector.py` | YOLO engine (lazy-loaded, thread-safe, detect + classify models) |
| `mosquito_api.py` | Flask blueprint: `POST /api/mosquito/detect`, `GET /api/mosquito/status` |
| `static/mosquito_detection.js / .css` | Front-end logic and styles for the result card |
| `train_yolo.py` | Training script; copies best weights to `models/mosquito_yolo.pt` |
| `datasets/mosquito/data.yaml` | Dataset config template (edit class names) |
| `requirements.txt`, `.env.example` | Dependencies and optional settings |

Edited files: `app.py` (2 lines to register the blueprint) and
`templates/mosquito.html` (extra result fields, stylesheet and script tags;
all existing markup and JS kept).

## 1. Install

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Linux/Mac: source venv/bin/activate)
pip install -r requirements.txt
```

No NVIDIA GPU? Install the much smaller CPU build of PyTorch first:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

## 2. Prepare a dataset

**Detection (recommended)** – YOLO format:

```
datasets/mosquito/
  data.yaml
  images/train/*.jpg   labels/train/*.txt
  images/val/*.jpg     labels/val/*.txt
```

Each `.txt` line: `class_id x_center y_center width height` (0–1).
Annotate with Roboflow, CVAT or LabelImg (export as "YOLO"). Edit `names` in
`data.yaml`. **Keep `aedes`, `anopheles` or `culex` inside each class name**
(e.g. `aedes_aegypti`) – the app uses that to attach genus, diseases,
biting time and habitat.

**Classification (alternative)** – one folder per species:

```
datasets/mosquito_cls/train/aedes/*.jpg
datasets/mosquito_cls/val/aedes/*.jpg   (and anopheles/, culex/ ...)
```

Aim for at least a few hundred varied images per species (angles, lighting,
backgrounds). Public mosquito datasets can be found on Roboflow Universe and
Kaggle; check each licence before use.

## 3. Train

```bash
python train_yolo.py                                  # detection
python train_yolo.py --task classify                  # classification
python train_yolo.py --epochs 150 --batch 8 --device 0
```

The best weights are saved automatically to `models/mosquito_yolo.pt`.
(If you already have a trained `.pt` file, just copy it to that path.)

## 4. Run

```bash
python app.py
```

Open `http://127.0.0.1:5000/mosquito`, upload an image, click
**Analyze Mosquito**. Check `http://127.0.0.1:5000/api/mosquito/status` to
see whether the model is available.

## Optional settings (`.env`)

See `.env.example`: `YOLO_MODEL_PATH`, `YOLO_CONF` (default 0.25),
`YOLO_IOU`, `YOLO_IMGSZ`, `YOLO_DEVICE`, `MAX_UPLOAD_MB`.

## API

`POST /api/mosquito/detect` (multipart, field `image`) returns:

```json
{
  "success": true,
  "mosquito_detected": true,
  "primary": {"species": "Aedes aegypti", "genus": "Aedes", "confidence": 91.0,
              "diseases": ["Dengue", "..."], "bbox": [60, 20, 120, 90]},
  "detections": [ ... ],
  "summary": {"total": 1, "by_species": {"Aedes aegypti": 1}},
  "annotated_image": "data:image/jpeg;base64,...",
  "inference_ms": 85
}
```

Errors return `{"success": false, "error": "..."}` with status 400
(bad file), 413 (too large) or 503 (model/library not available).

## Troubleshooting

* **"Trained YOLO weights not found"** – train a model or copy weights to `models/mosquito_yolo.pt`.
* **"ultralytics is not installed"** – run `pip install -r requirements.txt` inside your venv.
* **Wrong/no disease info** – the class name must contain `aedes`, `anopheles` or `culex`.
* **Too many false detections / misses** – raise/lower `YOLO_CONF`, or add more training images.
