"""
IVDP - Mosquito recognition engine (YOLO / Ultralytics)
=======================================================

Self-contained module used by ``mosquito_api.py``.

Design goals
------------
* Importing this module is cheap and never fails: heavy libraries
  (ultralytics / torch / numpy / PIL / cv2) are imported lazily, the first
  time a detection is requested. The rest of the platform (risk, forecast,
  hotspots, AI chat) therefore keeps working even if YOLO is not installed
  or no trained weights exist yet.
* The model is loaded once and reused (thread-safe).
* Works with both YOLO *detection* models (bounding boxes) and YOLO
  *classification* models (``yolov8n-cls`` style) - the task is read from
  the loaded weights.
* Species names come from the model itself (``model.names``), so retraining
  with different classes needs no code change.

Configuration (all optional, set in ``.env``)
---------------------------------------------
YOLO_MODEL_PATH   path to trained weights   (default: models/mosquito_yolo.pt)
YOLO_CONF         confidence threshold      (default: 0.25)
YOLO_IOU          NMS IoU threshold         (default: 0.45)
YOLO_IMGSZ        inference image size      (default: 640)
YOLO_DEVICE       "cpu", "0", "cuda:0" ...  (default: auto)
"""

import base64
import io
import os
import threading
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "mosquito_yolo.pt"

# Longest side of the annotated image returned to the browser (pixels).
MAX_ANNOTATED_SIDE = 1280


# =========================================================
# EXCEPTIONS
# =========================================================

class DetectorError(Exception):
    """Base class. ``status_code`` is the suggested HTTP status."""
    status_code = 500


class ModelNotAvailableError(DetectorError):
    """YOLO library or trained weights are missing."""
    status_code = 503


class InvalidImageError(DetectorError):
    """Uploaded bytes are not a readable image."""
    status_code = 400


# =========================================================
# SPECIES KNOWLEDGE BASE
# =========================================================
# Matched by substring against the model's class name, so classes such as
# "aedes", "Aedes_aegypti" or "aedes albopictus" all resolve correctly.

SPECIES_INFO = {
    "aedes": {
        "genus": "Aedes",
        "diseases": ["Dengue", "Chikungunya", "Zika", "Yellow Fever"],
        "biting_time": "Daytime (peaks at dawn and late afternoon)",
        "habitat": "Clean stagnant water in containers, tyres, "
                   "coolers and flower pots",
    },
    "anopheles": {
        "genus": "Anopheles",
        "diseases": ["Malaria", "Lymphatic Filariasis"],
        "biting_time": "Dusk to dawn",
        "habitat": "Clean, slow-moving or stagnant water such as "
                   "pools, paddy fields and pond edges",
    },
    "culex": {
        "genus": "Culex",
        "diseases": ["Japanese Encephalitis", "West Nile Virus",
                     "Lymphatic Filariasis"],
        "biting_time": "Night",
        "habitat": "Polluted or organically rich water such as drains, "
                   "septic tanks and sewage pools",
    },
}

GENERIC_INFO = {
    "genus": "Unknown",
    "diseases": [],
    "biting_time": "Not available",
    "habitat": "Not available",
}


def _species_info(class_name):
    key = class_name.lower()
    for token, info in SPECIES_INFO.items():
        if token in key:
            return info
    return GENERIC_INFO


def _display_name(class_name):
    name = str(class_name).replace("_", " ").replace("-", " ").strip()
    return name[:1].upper() + name[1:] if name else "Unknown"


# =========================================================
# DETECTOR
# =========================================================

class MosquitoDetector:

    def __init__(self):
        self.model_path = Path(
            os.getenv("YOLO_MODEL_PATH", str(DEFAULT_MODEL_PATH))
        )
        if not self.model_path.is_absolute():
            self.model_path = BASE_DIR / self.model_path

        self.conf = self._env_float("YOLO_CONF", 0.25)
        self.iou = self._env_float("YOLO_IOU", 0.45)
        self.imgsz = int(self._env_float("YOLO_IMGSZ", 640))
        self.device = os.getenv("YOLO_DEVICE", "").strip() or None

        self._model = None
        self._load_error = None
        self._lock = threading.Lock()

    # -----------------------------------------------------
    @staticmethod
    def _env_float(name, default):
        try:
            return float(os.getenv(name, default))
        except (TypeError, ValueError):
            return float(default)

    def _display_path(self):
        try:
            return str(self.model_path.relative_to(BASE_DIR))
        except ValueError:
            return self.model_path.name

    # -----------------------------------------------------
    # MODEL LOADING
    # -----------------------------------------------------

    def _load_model(self):
        """Load weights once. Must be called while holding self._lock."""

        if self._model is not None:
            return self._model

        if not self.model_path.is_file():
            raise ModelNotAvailableError(
                "Trained YOLO weights not found "
                f"('{self._display_path()}'). Train the model with "
                "'python train_yolo.py' or place your weights there "
                "(or set YOLO_MODEL_PATH in .env)."
            )

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise ModelNotAvailableError(
                "The 'ultralytics' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        try:
            self._model = YOLO(str(self.model_path))
        except Exception as exc:
            raise ModelNotAvailableError(
                f"Could not load YOLO weights: {exc}"
            ) from exc

        return self._model

    # -----------------------------------------------------
    # STATUS (does not load the model)
    # -----------------------------------------------------

    def status(self):

        try:
            import ultralytics  # noqa: F401
            library_ok = True
        except ImportError:
            library_ok = False

        weights_ok = self.model_path.is_file()

        if not library_ok:
            reason = "ultralytics is not installed"
        elif not weights_ok:
            reason = "trained weights not found"
        else:
            reason = None

        info = {
            "available": library_ok and weights_ok,
            "library_installed": library_ok,
            "weights_found": weights_ok,
            "model_file": self.model_path.name,
            "loaded": self._model is not None,
            "confidence_threshold": self.conf,
            "reason": reason,
        }

        if self._model is not None:
            info["task"] = getattr(self._model, "task", "detect")
            info["classes"] = list(self._model.names.values())

        return info

    # -----------------------------------------------------
    # IMAGE DECODING
    # -----------------------------------------------------

    @staticmethod
    def _decode_image(image_bytes):
        """bytes -> BGR numpy array (the format Ultralytics expects)."""

        try:
            import numpy as np
            from PIL import Image, ImageOps
        except ImportError as exc:
            raise ModelNotAvailableError(
                "Image libraries are missing. "
                "Run: pip install -r requirements.txt"
            ) from exc

        try:
            image = Image.open(io.BytesIO(image_bytes))
            image.load()
        except Exception as exc:
            raise InvalidImageError(
                "The uploaded file is not a valid image."
            ) from exc

        # Respect phone-camera rotation and drop alpha / palette modes.
        image = ImageOps.exif_transpose(image).convert("RGB")

        rgb = np.asarray(image)
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        return bgr

    # -----------------------------------------------------
    # ANNOTATED IMAGE
    # -----------------------------------------------------

    @staticmethod
    def _encode_annotated(plot_bgr):
        import cv2

        height, width = plot_bgr.shape[:2]
        longest = max(height, width)

        if longest > MAX_ANNOTATED_SIDE:
            scale = MAX_ANNOTATED_SIDE / float(longest)
            plot_bgr = cv2.resize(
                plot_bgr,
                (int(width * scale), int(height * scale)),
                interpolation=cv2.INTER_AREA,
            )

        ok, buffer = cv2.imencode(
            ".jpg", plot_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
        )

        if not ok:
            return None

        encoded = base64.b64encode(buffer.tobytes()).decode("ascii")

        return "data:image/jpeg;base64," + encoded

    # -----------------------------------------------------
    # RESULT PARSING
    # -----------------------------------------------------

    @staticmethod
    def _build_detection(class_name, confidence, bbox=None):

        info = _species_info(class_name)

        return {
            "species": _display_name(class_name),
            "class_name": str(class_name),
            "genus": info["genus"],
            "confidence": round(float(confidence) * 100, 1),
            "diseases": list(info["diseases"]),
            "biting_time": info["biting_time"],
            "habitat": info["habitat"],
            "bbox": bbox,
        }

    def _parse_detect(self, result, names):

        detections = []

        boxes = result.boxes

        if boxes is not None and len(boxes) > 0:

            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            classes = boxes.cls.cpu().numpy().astype(int)

            for box, conf, cls_id in zip(xyxy, confs, classes):

                detections.append(
                    self._build_detection(
                        names[int(cls_id)],
                        conf,
                        [round(float(v), 1) for v in box],
                    )
                )

        return detections

    def _parse_classify(self, result, names):

        probs = result.probs

        if probs is None:
            return []

        top = int(probs.top1)
        conf = float(probs.top1conf)

        if conf < self.conf:
            return []

        return [self._build_detection(names[top], conf)]

    # -----------------------------------------------------
    # PUBLIC API
    # -----------------------------------------------------

    def detect(self, image_bytes):
        """Run YOLO on raw image bytes and return a JSON-friendly dict."""

        bgr = self._decode_image(image_bytes)
        height, width = bgr.shape[:2]

        # One inference at a time: keeps memory predictable on small
        # servers and avoids concurrent use of a shared model object.
        with self._lock:

            model = self._load_model()

            started = time.perf_counter()

            kwargs = {
                "source": bgr,
                "conf": self.conf,
                "imgsz": self.imgsz,
                "verbose": False,
            }

            if self.device:
                kwargs["device"] = self.device

            task = getattr(model, "task", "detect")

            if task != "classify":
                kwargs["iou"] = self.iou

            results = model.predict(**kwargs)

            elapsed_ms = round((time.perf_counter() - started) * 1000)

            result = results[0]
            names = model.names

            if task == "classify":
                detections = self._parse_classify(result, names)
            else:
                detections = self._parse_detect(result, names)

            annotated = None

            try:
                annotated = self._encode_annotated(result.plot())
            except Exception:
                annotated = None

        # -------------------------------------------------
        # SUMMARY
        # -------------------------------------------------

        detections.sort(key=lambda d: d["confidence"], reverse=True)

        by_species = {}

        for item in detections:
            by_species[item["species"]] = (
                by_species.get(item["species"], 0) + 1
            )

        return {
            "success": True,
            "mosquito_detected": len(detections) > 0,
            "primary": detections[0] if detections else None,
            "detections": detections,
            "summary": {
                "total": len(detections),
                "by_species": by_species,
            },
            "annotated_image": annotated,
            "image": {"width": width, "height": height},
            "inference_ms": elapsed_ms,
            "model": {
                "file": self.model_path.name,
                "task": task,
                "confidence_threshold": self.conf,
            },
        }


# =========================================================
# SHARED INSTANCE
# =========================================================

_detector = None
_detector_lock = threading.Lock()


def get_detector():
    """Return the process-wide detector (created on first use)."""

    global _detector

    if _detector is None:
        with _detector_lock:
            if _detector is None:
                _detector = MosquitoDetector()

    return _detector
