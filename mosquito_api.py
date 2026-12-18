"""
IVDP - Mosquito detection API (Flask blueprint)
===============================================

Routes
------
GET  /api/mosquito/status   model / library availability (never loads the model)
POST /api/mosquito/detect   multipart form-data, field name: "image"

The page itself (GET /mosquito) is still served by app.py and is unchanged.
"""

import logging
import os

from flask import Blueprint, jsonify, request

from mosquito_detector import DetectorError, get_detector

logger = logging.getLogger(__name__)

mosquito_bp = Blueprint("mosquito_api", __name__)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}

try:
    MAX_UPLOAD_MB = float(os.getenv("MAX_UPLOAD_MB", "10"))
except ValueError:
    MAX_UPLOAD_MB = 10.0

MAX_UPLOAD_BYTES = int(MAX_UPLOAD_MB * 1024 * 1024)


def _error(message, status):
    return jsonify({"success": False, "error": message}), status


# =========================================================
# STATUS
# =========================================================

@mosquito_bp.route("/api/mosquito/status")
def mosquito_status():
    return jsonify(get_detector().status())


# =========================================================
# DETECT
# =========================================================

@mosquito_bp.route("/api/mosquito/detect", methods=["POST"])
def mosquito_detect():

    file = request.files.get("image")

    if file is None or not file.filename:
        return _error("No image uploaded. Please choose an image.", 400)

    extension = file.filename.rsplit(".", 1)[-1].lower() \
        if "." in file.filename else ""

    if extension not in ALLOWED_EXTENSIONS:
        return _error("Unsupported file type. Use JPG, JPEG or PNG.", 400)

    # Read at most limit + 1 bytes so oversized uploads are rejected
    # without loading them fully into memory.
    image_bytes = file.stream.read(MAX_UPLOAD_BYTES + 1)

    if not image_bytes:
        return _error("The uploaded file is empty.", 400)

    if len(image_bytes) > MAX_UPLOAD_BYTES:
        return _error(
            f"Image is too large. Maximum size is {MAX_UPLOAD_MB:g} MB.",
            413,
        )

    try:
        return jsonify(get_detector().detect(image_bytes))

    except DetectorError as exc:
        return _error(str(exc), exc.status_code)

    except Exception:
        logger.exception("Mosquito detection failed")
        return _error("Detection failed due to an internal error.", 500)
