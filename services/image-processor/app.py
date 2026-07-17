"""
PixelHumanizr Pro - Flask Image Processing API

Serves on port 6800 (internal). The Express api-server proxies requests here.
"""

import os
import io
import json
import uuid
import base64
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, request, jsonify, send_file, abort
from flask_cors import CORS

from humanizer import humanize

app = Flask(__name__)
CORS(app)

# Storage directories — relative to this file
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"
IMAGES_DIR = DATA_DIR / "images"
GALLERY_FILE = DATA_DIR / "gallery.json"

DATA_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Gallery helpers
# ---------------------------------------------------------------------------

def _load_gallery() -> list:
    if not GALLERY_FILE.exists():
        return []
    try:
        with open(GALLERY_FILE, "r") as f:
            return json.load(f)
    except Exception:
        return []


def _save_gallery(items: list) -> None:
    with open(GALLERY_FILE, "w") as f:
        json.dump(items, f, indent=2)


def _image_url(filename: str) -> str:
    """Build the public URL for a stored image."""
    return f"/api/images/{filename}"


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/images/<filename>")
def serve_image(filename: str):
    """Serve stored images."""
    path = IMAGES_DIR / filename
    if not path.exists() or not path.is_file():
        abort(404)
    return send_file(str(path), mimetype="image/png")


@app.route("/humanize", methods=["POST"])
def humanize_image():
    """
    Accepts multipart/form-data with:
      - file: image file (PNG, JPEG, GIF, BMP)
      - intensity: gentle | medium | strong  (default: medium)
      - jitterEdges: bool  (default: true)
      - addImperfections: bool  (default: true)
      - varyShrading: bool  (default: true)
      - breakSymmetry: bool  (default: true)
      - handDither: bool  (default: true)
    Returns a GalleryItem JSON object.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    raw_bytes = file.read()
    if len(raw_bytes) == 0:
        return jsonify({"error": "Empty file"}), 400

    # Parse options
    intensity = request.form.get("intensity", "medium").lower()
    if intensity not in ("gentle", "medium", "strong"):
        intensity = "medium"

    def _bool(key: str, default: bool = True) -> bool:
        val = request.form.get(key, str(default)).lower()
        return val in ("true", "1", "yes")

    options = {
        "jitterEdges":      _bool("jitterEdges"),
        "addImperfections": _bool("addImperfections"),
        "varyShrading":     _bool("varyShrading"),
        "breakSymmetry":    _bool("breakSymmetry"),
        "handDither":       _bool("handDither"),
    }

    # Process image
    try:
        processed_bytes = humanize(
            raw_bytes,
            intensity=intensity,
            jitter_edges=options["jitterEdges"],
            add_imperfections=options["addImperfections"],
            vary_shading=options["varyShrading"],
            break_symmetry=options["breakSymmetry"],
            hand_dither=options["handDither"],
        )
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

    # Save both original and processed
    item_id = str(uuid.uuid4())
    original_filename = f"{item_id}_original.png"
    processed_filename = f"{item_id}_processed.png"

    # Save original as PNG
    try:
        from PIL import Image
        orig_img = Image.open(io.BytesIO(raw_bytes)).convert("RGBA")
        orig_buf = io.BytesIO()
        orig_img.save(orig_buf, format="PNG", compress_level=6)
        with open(IMAGES_DIR / original_filename, "wb") as f:
            f.write(orig_buf.getvalue())
    except Exception:
        with open(IMAGES_DIR / original_filename, "wb") as f:
            f.write(raw_bytes)

    with open(IMAGES_DIR / processed_filename, "wb") as f:
        f.write(processed_bytes)

    # Build gallery item
    now = datetime.now(timezone.utc).isoformat()
    original_name = file.filename or "image.png"
    item = {
        "id": item_id,
        "originalUrl": _image_url(original_filename),
        "processedUrl": _image_url(processed_filename),
        "createdAt": now,
        "filename": original_name,
        "intensity": intensity,
        "options": options,
    }

    # Prepend to gallery (newest first)
    gallery = _load_gallery()
    gallery.insert(0, item)
    # Keep max 50 items
    if len(gallery) > 50:
        # Delete files for old items
        for old in gallery[50:]:
            for key in ("originalUrl", "processedUrl"):
                fn = old.get(key, "").split("/")[-1]
                if fn:
                    (IMAGES_DIR / fn).unlink(missing_ok=True)
        gallery = gallery[:50]
    _save_gallery(gallery)

    return jsonify(item), 200


@app.route("/gallery", methods=["GET"])
def get_gallery():
    return jsonify(_load_gallery()), 200


@app.route("/gallery/<item_id>", methods=["DELETE"])
def delete_gallery_item(item_id: str):
    gallery = _load_gallery()
    item = next((g for g in gallery if g["id"] == item_id), None)
    if item is None:
        return jsonify({"error": "Not found"}), 404

    # Delete image files
    for key in ("originalUrl", "processedUrl"):
        fn = item.get(key, "").split("/")[-1]
        if fn:
            (IMAGES_DIR / fn).unlink(missing_ok=True)

    gallery = [g for g in gallery if g["id"] != item_id]
    _save_gallery(gallery)
    return "", 204


@app.route("/healthz")
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("FLASK_PORT", 6800))
    app.run(host="0.0.0.0", port=port, debug=False)
