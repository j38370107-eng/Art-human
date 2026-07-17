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
      - intensity: gentle | medium | strong | extreme  (default: medium)
      - jitterEdges: bool
      - addImperfections: bool
      - varyShrading: bool
      - breakSymmetry: bool
      - handDither: bool
      - heavyEdgeJitter: bool  (NEW)
      - strongDither: bool     (NEW)
      - highImperfection: bool (NEW)
      - maxAsymmetry: bool     (NEW)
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
    if intensity not in ("gentle", "medium", "strong", "extreme"):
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
        "heavyEdgeJitter":  _bool("heavyEdgeJitter", default=False),
        "strongDither":     _bool("strongDither",    default=False),
        "highImperfection": _bool("highImperfection", default=False),
        "maxAsymmetry":     _bool("maxAsymmetry",    default=False),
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
            heavy_edge_jitter=options["heavyEdgeJitter"],
            strong_dither=options["strongDither"],
            high_imperfection=options["highImperfection"],
            max_asymmetry=options["maxAsymmetry"],
        )
    except Exception as e:
        return jsonify({"error": f"Processing failed: {str(e)}"}), 500

    # Save both original and processed
    item_id = str(uuid.uuid4())
    original_filename = f"{item_id}_original.png"
    processed_filename = f"{item_id}_processed.png"

    # Save original as PNG
    try:
        orig_img = __import__("PIL.Image", fromlist=["Image"]).open(io.BytesIO(raw_bytes))
        orig_path = IMAGES_DIR / original_filename
        orig_img.save(str(orig_path), format="PNG")
    except Exception:
        with open(IMAGES_DIR / original_filename, "wb") as f:
            f.write(raw_bytes)

    # Save processed
    with open(IMAGES_DIR / processed_filename, "wb") as f:
        f.write(processed_bytes)

    # Build gallery entry
    now = datetime.now(timezone.utc).isoformat()
    item = {
        "id": item_id,
        "originalUrl": _image_url(original_filename),
        "processedUrl": _image_url(processed_filename),
        "createdAt": now,
        "filename": file.filename,
        "intensity": intensity,
        "options": options,
    }

    gallery = _load_gallery()
    gallery.insert(0, item)
    _save_gallery(gallery)

    return jsonify(item), 200


@app.route("/gallery", methods=["GET"])
def get_gallery():
    """Return the gallery, newest first."""
    return jsonify(_load_gallery()), 200


@app.route("/gallery/<item_id>", methods=["DELETE"])
def delete_gallery_item(item_id: str):
    """Delete a gallery item and its images."""
    gallery = _load_gallery()
    new_gallery = [i for i in gallery if i["id"] != item_id]
    if len(new_gallery) == len(gallery):
        return jsonify({"error": "Not found"}), 404

    # Remove image files
    for suffix in ("_original.png", "_processed.png"):
        path = IMAGES_DIR / f"{item_id}{suffix}"
        if path.exists():
            path.unlink()

    _save_gallery(new_gallery)
    return "", 204


@app.route("/healthz", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("FLASK_PORT", 6800))
    app.run(host="0.0.0.0", port=port)
