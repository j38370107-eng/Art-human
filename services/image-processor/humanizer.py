"""
PixelHumanizr Pro - Core Image Humanization Pipeline

Removes AI signatures from pixel art while preserving the crisp pixel aesthetic.
Pipeline order:
  1. Metadata & hidden data stripping
  2. Pattern breaking (grid alignment, symmetry disruption)
  3. Edge & pixel replacement (jitter, micro-imperfections)
  4. Shading & color humanization
  5. Texture & wear simulation
  6. Final re-encode passes
"""

import io
import random
import numpy as np
from PIL import Image, ImageFilter
import cv2
from skimage import morphology

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    HAS_PIEXIF = False


# Intensity multipliers for each level
INTENSITY_SCALE = {
    "gentle": 0.35,
    "medium": 0.65,
    "strong": 1.0,
}


def humanize(
    image_bytes: bytes,
    intensity: str = "medium",
    jitter_edges: bool = True,
    add_imperfections: bool = True,
    vary_shading: bool = True,
    break_symmetry: bool = True,
    hand_dither: bool = True,
) -> bytes:
    scale = INTENSITY_SCALE.get(intensity, 0.65)

    # Load image, convert to RGBA for full control
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    arr = np.array(img, dtype=np.int32)

    # Step 1 – Strip metadata
    img = _strip_metadata(img)
    arr = np.array(img, dtype=np.int32)

    # Step 2 – Pattern breaking
    if break_symmetry:
        arr = _break_patterns(arr, scale)

    # Step 3 – Edge jitter & micro-imperfections
    if jitter_edges:
        arr = _jitter_edges(arr, scale)
    if add_imperfections:
        arr = _add_imperfections(arr, scale)

    # Step 4 – Color & shading humanization
    if vary_shading:
        arr = _humanize_colors(arr, scale)

    # Step 5 – Texture & wear
    if add_imperfections:
        arr = _add_texture(arr, scale)

    # Step 6 – Hand dithering
    if hand_dither:
        arr = _hand_dither(arr, scale)

    # Clamp and convert back
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result = Image.fromarray(arr, "RGBA")

    # Step 7 – Multiple re-encode cycles
    result = _multi_encode(result)

    output = io.BytesIO()
    result.save(output, format="PNG", compress_level=6)
    return output.getvalue()


# ---------------------------------------------------------------------------
# Step 1 – Metadata stripping
# ---------------------------------------------------------------------------

def _strip_metadata(img: Image.Image) -> Image.Image:
    """Remove all EXIF, PNG text chunks, and AI metadata."""
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    return clean


# ---------------------------------------------------------------------------
# Step 2 – Pattern breaking
# ---------------------------------------------------------------------------

def _break_patterns(arr: np.ndarray, scale: float) -> np.ndarray:
    """Detect repeating pixel blocks and introduce subtle disruptions."""
    h, w = arr.shape[:2]
    rng = np.random.default_rng(seed=None)

    # Detect potential tile size by autocorrelation on the luminance channel
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    tile_size = _estimate_tile_size(luma)

    if tile_size < 2:
        return arr

    num_disruptions = int(scale * (h * w) / (tile_size * tile_size * 8))

    for _ in range(num_disruptions):
        ty = rng.integers(0, max(1, h - tile_size))
        tx = rng.integers(0, max(1, w - tile_size))

        # Slightly shift a small block by 1 pixel in a random direction
        dy = rng.integers(-1, 2)
        dx = rng.integers(-1, 2)
        if dy == 0 and dx == 0:
            continue

        region = arr[ty:ty + tile_size, tx:tx + tile_size].copy()
        # Roll shifts the region within itself (wrapping) — subtle disruption
        arr[ty:ty + tile_size, tx:tx + tile_size] = np.roll(region, (dy, dx), axis=(0, 1))

    return arr


def _estimate_tile_size(luma: np.ndarray) -> int:
    """Cheap tile-size estimator via row difference autocorrelation."""
    h = luma.shape[0]
    if h < 4:
        return 2
    row_sigs = np.mean(luma, axis=1)
    diffs = np.abs(np.diff(row_sigs))
    # Find period of repetition in the diff signal
    for period in range(2, min(32, h // 2)):
        match = np.mean(np.abs(diffs[period:] - diffs[:-period]))
        if match < 1.5:
            return period
    return 4  # fallback


# ---------------------------------------------------------------------------
# Step 3 – Edge jitter & micro-imperfections
# ---------------------------------------------------------------------------

def _jitter_edges(arr: np.ndarray, scale: float) -> np.ndarray:
    """Add subtle per-pixel jitter along detected edges."""
    h, w = arr.shape[:2]
    rng = np.random.default_rng()

    # Edge detection on luminance
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
    edges = cv2.Canny(luma, 30, 100)
    edge_ys, edge_xs = np.where(edges > 0)

    # Max jitter in pixels
    max_jitter = max(1, int(scale * 2))

    for y, x in zip(edge_ys.tolist(), edge_xs.tolist()):
        if rng.random() > (0.15 + scale * 0.25):
            continue
        dy = rng.integers(-max_jitter, max_jitter + 1)
        dx = rng.integers(-max_jitter, max_jitter + 1)
        ny, nx = int(np.clip(y + dy, 0, h - 1)), int(np.clip(x + dx, 0, w - 1))
        # Blend neighbor pixel into this edge pixel slightly
        alpha = rng.uniform(0.1, 0.25) * scale
        arr[y, x, :3] = (
            arr[y, x, :3] * (1 - alpha) + arr[ny, nx, :3] * alpha
        ).astype(np.int32)

    return arr


def _add_imperfections(arr: np.ndarray, scale: float) -> np.ndarray:
    """
    Drop occasional pixels (missing), add stray pixels, and wobble
    straight-line segments to mimic hand-placed pixel art.
    """
    h, w = arr.shape[:2]
    rng = np.random.default_rng()
    total_pixels = h * w

    # Missing pixels (transparent/background bleed)
    n_missing = int(total_pixels * scale * 0.003)
    for _ in range(n_missing):
        y = rng.integers(1, h - 1)
        x = rng.integers(1, w - 1)
        # Replace with average of surrounding pixels (simulates missed pixel)
        neighbors = arr[y - 1:y + 2, x - 1:x + 2]
        arr[y, x] = neighbors.mean(axis=(0, 1)).astype(np.int32)

    # Stray extra pixels on edges
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.uint8)
    edges = cv2.Canny(luma, 40, 120)
    edge_ys, edge_xs = np.where(edges > 0)

    n_stray = int(len(edge_ys) * scale * 0.04)
    indices = rng.choice(len(edge_ys), size=min(n_stray, len(edge_ys)), replace=False)
    for i in indices:
        ey, ex = int(edge_ys[i]), int(edge_xs[i])
        # Paint one adjacent pixel with the edge color
        dy = rng.integers(-1, 2)
        dx = rng.integers(-1, 2)
        ny, nx = int(np.clip(ey + dy, 0, h - 1)), int(np.clip(ex + dx, 0, w - 1))
        blend = rng.uniform(0.3, 0.7)
        arr[ny, nx, :3] = (
            arr[ny, nx, :3] * (1 - blend) + arr[ey, ex, :3] * blend
        ).astype(np.int32)

    return arr


# ---------------------------------------------------------------------------
# Step 4 – Color & shading humanization
# ---------------------------------------------------------------------------

def _humanize_colors(arr: np.ndarray, scale: float) -> np.ndarray:
    """
    Add tiny per-pixel color temperature and brightness noise.
    Break uniform gradients with subtle variations.
    """
    h, w = arr.shape[:2]
    rng = np.random.default_rng()

    # Per-pixel brightness noise
    noise_mag = int(scale * 8)
    if noise_mag > 0:
        noise = rng.integers(-noise_mag, noise_mag + 1, size=(h, w, 3), dtype=np.int32)
        arr[:, :, :3] += noise

    # Color temperature drift (warm/cool micro-shift per region)
    region_size = max(4, int(16 / scale))
    for ry in range(0, h, region_size):
        for rx in range(0, w, region_size):
            # Random warm (+R -B) or cool (-R +B) per block
            if rng.random() < 0.5:
                temp_shift = int(rng.uniform(0, scale * 4))
                arr[ry:ry + region_size, rx:rx + region_size, 0] += temp_shift   # R
                arr[ry:ry + region_size, rx:rx + region_size, 2] -= temp_shift   # B
            else:
                temp_shift = int(rng.uniform(0, scale * 3))
                arr[ry:ry + region_size, rx:rx + region_size, 0] -= temp_shift
                arr[ry:ry + region_size, rx:rx + region_size, 2] += temp_shift

    # Detect uniform-color bands and introduce subtle banding variation
    arr = _break_uniform_bands(arr, scale, rng)

    return arr


def _break_uniform_bands(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Find horizontally uniform rows and introduce hand-style color variation."""
    h, w = arr.shape[:2]
    row_variance = np.var(arr[:, :, :3], axis=(1, 2))
    flat_rows = np.where(row_variance < 5)[0]

    for row in flat_rows:
        # Add slight gradient-breaking noise
        noise = rng.integers(-int(scale * 5), int(scale * 5) + 1, size=(w, 3), dtype=np.int32)
        arr[int(row), :, :3] += noise

    return arr


# ---------------------------------------------------------------------------
# Step 5 – Texture & wear simulation
# ---------------------------------------------------------------------------

def _add_texture(arr: np.ndarray, scale: float) -> np.ndarray:
    """
    Add very light controlled noise that looks like hand-drawn pixels.
    Simulate natural wear on armor, cloth, weapons.
    """
    h, w = arr.shape[:2]
    rng = np.random.default_rng()

    # Sparse high-frequency noise (mimics tablet/stylus pressure variation)
    density = scale * 0.06
    mask = rng.random(size=(h, w)) < density
    noise = rng.integers(-int(scale * 6), int(scale * 6) + 1, size=(h, w, 3), dtype=np.int32)
    arr[:, :, :3] += noise * mask[:, :, np.newaxis]

    # Detect likely "armor/metal" regions (high saturation, mid-value) and add wear
    r = arr[:, :, 0].astype(float)
    g = arr[:, :, 1].astype(float)
    b = arr[:, :, 2].astype(float)
    cmax = np.maximum(r, np.maximum(g, b))
    cmin = np.minimum(r, np.minimum(g, b))
    saturation = np.where(cmax > 0, (cmax - cmin) / cmax, 0)
    value = cmax / 255.0
    metal_mask = (saturation < 0.35) & (value > 0.2) & (value < 0.85)

    wear_noise = rng.integers(-int(scale * 4), int(scale * 4) + 1, size=(h, w, 3), dtype=np.int32)
    arr[:, :, :3] += wear_noise * metal_mask[:, :, np.newaxis]

    return arr


# ---------------------------------------------------------------------------
# Step 6 – Hand dithering
# ---------------------------------------------------------------------------

BAYER_4x4 = np.array([
    [ 0, 8, 2, 10],
    [12, 4, 14,  6],
    [ 3, 11, 1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def _hand_dither(arr: np.ndarray, scale: float) -> np.ndarray:
    """
    Apply a humanized ordered dither — Bayer matrix with slight randomization
    to mimic the non-mechanical imprecision of hand-dithered pixel art.
    """
    h, w = arr.shape[:2]
    rng = np.random.default_rng()

    dither_strength = scale * 0.5  # keep subtle

    # Build jittered Bayer tile
    bayer = BAYER_4x4.copy()
    jitter = rng.uniform(-0.04, 0.04, size=bayer.shape).astype(np.float32)
    bayer = np.clip(bayer + jitter, 0.0, 1.0)

    # Tile across image
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]

    # Apply dither as subtle per-pixel offset
    dither_map = ((bayer_tiled - 0.5) * dither_strength * 12).astype(np.int32)
    arr[:, :, 0] += dither_map
    arr[:, :, 1] += dither_map
    arr[:, :, 2] += dither_map

    return arr


# ---------------------------------------------------------------------------
# Step 7 – Multi-encode cycles
# ---------------------------------------------------------------------------

def _multi_encode(img: Image.Image) -> Image.Image:
    """
    Simulate multiple save/re-encode cycles with slightly different compression
    to further obscure AI generation signatures in the file structure.
    """
    buf = io.BytesIO()
    # First pass — lossless
    img.save(buf, format="PNG", compress_level=9)
    buf.seek(0)
    img = Image.open(buf).copy()

    # Second pass — different compression
    buf2 = io.BytesIO()
    img.save(buf2, format="PNG", compress_level=3)
    buf2.seek(0)
    img = Image.open(buf2).copy()

    return img
