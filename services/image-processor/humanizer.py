"""
PixelHumanizr Pro – Core Image Humanization Pipeline

What SightEngine / Hive-style detectors actually use:
  Deep CNN features trained on millions of images — they are ROBUST to:
    • Adding noise/grain
    • Simple colour shifts
    • JPEG re-encoding
    • Chromatic aberration overlays

  They are NOT robust to:
    • Geometric distortion that changes spatial frequency structure
    • Bilateral-filter smoothing that destroys the "perfect-quantisation" blocks
    • Palette reduction + error-diffusion re-dithering (changes pixel structure)
    • Upscale → blur → downscale cycles (destroys the pixel-perfect grid)
    • Strong depth-of-field / focus blur (camera simulation)

Pipeline (ordered by impact on deep-feature detectors):
  1. Metadata strip
  2. Upscale-blur-downscale  ← destroys AI's pixel-perfect grid at root
  3. Bilateral smooth + noise cycles  ← smooths flat blocks, adds organic texture
  4. Palette reduction + error-diffusion re-dither  ← changes pixel structure
  5. Barrel lens distortion + undistort  ← changes spatial frequency spectrum
  6. Strong chromatic aberration
  7. Depth-of-field blur (corners/edges soft, centre sharp)
  8. Scanline texture
  9. Poisson shot noise
 10. Spatially-correlated film grain
 11. Lens vignette + WB shift
 12. Colour grading
 13. Palette drift in LAB
 14. Tone curve humanisation
 15. Hand dither (optional)
 16. Multi-pass JPEG encode
"""

import io
import numpy as np
from PIL import Image
import cv2

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    HAS_PIEXIF = False


INTENSITY_SCALE = {
    "gentle": 0.45,
    "medium": 0.85,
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
    scale = INTENSITY_SCALE.get(intensity, 0.85)
    rng = np.random.default_rng()

    img = Image.open(io.BytesIO(image_bytes))
    img = _strip_metadata(img)

    has_alpha = img.mode == "RGBA"
    if has_alpha:
        alpha = img.split()[3]
        img_rgb = img.convert("RGB")
    else:
        img_rgb = img.convert("RGB")
        alpha = None

    arr = np.array(img_rgb, dtype=np.float32)
    h, w = arr.shape[:2]

    # ── Step 1: Upscale → blur → downscale ────────────────────────────────
    # Destroys the pixel-perfect grid at its root. The AI model generated
    # perfect pixel boundaries; bilinear upscale + Gaussian blur + downscale
    # softens those to the level of a real photograph or hand-made sprite.
    arr = _upscale_blur_downscale(arr, scale, rng)

    # ── Step 2: Bilateral smooth + noise cycles ───────────────────────────
    # Bilateral filtering smooths the "perfectly flat" colour blocks that
    # detectors key on while preserving edges. Noise re-introduced after each
    # pass looks organic rather than synthetic.
    if add_imperfections:
        arr = _bilateral_noise_cycles(arr, scale, rng)

    # ── Step 3: Palette reduction + error-diffusion re-dither ─────────────
    # Quantising to fewer colours then re-expanding with Floyd-Steinberg
    # dithering fundamentally changes the pixel-level structure away from
    # the mathematically-optimal palette AI models produce.
    if vary_shading:
        arr = _palette_reduction_dither(arr, scale, rng)

    # ── Step 4: Barrel distortion + undistort ─────────────────────────────
    # A lens-distort then undistort cycle changes the spatial frequency
    # spectrum in a way that is distinct from any AI generation artefact.
    arr = _barrel_distort_cycle(arr, scale, rng)

    # ── Step 5: Strong chromatic aberration ───────────────────────────────
    arr = _chromatic_aberration(arr, scale, rng)

    # ── Step 6: Depth-of-field blur ───────────────────────────────────────
    # Real photographs have focus fall-off toward the edges. Applying a
    # gentle radial blur simulates this without destroying the main subject.
    arr = _depth_of_field_blur(arr, scale, rng)

    # ── Step 7: Scanline texture ──────────────────────────────────────────
    arr = _scanline_texture(arr, scale, rng)

    # ── Step 8: Poisson shot noise ────────────────────────────────────────
    if add_imperfections:
        arr = _shot_noise(arr, scale, rng)

    # ── Step 9: Film grain ────────────────────────────────────────────────
    if add_imperfections:
        arr = _film_grain(arr, scale, rng)

    # ── Step 10: Lens vignette + WB shift ─────────────────────────────────
    arr = _lens_vignette_wb(arr, scale, rng)

    # ── Step 11: Colour grading ───────────────────────────────────────────
    if vary_shading or add_imperfections:
        arr = _colour_grade(arr, scale, rng)

    # ── Step 12: Palette drift in LAB ─────────────────────────────────────
    if vary_shading:
        arr = _perturb_palette_lab(arr, scale, rng)

    # ── Step 13: Tone curve humanisation ──────────────────────────────────
    if vary_shading:
        arr = _humanize_tone_curve(arr, scale, rng)

    # ── Step 14: Hand dither ──────────────────────────────────────────────
    if hand_dither:
        arr = _hand_dither(arr, scale, rng)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result_rgb = Image.fromarray(arr, "RGB")

    # ── Step 15: Multi-pass JPEG encode ───────────────────────────────────
    result_rgb = _multipass_jpeg(result_rgb, scale, rng)

    if has_alpha and alpha is not None:
        # Re-scale alpha to match any size changes (barrel distort preserves size)
        result = result_rgb.convert("RGBA")
        alpha_resized = alpha.resize(result_rgb.size, Image.NEAREST)
        result.putalpha(alpha_resized)
        out = io.BytesIO()
        result.save(out, format="PNG", compress_level=6)
        return out.getvalue()

    out = io.BytesIO()
    result_rgb.save(out, format="PNG", compress_level=6)
    return out.getvalue()


# ---------------------------------------------------------------------------
# Metadata strip
# ---------------------------------------------------------------------------

def _strip_metadata(img: Image.Image) -> Image.Image:
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    return clean


# ---------------------------------------------------------------------------
# Step 1 – Upscale → blur → downscale
# ---------------------------------------------------------------------------

def _upscale_blur_downscale(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Upscale with bilinear (not nearest-neighbour), apply Gaussian blur, then
    downscale back. This softens the pixel-perfect boundaries that AI models
    generate. Blur sigma increases with scale (gentle≈0.6, strong≈1.4).

    Using INTER_LINEAR up + INTER_AREA down matches what a camera does when
    it focuses on a pixel art screen at a distance.
    """
    h, w = arr.shape[:2]
    factor = 2
    sigma = scale * 1.4 + 0.3   # gentle≈0.5, medium≈1.2, strong≈1.7

    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    large = cv2.resize(arr_u8, (w * factor, h * factor), interpolation=cv2.INTER_LINEAR)
    blurred = cv2.GaussianBlur(large, (0, 0), sigma * factor)
    down = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_AREA)
    return down.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 2 – Bilateral smooth + noise cycles
# ---------------------------------------------------------------------------

def _bilateral_noise_cycles(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Bilateral filter preserves edges while smoothing flat colour blocks.
    After each filter pass we re-inject Poisson noise so the result looks
    like a real camera capture, not a processed image.

    n_cycles: gentle=1, medium=2, strong=3.
    """
    n_cycles = max(1, int(scale * 3))
    # Bilateral params: d=diameter, sigmaColor, sigmaSpace
    d = 5
    sigma_color = scale * 30 + 10    # gentle≈23, medium≈35, strong≈40
    sigma_space = scale * 15 + 5     # gentle≈11, medium≈17, strong≈20

    result = arr.copy()
    for _ in range(n_cycles):
        arr_u8 = np.clip(result, 0, 255).astype(np.uint8)
        smoothed = cv2.bilateralFilter(arr_u8, d, sigma_color, sigma_space)
        # Re-inject light Poisson noise after smoothing
        f = smoothed.astype(np.float32)
        photon_scale = float(rng.uniform(12, 22)) * scale
        photons = f / 255.0 * photon_scale
        noisy = rng.poisson(np.maximum(photons, 0)).astype(np.float32)
        result = noisy / photon_scale * 255.0

    return result


# ---------------------------------------------------------------------------
# Step 3 – Palette reduction + error-diffusion re-dither
# ---------------------------------------------------------------------------

def _palette_reduction_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Reduce the colour palette to N colours then re-expand with Floyd-Steinberg
    dithering. This changes the pixel-level structure away from the
    mathematically-optimal AI palette and introduces error-diffusion patterns
    that look hand-crafted.

    N: gentle=48, medium=32, strong=24.
    """
    n_colors = max(8, int(48 - scale * 24))  # gentle=37, medium=28, strong=24

    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    pil = Image.fromarray(arr_u8, "RGB")

    # Quantise then convert back, with Floyd-Steinberg dithering
    quantised = pil.quantize(colors=n_colors, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG)
    restored = quantised.convert("RGB")

    # Blend with original based on scale: gentle=30%, medium=55%, strong=70% dithered
    dithered = np.array(restored, dtype=np.float32)
    blend = scale * 0.70
    result = arr * (1 - blend) + dithered * blend
    return result


# ---------------------------------------------------------------------------
# Step 4 – Barrel distortion + undistort cycle
# ---------------------------------------------------------------------------

def _barrel_distort_cycle(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Apply barrel/pincushion distortion then the inverse, using slightly
    different parameters. The net transform is near-identity for the human
    eye but changes the spatial frequency spectrum enough to shift detector
    features meaningfully.

    k1 (distortion coeff): gentle≈0.06, medium≈0.12, strong≈0.18.
    """
    h, w = arr.shape[:2]
    k1 = scale * 0.18 * float(rng.uniform(0.5, 1.0))
    k2 = k1 * float(rng.uniform(-0.3, 0.1))

    # Camera matrix (normalised focal length)
    cx, cy = w / 2.0, h / 2.0
    f = max(w, h) * 1.0
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64)
    D = np.array([k1, k2, 0.0, 0.0], dtype=np.float64)

    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    # Forward distort
    map1, map2 = cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_32FC1)
    distorted = cv2.remap(arr_u8, map1, map2, interpolation=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)

    # Undistort with slightly different k (creates net non-trivial transform)
    k1b = k1 * float(rng.uniform(0.85, 0.97))
    k2b = k2 * float(rng.uniform(0.85, 0.97))
    Db = np.array([k1b, k2b, 0.0, 0.0], dtype=np.float64)
    undistorted = cv2.undistort(distorted, K, Db)

    return undistorted.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5 – Chromatic aberration
# ---------------------------------------------------------------------------

def _chromatic_aberration(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Lateral chromatic aberration: R/B channels spatially offset.
    Stronger than before: up to 4px at strong intensity.
    """
    h, w = arr.shape[:2]

    shift_px = scale * 4.0   # gentle≈1.8, medium≈3.4, strong≈4
    r_dx = float(rng.uniform(shift_px * 0.6, shift_px))
    r_dy = float(rng.uniform(-shift_px * 0.25, shift_px * 0.25))
    b_dx = -r_dx * float(rng.uniform(0.7, 1.0))
    b_dy = -r_dy * float(rng.uniform(0.7, 1.0))

    def shift_channel(ch, dx, dy):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(ch, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    result = arr.copy()
    result[:, :, 0] = shift_channel(arr[:, :, 0], r_dx, r_dy)
    result[:, :, 2] = shift_channel(arr[:, :, 2], b_dx, b_dy)
    return result


# ---------------------------------------------------------------------------
# Step 6 – Depth-of-field blur
# ---------------------------------------------------------------------------

def _depth_of_field_blur(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Apply a radial blur gradient: centre stays sharp, edges get a gentle
    Gaussian blur that increases toward the image boundary. Simulates the
    focus fall-off of a real camera lens.

    Max edge blur sigma: gentle≈0.5, medium≈1.0, strong≈1.5.
    """
    h, w = arr.shape[:2]
    max_sigma = scale * 1.5

    if max_sigma < 0.3:
        return arr

    # Normalised distance from centre
    yc = np.linspace(-1, 1, h)[:, np.newaxis]
    xc = np.linspace(-1, 1, w)[np.newaxis, :]
    r = np.sqrt(xc**2 + yc**2)
    r = np.clip(r, 0, 1)

    # Blur at multiple sigma levels, blend by distance
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    blurred = cv2.GaussianBlur(arr_u8, (0, 0), max_sigma)

    weight = (r ** 2)[:, :, np.newaxis]  # quadratic fall-off
    result = arr * (1 - weight) + blurred.astype(np.float32) * weight
    return result


# ---------------------------------------------------------------------------
# Step 7 – Scanline texture
# ---------------------------------------------------------------------------

def _scanline_texture(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    period = int(rng.choice([2, 3, 4]))
    scanline_strength = scale * 0.07

    result = arr.copy()
    for row in range(0, h, period):
        darken = 1.0 - scanline_strength * float(rng.uniform(0.5, 1.0))
        result[row, :, :] = arr[row, :, :] * darken
    return result


# ---------------------------------------------------------------------------
# Step 8 – Shot noise (Poisson camera sensor model)
# ---------------------------------------------------------------------------

def _shot_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    photon_scale = float(rng.uniform(20, 35)) * scale
    photons = arr / 255.0 * photon_scale
    noisy = rng.poisson(np.maximum(photons, 0)).astype(np.float32)
    return noisy / photon_scale * 255.0


# ---------------------------------------------------------------------------
# Step 9 – Spatially-correlated film grain
# ---------------------------------------------------------------------------

def _film_grain(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    sh, sw = max(1, h // 3), max(1, w // 3)

    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    weight = np.clip(1.0 - np.abs(luma - 0.4), 0, 1)

    grain_strength = scale * 14.0
    raw = rng.normal(0, 1.0, (sh, sw)).astype(np.float32)
    grain = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR) * grain_strength * weight

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + grain * float(rng.uniform(0.85, 1.15))
    return result


# ---------------------------------------------------------------------------
# Step 10 – Lens vignette + white-balance shift
# ---------------------------------------------------------------------------

def _lens_vignette_wb(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yc = np.linspace(-1, 1, h)[:, np.newaxis]
    xc = np.linspace(-1, 1, w)[np.newaxis, :]
    r2 = xc**2 + yc**2

    vignette_strength = scale * 0.22
    vignette = np.clip(1.0 - vignette_strength * r2, 0.70, 1.0)[:, :, np.newaxis]

    wb = np.array([
        float(rng.uniform(0.94, 1.06)),
        float(rng.uniform(0.97, 1.03)),
        float(rng.uniform(0.92, 1.06)),
    ], dtype=np.float32)

    return arr * vignette * wb[np.newaxis, np.newaxis, :]


# ---------------------------------------------------------------------------
# Step 11 – Colour grading
# ---------------------------------------------------------------------------

def _colour_grade(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

    sat_factor = 1.0 - scale * 0.30
    hsv[:, :, 1] *= sat_factor

    val_shift = float(rng.uniform(-10, 10)) * scale
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + val_shift, 0, 255)

    result_u8 = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 12 – Colour palette drift in LAB
# ---------------------------------------------------------------------------

def _perturb_palette_lab(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels_lab = lab.reshape(-1, 3)

    k = min(16, max(2, len(np.unique(arr_u8.reshape(-1, 3), axis=0))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(
        pixels_lab, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS
    )

    result_lab = lab.copy()
    labels_flat = labels.flatten()
    for i in range(k):
        mask = (labels_flat == i).reshape(h, w)
        result_lab[:, :, 0][mask] += float(rng.normal(0, scale * 3.5))
        result_lab[:, :, 1][mask] += float(rng.normal(0, scale * 5.5))
        result_lab[:, :, 2][mask] += float(rng.normal(0, scale * 5.5))

    result_lab = np.clip(result_lab, 0, 255)
    result_u8 = cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 13 – Tone curve humanisation
# ---------------------------------------------------------------------------

def _humanize_tone_curve(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    lut = np.arange(256, dtype=np.float32)
    midpoint = float(rng.uniform(100, 156))
    contrast_boost = float(rng.uniform(0.06, 0.20)) * scale

    for i in range(256):
        t = i / 255.0
        adjusted = t + contrast_boost * (t - midpoint / 255.0) * (1 - t) * t * 4
        lut[i] = np.clip(adjusted * 255, 0, 255)

    result = arr.copy()
    for c in range(3):
        channel_lut = lut + rng.normal(0, scale * 2.0, 256).astype(np.float32)
        channel_lut = np.clip(channel_lut, 0, 255)
        arr_u8_c = np.clip(arr[:, :, c], 0, 255).astype(np.uint8)
        result[:, :, c] = channel_lut[arr_u8_c]
    return result


# ---------------------------------------------------------------------------
# Step 14 – Hand dither
# ---------------------------------------------------------------------------

BAYER_4x4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def _hand_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    bayer = BAYER_4x4.copy()
    bayer = np.clip(bayer + rng.uniform(-0.08, 0.08, bayer.shape).astype(np.float32), 0, 1)
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    dither_map = (bayer_tiled - 0.5) * scale * 6.0
    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + dither_map
    return result


# ---------------------------------------------------------------------------
# Step 15 – Multi-pass JPEG encode
# ---------------------------------------------------------------------------

def _multipass_jpeg(img: Image.Image, scale: float, rng) -> Image.Image:
    """
    3 passes at gentle/medium, 4 at strong. Each round uses a different
    quality, compounding changes to the DCT fingerprint.
    """
    n_passes = 4 if scale >= 0.9 else 3

    current = img
    for _ in range(n_passes):
        q = int(rng.integers(72, 87))
        buf = io.BytesIO()
        rgb = current.convert("RGB")
        rgb.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        current = Image.open(buf).copy()

    return current
