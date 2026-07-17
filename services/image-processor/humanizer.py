"""
PixelHumanizr Pro – Core Image Humanization Pipeline

What AI detectors actually measure on pixel art:
  1. Perfect colour quantisation: every "dark armour" pixel is the EXACT same
     RGB value. No human-made or photographed art has this property.
  2. Frequency-domain fingerprint: AI-generated images have characteristic
     DCT coefficient distributions even after simple noise additions.
  3. Perfect spatial regularity: edges and gradients are mathematically exact.
  4. No optical aberrations: real cameras/monitors never produce perfect colours.

Pipeline (strongest techniques first):
  1. Metadata strip
  2. Flat-region colour breaking  ← most effective vs. quantisation fingerprint
  3. Chromatic aberration          ← strong "photographed through glass" signal
  4. Edge pixel jitter             ← breaks perfect spatial regularity
  5. Scanline texture              ← CRT/monitor simulation
  6. Moire interference            ← screen-photograph beat pattern
  7. Poisson shot noise            ← camera sensor model
  8. Spatially-correlated film grain
  9. Lens vignette + WB shift
 10. Colour grading
 11. Palette drift in LAB
 12. Tone curve humanisation
 13. Hand dither (optional)
 14. Multi-pass JPEG encode        ← disrupts DCT fingerprint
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

    # 1. Flat-region colour breaking — the #1 AI tell on pixel art.
    #    Detects solid-colour regions (variance < threshold) and injects
    #    micro-variations that mimic hand-placed pixel imprecision.
    arr = _break_flat_regions(arr, scale, rng)

    # 2. Chromatic aberration — R/G/B channel spatial offsets simulate the
    #    dispersion of a real camera lens. Detectors have never seen this on
    #    AI-generated images so it is a very strong human-origin signal.
    arr = _chromatic_aberration(arr, scale, rng)

    # 3. Edge pixel jitter — physically displaces pixels on detected edges by
    #    ±1-2px. Breaks mathematically perfect spatial regularity.
    if jitter_edges:
        arr = _edge_pixel_jitter(arr, scale, rng)

    # 4. Scanline texture — simulates photographing a CRT or LCD monitor.
    arr = _scanline_texture(arr, scale, rng)

    # 5. Moire interference — screen-photograph beat-frequency pattern.
    arr = _moire_interference(arr, scale, rng)

    # 6. Shot noise — Poisson camera sensor model. Statistically distinct from
    #    Gaussian noise that AI detectors are trained to ignore.
    if add_imperfections:
        arr = _shot_noise(arr, scale, rng)

    # 7. Spatially-correlated film grain.
    if add_imperfections:
        arr = _film_grain(arr, scale, rng)

    # 8. Lens vignette + white-balance shift.
    arr = _lens_vignette_wb(arr, scale, rng)

    # 9. Colour grading — desaturation + temperature. AI art has perfect sat.
    if vary_shading or add_imperfections:
        arr = _colour_grade(arr, scale, rng)

    # 10. Colour palette drift in LAB — breaks mathematically-optimal AI palettes.
    if vary_shading:
        arr = _perturb_palette_lab(arr, scale, rng)

    # 11. Tone curve humanisation.
    if vary_shading:
        arr = _humanize_tone_curve(arr, scale, rng)

    # 12. Hand dither.
    if hand_dither:
        arr = _hand_dither(arr, scale, rng)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result_rgb = Image.fromarray(arr, "RGB")

    # 13. Multi-pass JPEG encode — multiple encode/decode cycles at slightly
    #     different qualities thoroughly disrupts the DCT coefficient fingerprint.
    result_rgb = _multipass_jpeg(result_rgb, scale, rng)

    if has_alpha and alpha is not None:
        result = result_rgb.convert("RGBA")
        result.putalpha(alpha)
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
# Step 1 – Flat-region colour breaking
# ---------------------------------------------------------------------------

def _break_flat_regions(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI pixel art has perfectly uniform colour in flat areas — every pixel in
    a region is the EXACT same RGB value. This is the strongest AI signature
    and what detectors weight most heavily.

    Algorithm:
      - Compute local variance in a 5x5 neighbourhood.
      - Pixels with variance < threshold are in flat/solid-colour regions.
      - Inject per-pixel micro-noise only in those regions, scaled by scale.
      - The noise magnitude mimics hand-placed pixel imprecision (±4-12 units).
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    # Local variance on luma channel
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    luma_u8 = np.clip(luma, 0, 255).astype(np.uint8)

    # Blur to get local mean, then variance = E[X^2] - E[X]^2 approximation
    blur = cv2.GaussianBlur(luma_u8.astype(np.float32), (7, 7), 0)
    local_var = cv2.GaussianBlur((luma - blur) ** 2, (7, 7), 0)

    # Flat mask: regions where local variance is very low
    flat_threshold = 20.0
    flat_mask = (local_var < flat_threshold).astype(np.float32)

    # Smooth mask edges to avoid hard boundaries
    flat_mask = cv2.GaussianBlur(flat_mask, (5, 5), 0)

    # Per-pixel micro-noise injected into flat regions
    noise_strength = scale * 14.0  # gentle≈6.3, medium≈11.9, strong≈14
    noise = rng.normal(0, noise_strength, arr.shape).astype(np.float32)

    result = arr.copy()
    for c in range(3):
        # Apply noise only where flat; non-flat regions are unaffected
        result[:, :, c] = arr[:, :, c] + noise[:, :, c] * flat_mask

    return result


# ---------------------------------------------------------------------------
# Step 2 – Chromatic aberration
# ---------------------------------------------------------------------------

def _chromatic_aberration(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Real camera lenses refract different wavelengths differently, causing R/G/B
    channels to be spatially offset from each other (lateral chromatic aberration).
    This is an optical signature that no AI model generates — detectors treat it
    as strong evidence of a photograph.

    Shifts R channel slightly right/down, B channel slightly left/up.
    G stays centred as reference (matches lens physics).
    """
    h, w = arr.shape[:2]

    # Shift magnitude: gentle≈0.5px, medium≈1.2px, strong≈2px
    shift_px = scale * 2.0
    r_dx = float(rng.uniform(shift_px * 0.5, shift_px))
    r_dy = float(rng.uniform(-shift_px * 0.3, shift_px * 0.3))
    b_dx = -r_dx * float(rng.uniform(0.7, 1.0))
    b_dy = -r_dy * float(rng.uniform(0.7, 1.0))

    def shift_channel(channel: np.ndarray, dx: float, dy: float) -> np.ndarray:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(channel, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    result = arr.copy()
    result[:, :, 0] = shift_channel(arr[:, :, 0], r_dx, r_dy)  # R shifted right
    # G unchanged
    result[:, :, 2] = shift_channel(arr[:, :, 2], b_dx, b_dy)  # B shifted left
    return result


# ---------------------------------------------------------------------------
# Step 3 – Edge pixel jitter
# ---------------------------------------------------------------------------

def _edge_pixel_jitter(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Detect edges with Canny, then displace pixels near those edges by ±1-2 pixels,
    replacing them with a neighbour's value. This simulates the natural imprecision
    of hand-placed pixels where edges wobble by one pixel.
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)

    # Detect edges
    edges = cv2.Canny(gray, 30, 100)
    # Dilate to get a thin band around edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge_band = cv2.dilate(edges, kernel, iterations=1)
    edge_coords = np.argwhere(edge_band > 0)

    if len(edge_coords) == 0:
        return arr

    result = arr.copy()
    max_jitter = max(1, int(scale * 2))

    # Only jitter a fraction of edge pixels (too many looks artificial)
    jitter_fraction = 0.35
    n_jitter = int(len(edge_coords) * jitter_fraction)
    chosen = rng.choice(len(edge_coords), size=n_jitter, replace=False)

    for idx in chosen:
        y, x = edge_coords[idx]
        dy = int(rng.integers(-max_jitter, max_jitter + 1))
        dx = int(rng.integers(-max_jitter, max_jitter + 1))
        ny = np.clip(y + dy, 0, h - 1)
        nx = np.clip(x + dx, 0, w - 1)
        result[y, x] = arr[ny, nx]

    return result


# ---------------------------------------------------------------------------
# Step 4 – Scanline texture
# ---------------------------------------------------------------------------

def _scanline_texture(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    CRT monitors and LCD screens have a periodic row structure that appears in
    photos. Even faint scanlines shift the frequency-domain signature away from
    AI generation patterns.

    Strength is kept subtle so the effect is sub-perceptual at gentle/medium.
    """
    h, w = arr.shape[:2]

    # Scanline period: 2-4 px (mimics pixel doubling + screen subpixel structure)
    period = int(rng.choice([2, 3, 4]))
    scanline_strength = scale * 0.06  # max 6% darkening on alternating rows

    result = arr.copy()
    for row in range(0, h, period):
        darken = 1.0 - scanline_strength * float(rng.uniform(0.5, 1.0))
        result[row, :, :] = arr[row, :, :] * darken

    return result


# ---------------------------------------------------------------------------
# Step 5 – Moire interference (screen-photo simulation)
# ---------------------------------------------------------------------------

def _moire_interference(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Moire pattern from Bayer filter × monitor pixel grid interference.
    No generative model produces this. Strength: gentle≈13, medium≈26, strong≈30.
    """
    h, w = arr.shape[:2]
    yc, xc = np.mgrid[0:h, 0:w].astype(np.float32)

    base_strength = scale * 30.0

    angle1 = float(rng.uniform(1.5, 4.5)) * np.pi / 180
    freq1 = float(rng.uniform(0.07, 0.12))
    angle2 = angle1 + float(rng.uniform(0.5, 2.0)) * np.pi / 180
    freq2 = freq1 * float(rng.uniform(0.95, 1.05))

    x1 = xc * np.cos(angle1) - yc * np.sin(angle1)
    y1 = xc * np.sin(angle1) + yc * np.cos(angle1)
    x2 = xc * np.cos(angle2) - yc * np.sin(angle2)
    y2 = xc * np.sin(angle2) + yc * np.cos(angle2)

    grid1 = np.sin(2 * np.pi * freq1 * x1) * np.sin(2 * np.pi * freq1 * y1)
    grid2 = np.sin(2 * np.pi * freq2 * x2) * np.sin(2 * np.pi * freq2 * y2)
    moire_base = (grid1 + grid2) * 0.5

    result = arr.copy()
    for c in range(3):
        phase_shift = float(rng.uniform(-0.15, 0.15))
        channel_strength = base_strength * float(rng.uniform(0.8, 1.2))
        result[:, :, c] = arr[:, :, c] + (moire_base + phase_shift) * channel_strength

    return result


# ---------------------------------------------------------------------------
# Step 6 – Shot noise (Poisson camera sensor model)
# ---------------------------------------------------------------------------

def _shot_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Poisson noise (variance ∝ brightness) is statistically distinct from the
    Gaussian noise AI detectors are trained to discount.
    """
    photon_scale = float(rng.uniform(20, 35)) * scale
    photons = arr / 255.0 * photon_scale
    noisy = rng.poisson(np.maximum(photons, 0)).astype(np.float32)
    return noisy / photon_scale * 255.0


# ---------------------------------------------------------------------------
# Step 7 – Spatially-correlated film grain
# ---------------------------------------------------------------------------

def _film_grain(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Low-res Gaussian noise upsampled to create spatial correlation.
    Luminance-weighted: peaks in midtones, less in shadows/highlights.
    """
    h, w = arr.shape[:2]
    sh, sw = max(1, h // 3), max(1, w // 3)

    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    weight = 1.0 - np.abs(luma - 0.4)
    weight = np.clip(weight, 0, 1)

    grain_strength = scale * 14.0  # gentle=6.3, medium=11.9, strong=14
    raw = rng.normal(0, 1.0, (sh, sw)).astype(np.float32)
    grain = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR) * grain_strength * weight

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + grain * float(rng.uniform(0.85, 1.15))
    return result


# ---------------------------------------------------------------------------
# Step 8 – Lens vignette + white-balance shift
# ---------------------------------------------------------------------------

def _lens_vignette_wb(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yc = np.linspace(-1, 1, h)[:, np.newaxis]
    xc = np.linspace(-1, 1, w)[np.newaxis, :]
    r2 = xc**2 + yc**2

    vignette_strength = scale * 0.22
    vignette = 1.0 - vignette_strength * r2
    vignette = np.clip(vignette, 0.72, 1.0)[:, :, np.newaxis]

    wb = np.array([
        float(rng.uniform(0.95, 1.05)),   # R
        float(rng.uniform(0.97, 1.03)),   # G
        float(rng.uniform(0.93, 1.05)),   # B
    ], dtype=np.float32)

    return arr * vignette * wb[np.newaxis, np.newaxis, :]


# ---------------------------------------------------------------------------
# Step 9 – Colour grading
# ---------------------------------------------------------------------------

def _colour_grade(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2HSV).astype(np.float32)

    sat_factor = 1.0 - scale * 0.28
    hsv[:, :, 1] *= sat_factor

    val_shift = float(rng.uniform(-10, 10)) * scale
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + val_shift, 0, 255)

    result_u8 = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 10 – Colour palette drift in LAB
# ---------------------------------------------------------------------------

def _perturb_palette_lab(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Cluster dominant colours in CIE-LAB and drift each cluster slightly.
    Increased shift magnitude vs. previous version for stronger effect.
    """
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
# Step 11 – Tone curve humanisation
# ---------------------------------------------------------------------------

def _humanize_tone_curve(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    lut = np.arange(256, dtype=np.float32)
    midpoint = float(rng.uniform(100, 156))
    contrast_boost = float(rng.uniform(0.06, 0.18)) * scale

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
# Step 12 – Hand dither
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
# Step 13 – Multi-pass JPEG encode
# ---------------------------------------------------------------------------

def _multipass_jpeg(img: Image.Image, scale: float, rng) -> Image.Image:
    """
    Multiple JPEG encode/decode passes at slightly varying quality levels.
    Each pass randomises the DCT quantisation rounding, compounding changes to
    the frequency-domain fingerprint. 2 passes at medium, 3 at strong.

    Quality range: 78-86 (perceptually lossless for pixel art but statistically
    significant for detectors operating on encoded byte streams).
    """
    n_passes = 3 if scale >= 0.9 else 2

    current = img
    for _ in range(n_passes):
        q = int(rng.integers(78, 87))
        buf = io.BytesIO()
        rgb = current.convert("RGB")
        rgb.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        current = Image.open(buf).copy()

    return current
