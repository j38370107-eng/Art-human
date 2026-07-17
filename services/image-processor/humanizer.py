"""
PixelHumanizr Pro – Core Image Humanization Pipeline  (v3 – Ultra)

Confirmed 39% baseline pipeline preserved and extended with:
  1. FFT frequency-domain pattern breaking (suppresses AI grid signatures)
  2. Multi-pass iterative processing (3-4 passes with different seeds)
  3. Stronger edge jitter with sinusoidal wobble (heavy mode)
  4. Combined multi-method dithering (strong mode)
  5. High-imperfection mode: missing/extra pixels, wear simulation
  6. Max-asymmetry mode: breaks symmetric repeating elements
  7. "Extreme" intensity level (scale=1.35)

New parameters:
  heavy_edge_jitter  – stronger jitter + sinusoidal wobble along edge contours
  strong_dither      – combines Bayer + error-diffusion + random dithering
  high_imperfection  – missing pixels, extra stray pixels, wear clusters
  max_asymmetry      – actively breaks left-right symmetry in flat regions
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
    "gentle":  0.45,
    "medium":  0.85,
    "strong":  1.0,
    "extreme": 1.35,
}


def humanize(
    image_bytes: bytes,
    intensity: str = "medium",
    jitter_edges: bool = True,
    add_imperfections: bool = True,
    vary_shading: bool = True,
    break_symmetry: bool = True,
    hand_dither: bool = True,
    heavy_edge_jitter: bool = False,
    strong_dither: bool = False,
    high_imperfection: bool = False,
    max_asymmetry: bool = False,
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

    # ── Multi-pass core loop ──────────────────────────────────────────────
    # Run the most impactful pixel-level operations multiple times with fresh
    # random seeds. Each pass uses the output of the previous as its input,
    # compounding the statistical deviation from AI patterns.
    n_passes = 4 if scale >= 1.2 else 3 if scale >= 0.9 else 2
    for pass_idx in range(n_passes):
        pass_rng = np.random.default_rng(seed=int(rng.integers(0, 2**31)))
        pass_scale = scale * (0.7 + 0.3 * (pass_idx / max(n_passes - 1, 1)))

        # Flat-region colour breaking (most impactful — run every pass)
        arr = _break_flat_regions(arr, pass_scale, pass_rng)

        # High-imperfection: missing/extra pixels, wear (every pass if enabled)
        if high_imperfection:
            arr = _high_imperfection_pass(arr, pass_scale, pass_rng)

        # Shot noise — different Poisson sample each pass
        if add_imperfections:
            arr = _shot_noise(arr, pass_scale * 0.6, pass_rng)

    # ── FFT frequency-domain pattern breaking ─────────────────────────────
    # Must run after multi-pass so it operates on already-perturbed data.
    arr = _fft_frequency_break(arr, scale, rng)

    # ── Chromatic aberration ──────────────────────────────────────────────
    arr = _chromatic_aberration(arr, scale, rng)

    # ── Edge jitter ───────────────────────────────────────────────────────
    if jitter_edges or heavy_edge_jitter:
        if heavy_edge_jitter:
            arr = _heavy_edge_jitter_wobble(arr, scale, rng)
        else:
            arr = _edge_pixel_jitter(arr, scale, rng)

    # ── Max asymmetry ─────────────────────────────────────────────────────
    if max_asymmetry or break_symmetry:
        arr = _break_symmetry(arr, scale, rng, aggressive=max_asymmetry)

    # ── Scanline texture ──────────────────────────────────────────────────
    arr = _scanline_texture(arr, scale, rng)

    # ── Moire interference ────────────────────────────────────────────────
    arr = _moire_interference(arr, scale, rng)

    # ── Film grain ────────────────────────────────────────────────────────
    if add_imperfections:
        arr = _film_grain(arr, scale, rng)

    # ── Lens vignette + WB shift ──────────────────────────────────────────
    arr = _lens_vignette_wb(arr, scale, rng)

    # ── Colour grading ────────────────────────────────────────────────────
    if vary_shading or add_imperfections:
        arr = _colour_grade(arr, scale, rng)

    # ── Palette drift in LAB ──────────────────────────────────────────────
    if vary_shading:
        arr = _perturb_palette_lab(arr, scale, rng)

    # ── Tone curve humanisation ───────────────────────────────────────────
    if vary_shading:
        arr = _humanize_tone_curve(arr, scale, rng)

    # ── Dithering ─────────────────────────────────────────────────────────
    if strong_dither:
        arr = _combined_dither(arr, scale, rng)
    elif hand_dither:
        arr = _hand_dither(arr, scale, rng)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result_rgb = Image.fromarray(arr, "RGB")

    # ── Multi-pass JPEG encode ────────────────────────────────────────────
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
# Flat-region colour breaking
# ---------------------------------------------------------------------------

def _break_flat_regions(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Injects per-pixel micro-noise only inside solid-colour (flat) regions."""
    h, w = arr.shape[:2]

    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    luma_f = luma.astype(np.float32)
    blur = cv2.GaussianBlur(luma_f, (7, 7), 0)
    local_var = cv2.GaussianBlur((luma_f - blur) ** 2, (7, 7), 0)

    flat_mask = (local_var < 20.0).astype(np.float32)
    flat_mask = cv2.GaussianBlur(flat_mask, (5, 5), 0)

    noise_strength = scale * 14.0
    noise = rng.normal(0, noise_strength, arr.shape).astype(np.float32)

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + noise[:, :, c] * flat_mask
    return result


# ---------------------------------------------------------------------------
# FFT frequency-domain pattern breaking  (NEW)
# ---------------------------------------------------------------------------

def _fft_frequency_break(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI pixel art has characteristic high-power mid-frequency peaks from its
    repeating grid, armour, and shading patterns. We FFT each channel, find
    the top-15% power bins in the mid-frequency annulus, and add phase noise
    to them. This scrambles the frequency fingerprint while leaving the
    overall image structure intact (phase noise affects texture, not edges).

    Phase noise strength: gentle≈0.18 rad, medium≈0.34 rad, extreme≈0.54 rad.
    """
    h, w = arr.shape[:2]
    phase_strength = scale * 0.4
    result = arr.copy()

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    min_r = min(h, w) * 0.05
    max_r = min(h, w) * 0.45
    mid_band = (r >= min_r) & (r <= max_r)

    for c in range(3):
        channel = arr[:, :, c].astype(np.float32)
        F = np.fft.fft2(channel)
        Fs = np.fft.fftshift(F)
        magnitude = np.abs(Fs)

        # Target top-15% power bins in mid-frequency band
        threshold = np.percentile(magnitude[mid_band], 85)
        target = mid_band & (magnitude > threshold)

        # Phase rotation
        phase_noise = rng.uniform(-phase_strength, phase_strength, Fs.shape)
        Fs[target] *= np.exp(1j * phase_noise[target])

        # Small amplitude suppression of the exact peaks
        amp_factor = 1.0 - rng.uniform(0, scale * 0.12, Fs.shape)
        Fs[target] *= amp_factor[target]

        result[:, :, c] = np.real(np.fft.ifft2(np.fft.ifftshift(Fs)))

    return result


# ---------------------------------------------------------------------------
# High-imperfection pass  (NEW)
# ---------------------------------------------------------------------------

def _high_imperfection_pass(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Three types of imperfection:
      1. Missing pixels — near edges, randomly replace with a neighbour
      2. Extra stray pixels — near edges, place a random nearby colour
      3. Wear clusters — small darkened/lightened patches on edges (rust, wear)
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 90)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    near_edge = cv2.dilate(edges, kernel, iterations=2)
    edge_coords = np.argwhere(near_edge > 0)

    if len(edge_coords) == 0:
        return arr

    result = arr.copy()

    # 1. Missing pixels — replace with background neighbour colour
    n_missing = int(len(edge_coords) * scale * 0.06)
    for idx in rng.choice(len(edge_coords), size=min(n_missing, len(edge_coords)), replace=False):
        y, x = edge_coords[idx]
        dy = int(rng.integers(-2, 3))
        dx = int(rng.integers(-2, 3))
        ny, nx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        result[y, x] = arr[ny, nx]

    # 2. Stray extra pixels — paint a random neighbour colour slightly off-edge
    n_extra = int(len(edge_coords) * scale * 0.03)
    for idx in rng.choice(len(edge_coords), size=min(n_extra, len(edge_coords)), replace=False):
        y, x = edge_coords[idx]
        src_y = np.clip(y + int(rng.integers(-3, 4)), 0, h - 1)
        src_x = np.clip(x + int(rng.integers(-3, 4)), 0, w - 1)
        colour = arr[src_y, src_x].copy()
        colour += rng.normal(0, scale * 8, 3).astype(np.float32)
        result[y, x] = colour

    # 3. Wear clusters — small 2-4px darkened patches on edges
    n_wear = max(1, int(scale * 8))
    for _ in range(n_wear):
        if len(edge_coords) == 0:
            break
        idx = int(rng.integers(0, len(edge_coords)))
        cy, cx = edge_coords[idx]
        r = int(rng.integers(1, 3))
        dark = float(rng.uniform(0.65, 0.88))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = np.clip(cy + dy, 0, h - 1), np.clip(cx + dx, 0, w - 1)
                if rng.random() < 0.6:
                    result[ny, nx] = arr[ny, nx] * dark

    return result


# ---------------------------------------------------------------------------
# Chromatic aberration
# ---------------------------------------------------------------------------

def _chromatic_aberration(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Lateral R/B channel offset, proportional to image width (max 0.4%)."""
    h, w = arr.shape[:2]
    shift_px = min(scale * 4.0, max(1.0, w * 0.004 * scale))
    r_dx = float(rng.uniform(shift_px * 0.6, shift_px))
    r_dy = float(rng.uniform(-shift_px * 0.25, shift_px * 0.25))
    b_dx = -r_dx * float(rng.uniform(0.7, 1.0))
    b_dy = -r_dy * float(rng.uniform(0.7, 1.0))

    def shift_ch(ch, dx, dy):
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        return cv2.warpAffine(ch, M, (w, h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)

    result = arr.copy()
    result[:, :, 0] = shift_ch(arr[:, :, 0], r_dx, r_dy)
    result[:, :, 2] = shift_ch(arr[:, :, 2], b_dx, b_dy)
    return result


# ---------------------------------------------------------------------------
# Edge pixel jitter (standard)
# ---------------------------------------------------------------------------

def _edge_pixel_jitter(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """35% of edge pixels displaced by ±1-2px."""
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 30, 100)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge_band = cv2.dilate(edges, kernel, iterations=1)
    edge_coords = np.argwhere(edge_band > 0)

    if len(edge_coords) == 0:
        return arr

    result = arr.copy()
    max_jitter = max(1, int(scale * 2))
    n_jitter = int(len(edge_coords) * 0.35)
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
# Heavy edge jitter with sinusoidal wobble  (NEW)
# ---------------------------------------------------------------------------

def _heavy_edge_jitter_wobble(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    More aggressive edge humanisation:
      • Displaces 55% of edge pixels by ±1-3px (vs 35% at ±2px for standard)
      • Traces detected contours and applies a sinusoidal wobble along each path,
        offsetting pixels perpendicular to the contour direction. This mimics the
        natural wobble of hand-drawn outlines far better than random displacement.
      • Adds variable pixel hardness: some edge pixels partially blend with
        their displaced neighbour (sub-pixel softness).
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 20, 80)

    result = arr.copy()

    # ── Random displacement pass (heavier than standard) ──
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge_band = cv2.dilate(edges, kernel, iterations=2)
    edge_coords = np.argwhere(edge_band > 0)

    if len(edge_coords) > 0:
        max_jitter = max(1, int(scale * 3))
        n_jitter = int(len(edge_coords) * 0.55)
        chosen = rng.choice(len(edge_coords), size=n_jitter, replace=False)

        for idx in chosen:
            y, x = edge_coords[idx]
            dy = int(rng.integers(-max_jitter, max_jitter + 1))
            dx = int(rng.integers(-max_jitter, max_jitter + 1))
            ny = np.clip(y + dy, 0, h - 1)
            nx = np.clip(x + dx, 0, w - 1)
            # Variable pixel hardness: blend between source and displaced
            alpha = float(rng.uniform(0.55, 1.0))
            result[y, x] = arr[y, x] * (1 - alpha) + arr[ny, nx] * alpha

    # ── Sinusoidal wobble along contour paths ──
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    wobble_amp = max(1.0, scale * 2.5)   # pixels
    wobble_freq = float(rng.uniform(0.08, 0.18))  # cycles per pixel
    wobble_phase = float(rng.uniform(0, 2 * np.pi))

    for contour in contours:
        if len(contour) < 6:
            continue
        pts = contour.reshape(-1, 2)
        for i, (cx, cy) in enumerate(pts):
            # Perpendicular offset = wobble function along contour arc
            offset = wobble_amp * np.sin(wobble_freq * i + wobble_phase)
            offset_int = int(round(offset))
            if offset_int == 0:
                continue
            # Direction: tangent along contour → perpendicular is rotated 90°
            if i + 1 < len(pts):
                tx = pts[i + 1][0] - cx
                ty = pts[i + 1][1] - cy
            else:
                tx = cx - pts[i - 1][0]
                ty = cy - pts[i - 1][1]
            norm = max(1.0, np.sqrt(tx**2 + ty**2))
            perp_x = int(round(-ty / norm * offset_int))
            perp_y = int(round(tx / norm * offset_int))

            ny = np.clip(cy + perp_y, 0, h - 1)
            nx = np.clip(cx + perp_x, 0, w - 1)
            src_y = np.clip(cy, 0, h - 1)
            src_x = np.clip(cx, 0, w - 1)
            result[ny, nx] = arr[src_y, src_x]

    return result


# ---------------------------------------------------------------------------
# Break symmetry  (enhanced)
# ---------------------------------------------------------------------------

def _break_symmetry(arr: np.ndarray, scale: float, rng, aggressive: bool = False) -> np.ndarray:
    """
    Normal mode: finds flat regions with near-symmetric L/R colour distribution
    and adds per-pixel asymmetric noise.
    Aggressive (max_asymmetry) mode: also randomly darkens/lightens 1-3px patches
    on one side vs the other to simulate wear asymmetry.
    """
    h, w = arr.shape[:2]
    result = arr.copy()

    # Basic: add asymmetric noise weighted by horizontal position
    noise_strength = scale * (18.0 if aggressive else 8.0)
    x_pos = np.linspace(-1, 1, w)[np.newaxis, :]
    asym_weight = np.abs(x_pos)  # stronger near edges
    noise = rng.normal(0, noise_strength, arr.shape).astype(np.float32)
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + noise[:, :, c] * asym_weight

    if not aggressive:
        return result

    # Aggressive: random wear patches on one side only
    n_patches = int(scale * 12)
    for _ in range(n_patches):
        side = rng.choice([-1, 1])  # left or right only
        px = int(rng.integers(1, max(2, w // 4))) if side == -1 else int(rng.integers(max(1, 3 * w // 4), w - 1))
        py = int(rng.integers(0, h))
        r = int(rng.integers(1, 4))
        factor = float(rng.uniform(0.6, 1.3))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)
                if rng.random() < 0.65:
                    result[ny, nx] = np.clip(result[ny, nx] * factor, 0, 255)

    return result


# ---------------------------------------------------------------------------
# Scanline texture
# ---------------------------------------------------------------------------

def _scanline_texture(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    period = int(rng.choice([2, 3, 4]))
    scanline_strength = scale * 0.06
    result = arr.copy()
    for row in range(0, h, period):
        darken = 1.0 - scanline_strength * float(rng.uniform(0.5, 1.0))
        result[row, :, :] = arr[row, :, :] * darken
    return result


# ---------------------------------------------------------------------------
# Moire interference
# ---------------------------------------------------------------------------

def _moire_interference(arr: np.ndarray, scale: float, rng) -> np.ndarray:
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
        ch_strength = base_strength * float(rng.uniform(0.8, 1.2))
        result[:, :, c] = arr[:, :, c] + (moire_base + phase_shift) * ch_strength
    return result


# ---------------------------------------------------------------------------
# Shot noise
# ---------------------------------------------------------------------------

def _shot_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    photon_scale = float(rng.uniform(20, 35)) * scale
    photons = arr / 255.0 * photon_scale
    noisy = rng.poisson(np.maximum(photons, 0)).astype(np.float32)
    return noisy / photon_scale * 255.0


# ---------------------------------------------------------------------------
# Film grain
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
# Lens vignette + WB shift
# ---------------------------------------------------------------------------

def _lens_vignette_wb(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yc = np.linspace(-1, 1, h)[:, np.newaxis]
    xc = np.linspace(-1, 1, w)[np.newaxis, :]
    r2 = xc**2 + yc**2
    vignette = np.clip(1.0 - scale * 0.22 * r2, 0.70, 1.0)[:, :, np.newaxis]
    wb = np.array([
        float(rng.uniform(0.94, 1.06)),
        float(rng.uniform(0.97, 1.03)),
        float(rng.uniform(0.92, 1.06)),
    ], dtype=np.float32)
    return arr * vignette * wb[np.newaxis, np.newaxis, :]


# ---------------------------------------------------------------------------
# Colour grading
# ---------------------------------------------------------------------------

def _colour_grade(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.0 - scale * 0.28
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + float(rng.uniform(-10, 10)) * scale, 0, 255)
    result_u8 = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Palette drift in LAB
# ---------------------------------------------------------------------------

def _perturb_palette_lab(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels_lab = lab.reshape(-1, 3)
    k = min(16, max(2, len(np.unique(arr_u8.reshape(-1, 3), axis=0))))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(pixels_lab, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS)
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
# Tone curve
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
        channel_lut = np.clip(lut + rng.normal(0, scale * 2.0, 256).astype(np.float32), 0, 255)
        arr_u8_c = np.clip(arr[:, :, c], 0, 255).astype(np.uint8)
        result[:, :, c] = channel_lut[arr_u8_c]
    return result


# ---------------------------------------------------------------------------
# Standard hand dither
# ---------------------------------------------------------------------------

BAYER_4x4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def _hand_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    bayer = np.clip(BAYER_4x4 + rng.uniform(-0.08, 0.08, BAYER_4x4.shape).astype(np.float32), 0, 1)
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    dither_map = (bayer_tiled - 0.5) * scale * 6.0
    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + dither_map
    return result


# ---------------------------------------------------------------------------
# Combined multi-method dither  (NEW)
# ---------------------------------------------------------------------------

def _combined_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Combines three dithering approaches for maximum pattern diversity:
      1. Perturbed Bayer ordered dither (regular grid)
      2. Blue-noise-approximated random dither (irregular, organic)
      3. Luma-weighted error-diffusion noise (brightness-aware)

    Each is applied at a fraction of its full strength and combined, so
    the result has characteristics of all three without looking artificial.
    """
    h, w = arr.shape[:2]

    # 1. Bayer (perturbed)
    bayer = np.clip(BAYER_4x4 + rng.uniform(-0.12, 0.12, BAYER_4x4.shape).astype(np.float32), 0, 1)
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    d_bayer = (bayer_tiled - 0.5) * scale * 5.0

    # 2. Random (blue-noise approximation via low-res upsampled noise)
    sh, sw = max(1, h // 2), max(1, w // 2)
    raw_random = rng.uniform(-1, 1, (sh, sw)).astype(np.float32)
    d_random = cv2.resize(raw_random, (w, h), interpolation=cv2.INTER_LINEAR) * scale * 5.0

    # 3. Luma-weighted error-diffusion noise
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    luma_weight = np.clip(1.0 - np.abs(luma - 0.5) * 2, 0.2, 1.0)  # strongest in midtones
    d_luma = rng.normal(0, scale * 6.0, (h, w)).astype(np.float32) * luma_weight

    # Blend: 40% Bayer + 35% random + 25% luma
    combined = d_bayer * 0.40 + d_random * 0.35 + d_luma * 0.25

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + combined
    return result


# ---------------------------------------------------------------------------
# Multi-pass JPEG encode
# ---------------------------------------------------------------------------

def _multipass_jpeg(img: Image.Image, scale: float, rng) -> Image.Image:
    """3 passes at gentle/medium, 4 at strong, 5 at extreme."""
    n_passes = 5 if scale >= 1.2 else 4 if scale >= 0.9 else 3
    current = img
    for _ in range(n_passes):
        q = int(rng.integers(72, 87))
        buf = io.BytesIO()
        current.convert("RGB").save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        current = Image.open(buf).copy()
    return current
