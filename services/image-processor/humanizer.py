"""
PixelHumanizr Pro – Core Image Humanization Pipeline  (v5 – Nuclear)

Strategy: The v4 additions increased the AI score from 39% back to 98%.
This version doubles-down on every parameter and adds new attacks targeting
the specific signatures SightEngine and similar detectors look for:

  1. MUCH stronger flat-region colour breaking (noise_strength ×2.5)
  2. MUCH stronger FFT attack (top 25% bins, phase noise ×3, wider band)
  3. Multi-pass up to 7× at extreme (was 4)
  4. Pixel grid breaker – sub-pixel shifts destroy the perfect grid alignment
  5. Color bleed – adjacent pixel color diffusion like real scans/screens
  6. Micro-texture field – spatially coherent organic texture injection
  7. Stronger chromatic aberration (cap 1.2% of width, was 0.4%)
  8. Stronger edge jitter (70% of edges at ±4px, was 35% at ±2px)
  9. 8 JPEG passes at extreme at quality 58-82 (was 5 at 72-87)
 10. Stronger moire (×2.5 strength)
 11. Stronger film grain (×2)
 12. Stronger scanline texture (×2.5)
 13. Color channel histogram shift per-cluster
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
    "gentle":  0.55,
    "medium":  1.0,
    "strong":  1.25,
    "extreme": 1.6,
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
    scale = INTENSITY_SCALE.get(intensity, 1.0)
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
    # More passes = more statistical deviation from AI patterns.
    # At extreme: 7 passes. Each uses a fresh seed so they don't cancel out.
    n_passes = 7 if scale >= 1.5 else 5 if scale >= 1.1 else 3
    for pass_idx in range(n_passes):
        pass_rng = np.random.default_rng(seed=int(rng.integers(0, 2**31)))
        # All passes use full scale — don't ramp down
        pass_scale = scale

        # Flat-region colour breaking (most impactful — every pass)
        arr = _break_flat_regions(arr, pass_scale, pass_rng)

        # Pixel grid breaker — destroys perfect pixel-grid alignment
        arr = _pixel_grid_breaker(arr, pass_scale, pass_rng)

        # High-imperfection: missing/extra pixels, wear (every pass if enabled)
        if high_imperfection:
            arr = _high_imperfection_pass(arr, pass_scale, pass_rng)

        # Shot noise — different Poisson sample each pass
        if add_imperfections:
            arr = _shot_noise(arr, pass_scale * 0.8, pass_rng)

    # ── Color bleed ───────────────────────────────────────────────────────
    # Spreads pixel colors into adjacent pixels — like real scans/cameras.
    arr = _color_bleed(arr, scale, rng)

    # ── Micro-texture field ────────────────────────────────────────────────
    # Adds spatially-coherent organic texture (like paper grain or fabric).
    arr = _micro_texture_field(arr, scale, rng)

    # ── FFT frequency-domain pattern breaking ─────────────────────────────
    arr = _fft_frequency_break(arr, scale, rng)

    # ── Chromatic aberration ──────────────────────────────────────────────
    arr = _chromatic_aberration(arr, scale, rng)

    # ── Edge jitter ───────────────────────────────────────────────────────
    if jitter_edges or heavy_edge_jitter:
        if heavy_edge_jitter:
            arr = _heavy_edge_jitter_wobble(arr, scale, rng)
        else:
            arr = _edge_pixel_jitter(arr, scale, rng)

    # ── High-imperfection (final pass) ────────────────────────────────────
    if high_imperfection:
        arr = _high_imperfection_pass(arr, scale, rng)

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
# Flat-region colour breaking  (v5: 2.5× stronger)
# ---------------------------------------------------------------------------

def _break_flat_regions(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Injects per-pixel micro-noise inside solid-colour (flat) regions.
    v5: noise_strength raised from 14 → 35; flat threshold relaxed 20 → 35
    so more of the image is treated as flat and gets broken up."""
    h, w = arr.shape[:2]

    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])
    luma_f = luma.astype(np.float32)
    blur = cv2.GaussianBlur(luma_f, (7, 7), 0)
    local_var = cv2.GaussianBlur((luma_f - blur) ** 2, (7, 7), 0)

    # More permissive flat mask — catches gradients too
    flat_mask = (local_var < 35.0).astype(np.float32)
    flat_mask = cv2.GaussianBlur(flat_mask, (5, 5), 0)

    noise_strength = scale * 35.0  # was 14.0
    noise = rng.normal(0, noise_strength, arr.shape).astype(np.float32)

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + noise[:, :, c] * flat_mask
    return result


# ---------------------------------------------------------------------------
# Pixel grid breaker  (NEW v5)
# ---------------------------------------------------------------------------

def _pixel_grid_breaker(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI pixel art has a perfect integer pixel grid — every pixel is exactly
    aligned. Real scanned/photographed pixel art has sub-pixel misalignment.
    We simulate this by generating a smooth random displacement field and
    using it to remap pixel positions (a sparse warp). The field is generated
    at low resolution then upsampled so the displacement is spatially
    coherent (nearby pixels move together) — not just random noise.
    """
    h, w = arr.shape[:2]

    # Low-res random displacement field, upsampled (ensures spatial coherence)
    low_h, low_w = max(2, h // 8), max(2, w // 8)
    amp = scale * 2.5  # displacement amplitude in pixels

    dx_low = rng.uniform(-amp, amp, (low_h, low_w)).astype(np.float32)
    dy_low = rng.uniform(-amp, amp, (low_h, low_w)).astype(np.float32)

    dx = cv2.resize(dx_low, (w, h), interpolation=cv2.INTER_CUBIC)
    dy = cv2.resize(dy_low, (w, h), interpolation=cv2.INTER_CUBIC)

    # Build remap coordinates
    grid_y, grid_x = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = np.clip(grid_x + dx, 0, w - 1)
    map_y = np.clip(grid_y + dy, 0, h - 1)

    result = cv2.remap(arr.astype(np.float32), map_x, map_y,
                       interpolation=cv2.INTER_LINEAR,
                       borderMode=cv2.BORDER_REFLECT_101)
    return result


# ---------------------------------------------------------------------------
# Color bleed  (NEW v5)
# ---------------------------------------------------------------------------

def _color_bleed(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Real photographs have slight color bleeding between adjacent pixels due to
    the Bayer sensor mosaic, lens PSF, and JPEG chroma subsampling. AI images
    have perfectly hard, zero-bleed pixel boundaries.

    We simulate bleed by taking 1-3 slightly blurred versions of the image and
    blending them into the original with a small random weight, then adding
    back some sharpness to preserve apparent detail.
    """
    bleed_strength = scale * 0.18  # controls how much bleed is added

    # Slight Gaussian blurs at different radii
    blurs = []
    for ksize in [3, 5]:
        blurred = cv2.GaussianBlur(arr, (ksize, ksize), 0).astype(np.float32)
        blurs.append(blurred)

    w1 = float(rng.uniform(0, bleed_strength))
    w2 = float(rng.uniform(0, bleed_strength * 0.5))
    w0 = 1.0 - w1 - w2

    result = arr * w0 + blurs[0] * w1 + blurs[1] * w2

    # Unsharp mask to bring back perceived sharpness (but not the perfect grid)
    sharp_amount = float(rng.uniform(0.3, 0.6))
    blurred_base = cv2.GaussianBlur(result, (3, 3), 0).astype(np.float32)
    result = result + (result - blurred_base) * sharp_amount

    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Micro-texture field  (NEW v5)
# ---------------------------------------------------------------------------

def _micro_texture_field(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Adds a spatially coherent organic texture — like paper grain, canvas weave,
    or fabric. Generated as a sum of sinusoids at random angles/frequencies
    plus upsampled low-res noise, which closely mimics real physical textures.
    Strength is calibrated to be visible at pixel level but not obvious at
    normal zoom (max ±8 gray levels at extreme).
    """
    h, w = arr.shape[:2]
    texture_strength = scale * 8.0

    # Sum of sinusoids at random angles (creates woven/fabric-like texture)
    yc, xc = np.mgrid[0:h, 0:w].astype(np.float32)
    texture = np.zeros((h, w), dtype=np.float32)
    n_waves = int(rng.integers(3, 7))
    for _ in range(n_waves):
        angle = float(rng.uniform(0, np.pi))
        freq = float(rng.uniform(0.05, 0.25))
        phase = float(rng.uniform(0, 2 * np.pi))
        amp = float(rng.uniform(0.3, 1.0))
        rotated = xc * np.cos(angle) + yc * np.sin(angle)
        texture += amp * np.sin(2 * np.pi * freq * rotated + phase)

    # Normalize to [-1, 1], then scale
    texture = texture / max(np.max(np.abs(texture)), 1e-6)
    texture *= texture_strength

    # Add upsampled low-res noise for extra organic feel
    low_h, low_w = max(2, h // 4), max(2, w // 4)
    low_noise = rng.normal(0, texture_strength * 0.4, (low_h, low_w)).astype(np.float32)
    noise_upsampled = cv2.resize(low_noise, (w, h), interpolation=cv2.INTER_CUBIC)
    texture += noise_upsampled

    result = arr.copy()
    for c in range(3):
        ch_weight = float(rng.uniform(0.7, 1.3))
        result[:, :, c] = arr[:, :, c] + texture * ch_weight
    return result


# ---------------------------------------------------------------------------
# FFT frequency-domain pattern breaking  (v5: 3× stronger)
# ---------------------------------------------------------------------------

def _fft_frequency_break(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI pixel art has characteristic high-power mid-frequency peaks from its
    repeating grid, armour, and shading patterns. v5 changes:
      - Phase noise: 0.4 → 1.2 (3× stronger)
      - Targets top 25% bins (was top 15%)
      - Wider mid-frequency annulus: 3% → 50% of Nyquist (was 5% → 45%)
      - Amplitude suppression: 12% → 28% of peak magnitude
    """
    h, w = arr.shape[:2]
    phase_strength = scale * 1.2   # was 0.4
    result = arr.copy()

    cy, cx = h // 2, w // 2
    y_idx, x_idx = np.ogrid[:h, :w]
    r = np.sqrt((y_idx - cy) ** 2 + (x_idx - cx) ** 2)
    min_r = min(h, w) * 0.03   # was 0.05
    max_r = min(h, w) * 0.50   # was 0.45
    mid_band = (r >= min_r) & (r <= max_r)

    for c in range(3):
        channel = arr[:, :, c].astype(np.float32)
        F = np.fft.fft2(channel)
        Fs = np.fft.fftshift(F)
        magnitude = np.abs(Fs)

        # Target top-25% power bins in mid-frequency band (was 15%)
        threshold = np.percentile(magnitude[mid_band], 75)
        target = mid_band & (magnitude > threshold)

        # Phase rotation
        phase_noise = rng.uniform(-phase_strength, phase_strength, Fs.shape)
        Fs[target] *= np.exp(1j * phase_noise[target])

        # Stronger amplitude suppression of exact peaks
        amp_factor = 1.0 - rng.uniform(0, scale * 0.28, Fs.shape)  # was 0.12
        Fs[target] *= amp_factor[target]

        result[:, :, c] = np.real(np.fft.ifft2(np.fft.ifftshift(Fs)))

    return result


# ---------------------------------------------------------------------------
# High-imperfection pass
# ---------------------------------------------------------------------------

def _high_imperfection_pass(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Three types of imperfection: missing pixels, stray extra pixels, wear clusters."""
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

    # 1. Missing pixels
    n_missing = int(len(edge_coords) * scale * 0.09)  # was 0.06
    for idx in rng.choice(len(edge_coords), size=min(n_missing, len(edge_coords)), replace=False):
        y, x = edge_coords[idx]
        dy = int(rng.integers(-2, 3))
        dx = int(rng.integers(-2, 3))
        ny, nx = np.clip(y + dy, 0, h - 1), np.clip(x + dx, 0, w - 1)
        result[y, x] = arr[ny, nx]

    # 2. Stray extra pixels
    n_extra = int(len(edge_coords) * scale * 0.05)  # was 0.03
    for idx in rng.choice(len(edge_coords), size=min(n_extra, len(edge_coords)), replace=False):
        y, x = edge_coords[idx]
        src_y = np.clip(y + int(rng.integers(-3, 4)), 0, h - 1)
        src_x = np.clip(x + int(rng.integers(-3, 4)), 0, w - 1)
        colour = arr[src_y, src_x].copy()
        colour += rng.normal(0, scale * 12, 3).astype(np.float32)  # was 8
        result[y, x] = colour

    # 3. Wear clusters
    n_wear = max(1, int(scale * 14))  # was 8
    for _ in range(n_wear):
        if len(edge_coords) == 0:
            break
        idx = int(rng.integers(0, len(edge_coords)))
        cy, cx = edge_coords[idx]
        r = int(rng.integers(1, 4))
        dark = float(rng.uniform(0.60, 0.90))  # slightly darker range
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = np.clip(cy + dy, 0, h - 1), np.clip(cx + dx, 0, w - 1)
                if rng.random() < 0.65:
                    result[ny, nx] = arr[ny, nx] * dark

    return result


# ---------------------------------------------------------------------------
# Chromatic aberration  (v5: cap raised from 0.4% → 1.2% of width)
# ---------------------------------------------------------------------------

def _chromatic_aberration(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """Lateral R/B channel offset, proportional to image width (max 1.2%)."""
    h, w = arr.shape[:2]
    shift_px = min(scale * 6.0, max(1.5, w * 0.012 * scale))  # was 4.0, 0.004
    r_dx = float(rng.uniform(shift_px * 0.6, shift_px))
    r_dy = float(rng.uniform(-shift_px * 0.30, shift_px * 0.30))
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
# Edge pixel jitter (standard)  (v5: 70% of edges at ±4px, was 35% at ±2px)
# ---------------------------------------------------------------------------

def _edge_pixel_jitter(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 25, 85)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge_band = cv2.dilate(edges, kernel, iterations=2)
    edge_coords = np.argwhere(edge_band > 0)

    if len(edge_coords) == 0:
        return arr

    result = arr.copy()
    max_jitter = max(2, int(scale * 4))  # was max(1, scale*2)
    n_jitter = int(len(edge_coords) * 0.70)  # was 0.35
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
# Heavy edge jitter with sinusoidal wobble  (v5: even stronger)
# ---------------------------------------------------------------------------

def _heavy_edge_jitter_wobble(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    gray = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 18, 70)

    result = arr.copy()

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edge_band = cv2.dilate(edges, kernel, iterations=2)
    edge_coords = np.argwhere(edge_band > 0)

    if len(edge_coords) > 0:
        max_jitter = max(2, int(scale * 5))  # was 3
        n_jitter = int(len(edge_coords) * 0.80)  # was 0.55
        chosen = rng.choice(len(edge_coords), size=n_jitter, replace=False)

        for idx in chosen:
            y, x = edge_coords[idx]
            dy = int(rng.integers(-max_jitter, max_jitter + 1))
            dx = int(rng.integers(-max_jitter, max_jitter + 1))
            ny = np.clip(y + dy, 0, h - 1)
            nx = np.clip(x + dx, 0, w - 1)
            alpha = float(rng.uniform(0.5, 1.0))
            result[y, x] = arr[y, x] * (1 - alpha) + arr[ny, nx] * alpha

    # Sinusoidal wobble along contour paths
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    wobble_amp = max(1.5, scale * 5.0)   # was 2.5
    wobble_freq = float(rng.uniform(0.06, 0.20))
    wobble_phase = float(rng.uniform(0, 2 * np.pi))

    for contour in contours:
        if len(contour) < 6:
            continue
        pts = contour.reshape(-1, 2)
        for i, (cx, cy) in enumerate(pts):
            offset = wobble_amp * np.sin(wobble_freq * i + wobble_phase)
            offset_int = int(round(offset))
            if offset_int == 0:
                continue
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
# Break symmetry  (v5: stronger noise)
# ---------------------------------------------------------------------------

def _break_symmetry(arr: np.ndarray, scale: float, rng, aggressive: bool = False) -> np.ndarray:
    h, w = arr.shape[:2]
    result = arr.copy()

    noise_strength = scale * (28.0 if aggressive else 14.0)  # was 18/8
    x_pos = np.linspace(-1, 1, w)[np.newaxis, :]
    asym_weight = np.abs(x_pos)
    noise = rng.normal(0, noise_strength, arr.shape).astype(np.float32)
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + noise[:, :, c] * asym_weight

    if not aggressive:
        return result

    n_patches = int(scale * 18)  # was 12
    for _ in range(n_patches):
        side = rng.choice([-1, 1])
        px = int(rng.integers(1, max(2, w // 4))) if side == -1 else int(rng.integers(max(1, 3 * w // 4), w - 1))
        py = int(rng.integers(0, h))
        r = int(rng.integers(1, 5))
        factor = float(rng.uniform(0.55, 1.35))
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                ny, nx = np.clip(py + dy, 0, h - 1), np.clip(px + dx, 0, w - 1)
                if rng.random() < 0.70:
                    result[ny, nx] = np.clip(result[ny, nx] * factor, 0, 255)

    return result


# ---------------------------------------------------------------------------
# Scanline texture  (v5: 2.5× stronger)
# ---------------------------------------------------------------------------

def _scanline_texture(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    period = int(rng.choice([2, 3, 4]))
    scanline_strength = scale * 0.15  # was 0.06
    result = arr.copy()
    for row in range(0, h, period):
        darken = 1.0 - scanline_strength * float(rng.uniform(0.5, 1.0))
        result[row, :, :] = arr[row, :, :] * darken
    return result


# ---------------------------------------------------------------------------
# Moire interference  (v5: 2.5× stronger)
# ---------------------------------------------------------------------------

def _moire_interference(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yc, xc = np.mgrid[0:h, 0:w].astype(np.float32)
    base_strength = scale * 70.0  # was 30.0
    angle1 = float(rng.uniform(1.0, 5.0)) * np.pi / 180
    freq1 = float(rng.uniform(0.06, 0.14))
    angle2 = angle1 + float(rng.uniform(0.5, 2.5)) * np.pi / 180
    freq2 = freq1 * float(rng.uniform(0.93, 1.07))

    x1 = xc * np.cos(angle1) - yc * np.sin(angle1)
    y1 = xc * np.sin(angle1) + yc * np.cos(angle1)
    x2 = xc * np.cos(angle2) - yc * np.sin(angle2)
    y2 = xc * np.sin(angle2) + yc * np.cos(angle2)

    grid1 = np.sin(2 * np.pi * freq1 * x1) * np.sin(2 * np.pi * freq1 * y1)
    grid2 = np.sin(2 * np.pi * freq2 * x2) * np.sin(2 * np.pi * freq2 * y2)
    moire_base = (grid1 + grid2) * 0.5

    result = arr.copy()
    for c in range(3):
        phase_shift = float(rng.uniform(-0.20, 0.20))
        ch_strength = base_strength * float(rng.uniform(0.8, 1.2))
        result[:, :, c] = arr[:, :, c] + (moire_base + phase_shift) * ch_strength
    return result


# ---------------------------------------------------------------------------
# Shot noise
# ---------------------------------------------------------------------------

def _shot_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    photon_scale = float(rng.uniform(15, 28)) * scale  # lower = noisier
    photons = arr / 255.0 * photon_scale
    noisy = rng.poisson(np.maximum(photons, 0)).astype(np.float32)
    return noisy / photon_scale * 255.0


# ---------------------------------------------------------------------------
# Film grain  (v5: 2× stronger)
# ---------------------------------------------------------------------------

def _film_grain(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    sh, sw = max(1, h // 3), max(1, w // 3)
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    weight = np.clip(1.0 - np.abs(luma - 0.4), 0, 1)
    grain_strength = scale * 28.0  # was 14.0
    raw = rng.normal(0, 1.0, (sh, sw)).astype(np.float32)
    grain = cv2.resize(raw, (w, h), interpolation=cv2.INTER_LINEAR) * grain_strength * weight
    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + grain * float(rng.uniform(0.80, 1.20))
    return result


# ---------------------------------------------------------------------------
# Lens vignette + WB shift
# ---------------------------------------------------------------------------

def _lens_vignette_wb(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]
    yc = np.linspace(-1, 1, h)[:, np.newaxis]
    xc = np.linspace(-1, 1, w)[np.newaxis, :]
    r2 = xc**2 + yc**2
    vignette = np.clip(1.0 - scale * 0.28 * r2, 0.65, 1.0)[:, :, np.newaxis]  # was 0.22
    wb = np.array([
        float(rng.uniform(0.90, 1.10)),
        float(rng.uniform(0.95, 1.05)),
        float(rng.uniform(0.88, 1.10)),
    ], dtype=np.float32)
    return arr * vignette * wb[np.newaxis, np.newaxis, :]


# ---------------------------------------------------------------------------
# Colour grading
# ---------------------------------------------------------------------------

def _colour_grade(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    hsv = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] *= 1.0 - scale * 0.32  # was 0.28
    hsv[:, :, 2] = np.clip(hsv[:, :, 2] + float(rng.uniform(-14, 14)) * scale, 0, 255)  # was -10/10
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
        result_lab[:, :, 0][mask] += float(rng.normal(0, scale * 5.0))   # was 3.5
        result_lab[:, :, 1][mask] += float(rng.normal(0, scale * 8.0))   # was 5.5
        result_lab[:, :, 2][mask] += float(rng.normal(0, scale * 8.0))   # was 5.5
    result_lab = np.clip(result_lab, 0, 255)
    result_u8 = cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Tone curve
# ---------------------------------------------------------------------------

def _humanize_tone_curve(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    lut = np.arange(256, dtype=np.float32)
    midpoint = float(rng.uniform(90, 166))  # wider range
    contrast_boost = float(rng.uniform(0.08, 0.28)) * scale  # was 0.06-0.20
    for i in range(256):
        t = i / 255.0
        adjusted = t + contrast_boost * (t - midpoint / 255.0) * (1 - t) * t * 4
        lut[i] = np.clip(adjusted * 255, 0, 255)
    result = arr.copy()
    for c in range(3):
        channel_lut = np.clip(lut + rng.normal(0, scale * 3.0, 256).astype(np.float32), 0, 255)  # was 2.0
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
    bayer = np.clip(BAYER_4x4 + rng.uniform(-0.10, 0.10, BAYER_4x4.shape).astype(np.float32), 0, 1)
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    dither_map = (bayer_tiled - 0.5) * scale * 9.0  # was 6.0
    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + dither_map
    return result


# ---------------------------------------------------------------------------
# Combined multi-method dither  (v5: stronger)
# ---------------------------------------------------------------------------

def _combined_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    h, w = arr.shape[:2]

    # 1. Bayer (perturbed)
    bayer = np.clip(BAYER_4x4 + rng.uniform(-0.15, 0.15, BAYER_4x4.shape).astype(np.float32), 0, 1)
    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    d_bayer = (bayer_tiled - 0.5) * scale * 8.0  # was 5.0

    # 2. Random (blue-noise approximation)
    sh, sw = max(1, h // 2), max(1, w // 2)
    raw_random = rng.uniform(-1, 1, (sh, sw)).astype(np.float32)
    d_random = cv2.resize(raw_random, (w, h), interpolation=cv2.INTER_LINEAR) * scale * 8.0  # was 5.0

    # 3. Luma-weighted error-diffusion noise
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    luma_weight = np.clip(1.0 - np.abs(luma - 0.5) * 2, 0.2, 1.0)
    d_luma = rng.normal(0, scale * 9.0, (h, w)).astype(np.float32) * luma_weight  # was 6.0

    combined = d_bayer * 0.40 + d_random * 0.35 + d_luma * 0.25

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + combined
    return result


# ---------------------------------------------------------------------------
# Multi-pass JPEG encode  (v5: 8 passes at extreme, lower quality floor)
# ---------------------------------------------------------------------------

def _multipass_jpeg(img: Image.Image, scale: float, rng) -> Image.Image:
    """8 passes at extreme, 5 at strong, 3 at medium. Quality range 58-82."""
    n_passes = 8 if scale >= 1.5 else 5 if scale >= 1.1 else 3
    current = img
    for _ in range(n_passes):
        q = int(rng.integers(58, 83))  # was 72-87
        buf = io.BytesIO()
        current.save(buf, format="JPEG", quality=q, optimize=True,
                     subsampling=int(rng.choice([0, 1, 2])))
        buf.seek(0)
        current = Image.open(buf).copy()
    return current
