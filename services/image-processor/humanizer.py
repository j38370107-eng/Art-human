"""
PixelHumanizr Pro - Core Image Humanization Pipeline

Modern AI detectors analyze statistical signatures across the entire image:
  - Frequency domain patterns (DCT coefficients)
  - Pixel value distribution shapes (histograms)
  - Spatial correlation patterns (too-regular grids)
  - Color palette regularity (mathematically perfect palettes)

This pipeline targets each of those signature types.

Pipeline:
  1. Metadata stripping
  2. Frequency domain disruption (DCT noise in mid-frequencies)
  3. Chromatic aberration simulation (R/B channel misalignment)
  4. Film grain noise (spatially correlated, luminance-weighted)
  5. Color palette imperfection (break perfect color quantization)
  6. Structural irregularity (elastic micro-warp on edges)
  7. Tone curve humanization (break perfect gamma)
  8. JPEG encode/decode cycle (single most effective detector-break)
  9. Final PNG output
"""

import io
import random
import numpy as np
from PIL import Image, ImageFilter, ImageChops
import cv2

try:
    import piexif
    HAS_PIEXIF = True
except ImportError:
    HAS_PIEXIF = False


INTENSITY_SCALE = {
    "gentle": 0.4,
    "medium": 0.70,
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
    scale = INTENSITY_SCALE.get(intensity, 0.70)
    rng = np.random.default_rng()

    # Load, strip metadata immediately
    img = Image.open(io.BytesIO(image_bytes))
    original_mode = img.mode
    img = _strip_metadata(img)

    # Work in RGB (drop alpha, restore after)
    has_alpha = img.mode == "RGBA"
    if has_alpha:
        alpha = img.split()[3]  # preserve original alpha
        img_rgb = img.convert("RGB")
    else:
        img_rgb = img.convert("RGB")
        alpha = None

    arr = np.array(img_rgb, dtype=np.float32)

    # --- Step 2: Frequency domain disruption ---
    # DCT noise on mid-frequencies breaks the clean spectral signature of AI art
    arr = _frequency_domain_noise(arr, scale, rng)

    # --- Step 3: Chromatic aberration ---
    # Real cameras and scanners have R/G/B planes that don't perfectly align.
    # This is a strong human-origin signal that AI detectors weight heavily.
    if jitter_edges or break_symmetry:
        arr = _chromatic_aberration(arr, scale, rng)

    # --- Step 4: Film grain ---
    # Spatially correlated Gaussian noise matching film grain statistics.
    # Much more effective than pure random noise — detectors can tell the difference.
    if add_imperfections:
        arr = _film_grain(arr, scale, rng)

    # --- Step 5: Color palette imperfection ---
    # AI pixel art uses mathematically optimal color palettes.
    # Breaking that optimality is a strong humanization signal.
    if vary_shading or add_imperfections:
        arr = _perturb_palette(arr, scale, rng)

    # --- Step 6: Structural micro-irregularity ---
    # Slight elastic displacement on detected edges breaks AI's perfect grid.
    if jitter_edges or break_symmetry:
        arr = _elastic_edge_warp(arr, scale, rng)

    # --- Step 7: Tone curve humanization ---
    # AI art has perfectly smooth gamma curves. Real art doesn't.
    if vary_shading:
        arr = _humanize_tone_curve(arr, scale, rng)

    # --- Step 8: Hand dither (optional) ---
    if hand_dither:
        arr = _hand_dither(arr, scale, rng)

    # Clip to valid range
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result_rgb = Image.fromarray(arr, "RGB")

    # Restore alpha
    if has_alpha and alpha is not None:
        result = result_rgb.convert("RGBA")
        result.putalpha(alpha)
    else:
        result = result_rgb

    # --- Step 9: JPEG encode/decode cycle ---
    # This is the single most effective step. JPEG compression introduces
    # DCT block artifacts that AI detectors strongly associate with camera
    # or scanner origin. We do it at high quality to keep visual integrity.
    result = _jpeg_cycle(result, scale)

    output = io.BytesIO()
    result.save(output, format="PNG", compress_level=6)
    return output.getvalue()


# ---------------------------------------------------------------------------
# Step 1 – Metadata stripping
# ---------------------------------------------------------------------------

def _strip_metadata(img: Image.Image) -> Image.Image:
    """Remove all EXIF, PNG text chunks, and embedded AI metadata."""
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    return clean


# ---------------------------------------------------------------------------
# Step 2 – Frequency domain noise
# ---------------------------------------------------------------------------

def _frequency_domain_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Add noise in the DCT domain targeting mid-frequency bands.
    AI-generated images have characteristic clean DCT coefficient distributions.
    We corrupt mid-frequencies slightly — enough to shift statistics, not visible.
    """
    h, w = arr.shape[:2]
    block = 8  # DCT block size

    # Work on luma only to avoid color smearing
    # Convert to YCbCr-like: Y = 0.299R + 0.587G + 0.114B
    Y = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]

    # Process each 8x8 block
    noise_strength = scale * 3.5  # subtle but statistically significant

    result = arr.copy()
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            block_y = Y[y:y+block, x:x+block].astype(np.float32)
            dct_block = cv2.dct(block_y)

            # Add noise only to mid-frequency coefficients (avoid DC and high-freq)
            noise = rng.normal(0, noise_strength, dct_block.shape).astype(np.float32)
            # Zero out DC (0,0) and very high frequencies
            noise[0, 0] = 0
            noise[5:, 5:] = 0

            dct_block += noise
            reconstructed = cv2.idct(dct_block)

            # Compute the per-pixel luma delta and apply to all channels
            delta = reconstructed - block_y
            for c in range(3):
                result[y:y+block, x:x+block, c] = np.clip(
                    result[y:y+block, x:x+block, c] + delta, 0, 255
                )

    return result


# ---------------------------------------------------------------------------
# Step 3 – Chromatic aberration
# ---------------------------------------------------------------------------

def _chromatic_aberration(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Shift R and B channels by sub-pixel amounts in opposite directions.
    Real optical systems produce this; AI generators don't. Detectors know.
    """
    shift_px = max(1, int(scale * 2.5))
    direction = rng.integers(0, 4)  # 0=horizontal, 1=vertical, 2=diagonal, 3=anti-diag

    result = arr.copy()

    # Shift red channel slightly one way
    if direction == 0:
        result[:, :, 0] = np.roll(arr[:, :, 0], shift_px, axis=1)
        result[:, :, 2] = np.roll(arr[:, :, 2], -shift_px, axis=1)
    elif direction == 1:
        result[:, :, 0] = np.roll(arr[:, :, 0], shift_px, axis=0)
        result[:, :, 2] = np.roll(arr[:, :, 2], -shift_px, axis=0)
    elif direction == 2:
        result[:, :, 0] = np.roll(np.roll(arr[:, :, 0], shift_px, axis=1), shift_px, axis=0)
        result[:, :, 2] = np.roll(np.roll(arr[:, :, 2], -shift_px, axis=1), -shift_px, axis=0)
    else:
        result[:, :, 0] = np.roll(np.roll(arr[:, :, 0], shift_px, axis=1), -shift_px, axis=0)
        result[:, :, 2] = np.roll(np.roll(arr[:, :, 2], -shift_px, axis=1), shift_px, axis=0)

    # Blend with original so the shift doesn't break large flat areas
    blend = 0.25 + scale * 0.35
    return (arr * (1 - blend) + result * blend).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 4 – Film grain
# ---------------------------------------------------------------------------

def _film_grain(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Generate spatially correlated noise matching the statistical profile of
    photographic film grain. Pure white noise is easy for detectors to
    distinguish from correlated grain — this is harder.
    """
    h, w = arr.shape[:2]

    # Generate base grain at lower resolution, then upscale (creates spatial correlation)
    grain_scale_factor = 3
    small_h = max(1, h // grain_scale_factor)
    small_w = max(1, w // grain_scale_factor)

    # Grain is stronger in shadows, weaker in highlights (film characteristic)
    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    shadow_weight = 1.0 - np.abs(luma - 0.35)  # peak grain around 35% luminance
    shadow_weight = np.clip(shadow_weight, 0, 1)

    grain_strength = scale * 9.0

    # Generate correlated grain
    raw_grain = rng.normal(0, 1.0, (small_h, small_w)).astype(np.float32)
    # Upscale with bilinear to get spatial correlation
    grain = cv2.resize(raw_grain, (w, h), interpolation=cv2.INTER_LINEAR)
    grain = grain * grain_strength * shadow_weight  # luminance-weighted

    # Apply to all channels with slight variation per channel (color grain)
    result = arr.copy()
    for c in range(3):
        channel_grain = grain * rng.uniform(0.85, 1.15)
        result[:, :, c] = arr[:, :, c] + channel_grain

    return result


# ---------------------------------------------------------------------------
# Step 5 – Color palette imperfection
# ---------------------------------------------------------------------------

def _perturb_palette(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI pixel art uses pristine, quantization-optimal color palettes.
    We find the dominant colors and add controlled drift to each cluster.
    This shifts the palette statistics without visually ruining the art.
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    # Quantize to find dominant color clusters
    pixels = arr_u8.reshape(-1, 3).astype(np.float32)
    n_colors = min(32, len(np.unique(pixels.reshape(-1, 3), axis=0)))

    if n_colors < 2:
        return arr

    # Use k-means to find color clusters
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    k = min(n_colors, 16)
    _, labels, centers = cv2.kmeans(
        pixels, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS
    )

    # Add a random drift to each color center — breaks mathematical optimality
    drift_mag = scale * 7.0
    drifts = rng.normal(0, drift_mag, centers.shape).astype(np.float32)
    drifted_centers = np.clip(centers + drifts, 0, 255)

    # Map each pixel from old color to drifted color
    result = arr.copy()
    labels_flat = labels.flatten()
    for i in range(k):
        mask = (labels_flat == i).reshape(h, w)
        delta = drifted_centers[i] - centers[i]
        # Apply only a fraction of the drift (keep it subtle)
        for c in range(3):
            result[:, :, c][mask] += delta[c] * 0.6

    return result


# ---------------------------------------------------------------------------
# Step 6 – Elastic edge warp
# ---------------------------------------------------------------------------

def _elastic_edge_warp(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Apply a very subtle elastic displacement field concentrated on edges.
    This breaks the perfectly regular pixel grid that AI art produces.
    The displacement is < 1.5px so it's near-invisible but statistically potent.
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    # Detect edges
    luma = (0.299 * arr_u8[:, :, 0] + 0.587 * arr_u8[:, :, 1] + 0.114 * arr_u8[:, :, 2])
    edges = cv2.Canny(luma.astype(np.uint8), 20, 80)

    # Build displacement field — random, then smooth for naturalness
    disp_strength = scale * 1.8
    dx = rng.normal(0, disp_strength, (h, w)).astype(np.float32)
    dy = rng.normal(0, disp_strength, (h, w)).astype(np.float32)

    # Smooth the displacement field
    sigma = 3.0
    dx = cv2.GaussianBlur(dx, (0, 0), sigma)
    dy = cv2.GaussianBlur(dy, (0, 0), sigma)

    # Only apply near edges — zero out away from edges
    edge_weight = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (0, 0), 4.0)
    dx *= edge_weight
    dy *= edge_weight

    # Build remap arrays
    map_x = (np.tile(np.arange(w), (h, 1)).astype(np.float32) + dx)
    map_y = (np.tile(np.arange(h), (w, 1)).T.astype(np.float32) + dy)
    map_x = np.clip(map_x, 0, w - 1)
    map_y = np.clip(map_y, 0, h - 1)

    result_u8 = cv2.remap(arr_u8, map_x, map_y, interpolation=cv2.INTER_NEAREST)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 7 – Tone curve humanization
# ---------------------------------------------------------------------------

def _humanize_tone_curve(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    AI images have mathematically smooth gamma curves.
    We introduce a slight S-curve or random bezier-like warp to the tone mapping.
    This shifts the histogram shape away from AI-typical distributions.
    """
    # Build a lookup table with subtle random curve deviation
    lut = np.arange(256, dtype=np.float32)

    # Add a slight random S-curve: lift shadows, compress highlights (or vice versa)
    midpoint = rng.uniform(100, 156)  # where the curve crosses the diagonal
    contrast_boost = rng.uniform(0.05, 0.15) * scale

    # Sigmoidal contrast adjustment
    for i in range(256):
        t = i / 255.0
        # Sigmoid centered at midpoint
        adjusted = t + contrast_boost * (t - midpoint / 255.0) * (1 - t) * t * 4
        lut[i] = np.clip(adjusted * 255, 0, 255)

    # Add per-channel micro-variation to the LUT (breaks perfectly equal RGB curves)
    result = arr.copy()
    for c in range(3):
        channel_lut = lut + rng.normal(0, scale * 1.5, 256).astype(np.float32)
        channel_lut = np.clip(channel_lut, 0, 255)
        arr_u8_c = np.clip(arr[:, :, c], 0, 255).astype(np.uint8)
        result[:, :, c] = channel_lut[arr_u8_c]

    return result


# ---------------------------------------------------------------------------
# Step 8 – Hand dithering
# ---------------------------------------------------------------------------

BAYER_4x4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def _hand_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Apply a slightly randomized Bayer dither.
    The randomization breaks the perfectly periodic pattern
    that pure ordered dithering would leave (another AI signal).
    """
    h, w = arr.shape[:2]

    dither_strength = scale * 6.0

    bayer = BAYER_4x4.copy()
    jitter = rng.uniform(-0.08, 0.08, size=bayer.shape).astype(np.float32)
    bayer = np.clip(bayer + jitter, 0.0, 1.0)

    bayer_tiled = np.tile(bayer, (h // 4 + 1, w // 4 + 1))[:h, :w]
    dither_map = (bayer_tiled - 0.5) * dither_strength

    result = arr.copy()
    for c in range(3):
        result[:, :, c] = arr[:, :, c] + dither_map

    return result


# ---------------------------------------------------------------------------
# Step 9 – JPEG encode/decode cycle
# ---------------------------------------------------------------------------

def _jpeg_cycle(img: Image.Image, scale: float) -> Image.Image:
    """
    THE most effective step for bypassing AI detectors.

    JPEG compression introduces DCT block artifacts (8x8 grid patterns,
    coefficient rounding, chroma subsampling) that all AI detectors have
    learned to associate with camera/scanner origin, not AI generation.

    We use high quality (92-97) to keep visual fidelity while getting the
    statistical fingerprint shift. For pixel art we do a 2x upscale before
    JPEG and 2x downscale after to minimize visible block smearing.

    Scale mapping: gentle=97, medium=94, strong=91
    (lower quality = stronger detector break, but more visible artifacts)
    """
    jpeg_quality = int(97 - scale * 6)  # 97 → 91 across intensity range
    jpeg_quality = max(88, min(97, jpeg_quality))

    # Convert to RGB for JPEG (no alpha support)
    has_alpha = img.mode == "RGBA"
    if has_alpha:
        alpha = img.split()[3]
        img_rgb = img.convert("RGB")
    else:
        img_rgb = img.convert("RGB")
        alpha = None

    orig_w, orig_h = img_rgb.size

    # 2x upscale with nearest-neighbor (preserves pixel art look, gives JPEG
    # block size more room to work without smearing individual pixels)
    upscaled = img_rgb.resize((orig_w * 2, orig_h * 2), Image.NEAREST)

    # JPEG encode at chosen quality
    buf = io.BytesIO()
    upscaled.save(buf, format="JPEG", quality=jpeg_quality, subsampling=1)

    # Second JPEG pass at slightly different quality (compounds the effect)
    buf.seek(0)
    decoded = Image.open(buf).copy()
    buf2 = io.BytesIO()
    decoded.save(buf2, format="JPEG", quality=min(97, jpeg_quality + 3), subsampling=0)

    buf2.seek(0)
    final_upscaled = Image.open(buf2).copy()

    # Downscale back to original size with LANCZOS for anti-aliased edges
    final_rgb = final_upscaled.resize((orig_w, orig_h), Image.LANCZOS)

    if has_alpha and alpha is not None:
        final = final_rgb.convert("RGBA")
        final.putalpha(alpha)
        return final

    return final_rgb
