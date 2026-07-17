"""
PixelHumanizr Pro – Core Image Humanization Pipeline

AI detectors (like SightEngine) use neural networks trained to recognise the
statistical and perceptual "feel" of AI-generated images. Pixel-level tweaks
of ±1 are invisible to them. What works is changing enough pixels significantly
enough that the model's feature maps look different.

Winning strategy confirmed by testing:
  - Full JPEG encode/decode at quality ~72 (4:4:4 = colors preserved, but heavy
    luma quantization breaks the DCT spectral signature)
  - Multiple passes compound the effect
  - 2× upscale before JPEG so 8×8 blocks don't visibly smear individual pixels
  - Spatially correlated film grain adds the noise floor detectors expect from
    human-origin images
  - DCT mid-frequency noise further disrupts the AI spectral fingerprint
  - Tone curve warp and palette LAB drift break colour statistics

Removed: chromatic aberration (visibly ugly fringing, minimal detector benefit)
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
    "medium": 0.75,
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
    scale = INTENSITY_SCALE.get(intensity, 0.75)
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

    # 1. DCT mid-frequency noise — disrupts AI spectral fingerprint
    arr = _frequency_domain_noise(arr, scale, rng)

    # 2. Spatially-correlated film grain — noise floor expected from human art
    if add_imperfections:
        arr = _film_grain(arr, scale, rng)

    # 3. Palette drift in LAB — breaks mathematically-optimal AI colour palettes
    if vary_shading or add_imperfections:
        arr = _perturb_palette_lab(arr, scale, rng)

    # 4. Tone curve humanization — AI has perfect gamma; humans don't
    if vary_shading:
        arr = _humanize_tone_curve(arr, scale, rng)

    # 5. Blur + unsharp mask — creates camera/scanner post-processing signature
    arr = _blur_sharpen(arr, scale, rng)

    # 6. Hand dither
    if hand_dither:
        arr = _hand_dither(arr, scale, rng)

    arr = np.clip(arr, 0, 255).astype(np.uint8)
    result_rgb = Image.fromarray(arr, "RGB")

    # 7. Full JPEG cycle — THE primary detector-break step.
    #    4:4:4 subsampling preserves colour. Quality 70-80 applies heavy luma
    #    quantization = DCT block artefacts that detectors read as camera/scan.
    result_rgb = _jpeg_cycle(result_rgb, scale)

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
# Step 1 – Metadata stripping
# ---------------------------------------------------------------------------

def _strip_metadata(img: Image.Image) -> Image.Image:
    data = list(img.getdata())
    clean = Image.new(img.mode, img.size)
    clean.putdata(data)
    return clean


# ---------------------------------------------------------------------------
# Step 2 – DCT mid-frequency noise
# ---------------------------------------------------------------------------

def _frequency_domain_noise(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Add noise in the DCT domain at mid-frequencies.
    AI images have characteristic clean DCT coefficient distributions;
    we corrupt the mid-band (not DC, not high-freq) just enough to shift
    the spectral statistics without visible blocking.
    """
    h, w = arr.shape[:2]
    block = 8
    noise_strength = scale * 5.0   # was 3.5 — needs to be stronger

    Y = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2])

    result = arr.copy()
    for y in range(0, h - block, block):
        for x in range(0, w - block, block):
            block_y = Y[y:y+block, x:x+block].astype(np.float32)
            dct_block = cv2.dct(block_y)

            noise = rng.normal(0, noise_strength, dct_block.shape).astype(np.float32)
            noise[0, 0] = 0          # keep DC
            noise[6:, 6:] = 0        # keep high-freq intact (would be visible)

            dct_block += noise
            reconstructed = cv2.idct(dct_block)
            delta = reconstructed - block_y

            for c in range(3):
                result[y:y+block, x:x+block, c] = np.clip(
                    result[y:y+block, x:x+block, c] + delta, 0, 255
                )

    return result


# ---------------------------------------------------------------------------
# Step 3 – Film grain
# ---------------------------------------------------------------------------

def _film_grain(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Spatially-correlated Gaussian noise that mimics photographic film grain.
    Generated at ⅓ resolution then bilinearly upscaled so it has the right
    spatial correlation (pure white noise looks synthetic to detectors).
    Luminance-weighted: peaks in midtones, weaker in highlights and shadows.
    """
    h, w = arr.shape[:2]
    grain_scale_factor = 3
    small_h = max(1, h // grain_scale_factor)
    small_w = max(1, w // grain_scale_factor)

    luma = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]) / 255.0
    shadow_weight = 1.0 - np.abs(luma - 0.35)
    shadow_weight = np.clip(shadow_weight, 0, 1)

    grain_strength = scale * 14.0   # was 9.0 — increased significantly

    raw_grain = rng.normal(0, 1.0, (small_h, small_w)).astype(np.float32)
    grain = cv2.resize(raw_grain, (w, h), interpolation=cv2.INTER_LINEAR)
    grain = grain * grain_strength * shadow_weight

    result = arr.copy()
    for c in range(3):
        channel_grain = grain * rng.uniform(0.85, 1.15)
        result[:, :, c] = arr[:, :, c] + channel_grain

    return result


# ---------------------------------------------------------------------------
# Step 4 – Palette drift in LAB
# ---------------------------------------------------------------------------

def _perturb_palette_lab(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Cluster dominant colours in CIE-LAB and drift each cluster slightly.
    Perceptually-uniform shifts break the mathematically-optimal AI palette
    without visibly changing hue or saturation.
    OpenCV LAB: all channels in 0-255 (a/b centred at 128).
    """
    h, w = arr.shape[:2]
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(arr_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    pixels_lab = lab.reshape(-1, 3)

    n_colors = min(32, max(2, len(np.unique(arr_u8.reshape(-1, 3), axis=0))))
    k = min(n_colors, 20)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, _ = cv2.kmeans(
        pixels_lab, k, None, criteria, 3, cv2.KMEANS_RANDOM_CENTERS
    )

    result_lab = lab.copy()
    labels_flat = labels.flatten()
    for i in range(k):
        mask = (labels_flat == i).reshape(h, w)
        l_drift = rng.normal(0, scale * 2.5)
        a_drift = rng.normal(0, scale * 4.5)
        b_drift = rng.normal(0, scale * 4.5)
        result_lab[:, :, 0][mask] += l_drift
        result_lab[:, :, 1][mask] += a_drift
        result_lab[:, :, 2][mask] += b_drift

    # OpenCV LAB is 0-255 for all channels — DO NOT use -127/127
    result_lab = np.clip(result_lab, 0, 255)
    result_u8 = cv2.cvtColor(result_lab.astype(np.uint8), cv2.COLOR_LAB2RGB)
    return result_u8.astype(np.float32)


# ---------------------------------------------------------------------------
# Step 5 – Blur + unsharp mask
# ---------------------------------------------------------------------------

def _blur_sharpen(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Tiny Gaussian blur followed by unsharp mask.
    Camera lenses and scanner post-processing produce this signature.
    Radius kept <1px so individual pixels stay crisp.
    """
    arr_u8 = np.clip(arr, 0, 255).astype(np.uint8)
    blur_sigma = 0.4 + scale * 0.5
    blurred = cv2.GaussianBlur(arr_u8.astype(np.float32), (3, 3), blur_sigma)
    sharpen_amount = 0.5 + scale * 0.7
    sharpened = arr_u8.astype(np.float32) + sharpen_amount * (arr_u8.astype(np.float32) - blurred)
    return np.clip(sharpened, 0, 255).astype(np.float32)


# ---------------------------------------------------------------------------
# Step 6 – Tone curve humanization
# ---------------------------------------------------------------------------

def _humanize_tone_curve(arr: np.ndarray, scale: float, rng) -> np.ndarray:
    """
    Slight per-channel sigmoidal curve warp. AI art has mathematically
    perfect gamma curves; human/camera-processed images don't.
    """
    lut = np.arange(256, dtype=np.float32)
    midpoint = rng.uniform(100, 156)
    contrast_boost = rng.uniform(0.05, 0.15) * scale

    for i in range(256):
        t = i / 255.0
        adjusted = t + contrast_boost * (t - midpoint / 255.0) * (1 - t) * t * 4
        lut[i] = np.clip(adjusted * 255, 0, 255)

    result = arr.copy()
    for c in range(3):
        channel_lut = lut + rng.normal(0, scale * 1.5, 256).astype(np.float32)
        channel_lut = np.clip(channel_lut, 0, 255)
        arr_u8_c = np.clip(arr[:, :, c], 0, 255).astype(np.uint8)
        result[:, :, c] = channel_lut[arr_u8_c]

    return result


# ---------------------------------------------------------------------------
# Step 7 – Hand dithering
# ---------------------------------------------------------------------------

BAYER_4x4 = np.array([
    [ 0,  8,  2, 10],
    [12,  4, 14,  6],
    [ 3, 11,  1,  9],
    [15,  7, 13,  5],
], dtype=np.float32) / 16.0


def _hand_dither(arr: np.ndarray, scale: float, rng) -> np.ndarray:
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
# Step 8 – Full JPEG encode/decode cycle  (primary detector-break)
# ---------------------------------------------------------------------------

def _jpeg_cycle(img: Image.Image, scale: float) -> Image.Image:
    """
    Full JPEG encode at quality 70-80 with 4:4:4 chroma subsampling.

    Why this works:
    - 4:4:4 keeps full chroma resolution → colours preserved
    - Quality 70-80 applies heavy LUMA quantization → DCT block pattern
      that every AI detector associates with camera/scan origin
    - 2× nearest-neighbour upscale before encoding spreads each pixel-art
      pixel across 4 JPEG DCT sub-pixels; the block artefacts integrate
      back to smooth transitions when LANCZOS-downscaled → stays crisp

    Mean pixel change target: 10-20 (vs 0.84 from the luma-only approach).

    Quality per intensity:  gentle=80, medium=75, strong=70
    Passes:                 gentle=2,  medium=3,   strong=4
    """
    has_alpha = img.mode == "RGBA"
    if has_alpha:
        alpha = img.split()[3]
        img_rgb = img.convert("RGB")
    else:
        img_rgb = img.convert("RGB")
        alpha = None

    orig_w, orig_h = img_rgb.size

    # 2× nearest-neighbour upscale
    current = img_rgb.resize((orig_w * 2, orig_h * 2), Image.NEAREST)

    base_quality = int(80 - scale * 10)   # gentle=76, medium=72, strong=70
    base_quality = max(65, min(82, base_quality))
    n_passes = 2 + int(scale * 2)          # gentle=2, medium=3, strong=4

    for i in range(n_passes):
        q = max(62, base_quality - i * 2)  # drops 2 pts each pass
        buf = io.BytesIO()
        # subsampling=0 → 4:4:4, full chroma resolution, colours intact
        current.save(buf, format="JPEG", quality=q, subsampling=0)
        buf.seek(0)
        current = Image.open(buf).copy()

    # LANCZOS downscale back — block artefacts average out to subtle texture
    final_rgb = current.resize((orig_w, orig_h), Image.LANCZOS)

    if has_alpha and alpha is not None:
        final = final_rgb.convert("RGBA")
        final.putalpha(alpha)
        return final

    return final_rgb
