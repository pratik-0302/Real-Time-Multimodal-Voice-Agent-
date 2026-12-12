"""CPU-friendly perceptual frame signature (32x32 grayscale + 64-bit dHash + MAD)."""

from dataclasses import dataclass
from io import BytesIO
import time
import numpy as np
from PIL import Image, UnidentifiedImageError

SIGNATURE_SIZE = 32
DHASH_WIDTH = 9
DHASH_HEIGHT = 8

SUPPORTED_FORMATS = {
    "image/jpeg": "JPEG",
    "jpeg": "JPEG",
    "jpg": "JPEG",
    "image/webp": "WEBP",
    "webp": "WEBP",
}


class FrameSignatureError(ValueError):
    """Raised when a video frame payload or format cannot be decoded."""


@dataclass(frozen=True, slots=True)
class SimilarityThresholds:
    max_dhash_distance: int = 4
    max_mad: float = 0.025
    max_channel_mad: float = 0.04


@dataclass(frozen=True, slots=True)
class FrameSignature:
    """Compact immutable perceptual signature for a single decoded video frame."""

    dhash: int
    grayscale_32x32: bytes  # 1024 uint8 grayscale pixels (32x32)
    extraction_ns: int
    rgb_32x32: bytes = b""  # 3072 uint8 RGB pixels (32x32x3)


def _compute_dhash64(gray_32x32: Image.Image) -> int:
    small = gray_32x32.resize((DHASH_WIDTH, DHASH_HEIGHT), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    diff = arr[:, 1:] > arr[:, :-1]
    return int.from_bytes(np.packbits(diff.reshape(-1)).tobytes(), "big")


def compute_frame_signature(payload: bytes, image_format: str) -> FrameSignature:
    """Decode JPEG/WebP payload, downsample to 32x32 RGB+grayscale, and compute 64-bit dHash."""
    if not payload:
        raise FrameSignatureError("Empty image payload")

    pil_format = SUPPORTED_FORMATS.get(image_format.strip().lower())
    if pil_format is None:
        raise FrameSignatureError(f"Unsupported image format: {image_format!r}")

    t0 = time.perf_counter_ns()
    try:
        with Image.open(BytesIO(payload), formats=[pil_format]) as img:
            width, height = img.size
            if width <= 0 or height <= 0 or width > 4096 or height > 4096:
                raise FrameSignatureError(
                    f"Decoded image dimensions {width}x{height} exceed allowed bounds (4096x4096)"
                )
            if pil_format == "JPEG":
                img.draft("RGB", (SIGNATURE_SIZE, SIGNATURE_SIZE))
            rgb_32 = img.convert("RGB").resize(
                (SIGNATURE_SIZE, SIGNATURE_SIZE), Image.Resampling.BILINEAR
            )
            rgb_bytes = rgb_32.tobytes()
            gray_32 = rgb_32.convert("L")
            gray_bytes = gray_32.tobytes()
            dhash = _compute_dhash64(gray_32)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise FrameSignatureError(f"Corrupted or invalid {pil_format} payload: {exc}") from exc
    t1 = time.perf_counter_ns()

    return FrameSignature(
        dhash=dhash,
        grayscale_32x32=gray_bytes,
        extraction_ns=t1 - t0,
        rgb_32x32=rgb_bytes,
    )


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two 64-bit dHash integers."""
    if hash_a < 0 or hash_b < 0:
        raise ValueError("Hashes must be non-negative integers")
    return (hash_a ^ hash_b).bit_count()


def calculate_rgb_mad(signature_a: FrameSignature, signature_b: FrameSignature) -> tuple[float, float]:
    """Return (overall_rgb_mad, max_per_channel_mad) in [0.0, 1.0]."""
    if not signature_a.rgb_32x32 or not signature_b.rgb_32x32:
        return 0.0, 0.0
    arr_a = np.frombuffer(signature_a.rgb_32x32, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
    arr_b = np.frombuffer(signature_b.rgb_32x32, dtype=np.uint8).reshape(-1, 3).astype(np.int16)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("Incompatible signature RGB buffer sizes")
    diff = np.abs(arr_a - arr_b)
    overall = float(np.mean(diff) / 255.0)
    per_channel = float(np.max(np.mean(diff, axis=0)) / 255.0)
    return overall, per_channel


def calculate_mad(signature_a: FrameSignature, signature_b: FrameSignature) -> float:
    """Return normalized Mean Absolute Difference in [0.0, 1.0] (color-aware when RGB is present)."""
    arr_a = np.frombuffer(signature_a.grayscale_32x32, dtype=np.uint8).astype(np.int16)
    arr_b = np.frombuffer(signature_b.grayscale_32x32, dtype=np.uint8).astype(np.int16)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("Incompatible signature grayscale buffer sizes")
    gray_mad = float(np.mean(np.abs(arr_a - arr_b)) / 255.0)
    rgb_mad, _ = calculate_rgb_mad(signature_a, signature_b)
    return max(gray_mad, rgb_mad)


def are_similar(
    signature_a: FrameSignature,
    signature_b: FrameSignature,
    thresholds: SimilarityThresholds | None = None,
) -> bool:
    """Return True if dHash, overall MAD, and per-channel RGB MAD are all within thresholds."""
    cfg = thresholds or SimilarityThresholds()
    if hamming_distance(signature_a.dhash, signature_b.dhash) > cfg.max_dhash_distance:
        return False
    if calculate_mad(signature_a, signature_b) > cfg.max_mad:
        return False
    _, max_ch_mad = calculate_rgb_mad(signature_a, signature_b)
    return max_ch_mad <= cfg.max_channel_mad
