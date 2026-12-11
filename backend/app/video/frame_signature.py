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


@dataclass(frozen=True, slots=True)
class FrameSignature:
    """Compact immutable perceptual signature for a single decoded video frame."""

    dhash: int
    grayscale_32x32: bytes  # 1024 uint8 grayscale pixels (32x32)
    extraction_ns: int


def _compute_dhash64(gray_32x32: Image.Image) -> int:
    small = gray_32x32.resize((DHASH_WIDTH, DHASH_HEIGHT), Image.Resampling.BILINEAR)
    arr = np.asarray(small, dtype=np.uint8)
    diff = arr[:, 1:] > arr[:, :-1]
    return int.from_bytes(np.packbits(diff.reshape(-1)).tobytes(), "big")


def compute_frame_signature(payload: bytes, image_format: str) -> FrameSignature:
    """Decode JPEG/WebP payload, downsample to 32x32 grayscale, and compute 64-bit dHash."""
    if not payload:
        raise FrameSignatureError("Empty image payload")

    pil_format = SUPPORTED_FORMATS.get(image_format.strip().lower())
    if pil_format is None:
        raise FrameSignatureError(f"Unsupported image format: {image_format!r}")

    t0 = time.perf_counter_ns()
    try:
        with Image.open(BytesIO(payload), formats=[pil_format]) as img:
            if pil_format == "JPEG":
                img.draft("L", (SIGNATURE_SIZE, SIGNATURE_SIZE))
            gray_32 = img.convert("L").resize(
                (SIGNATURE_SIZE, SIGNATURE_SIZE), Image.Resampling.BILINEAR
            )
            gray_bytes = gray_32.tobytes()
            dhash = _compute_dhash64(gray_32)
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as exc:
        raise FrameSignatureError(f"Corrupted or invalid {pil_format} payload: {exc}") from exc
    t1 = time.perf_counter_ns()

    return FrameSignature(
        dhash=dhash,
        grayscale_32x32=gray_bytes,
        extraction_ns=t1 - t0,
    )


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return Hamming distance between two 64-bit dHash integers."""
    if hash_a < 0 or hash_b < 0:
        raise ValueError("Hashes must be non-negative integers")
    return (hash_a ^ hash_b).bit_count()


def calculate_mad(signature_a: FrameSignature, signature_b: FrameSignature) -> float:
    """Return normalized Mean Absolute Difference in [0.0, 1.0]."""
    arr_a = np.frombuffer(signature_a.grayscale_32x32, dtype=np.uint8).astype(np.int16)
    arr_b = np.frombuffer(signature_b.grayscale_32x32, dtype=np.uint8).astype(np.int16)
    if arr_a.shape != arr_b.shape or arr_a.size == 0:
        raise ValueError("Incompatible signature grayscale buffer sizes")
    return float(np.mean(np.abs(arr_a - arr_b)) / 255.0)


def are_similar(
    signature_a: FrameSignature,
    signature_b: FrameSignature,
    thresholds: SimilarityThresholds | None = None,
) -> bool:
    """Return True if both dHash Hamming distance and normalized MAD are within thresholds."""
    cfg = thresholds or SimilarityThresholds()
    return (
        hamming_distance(signature_a.dhash, signature_b.dhash) <= cfg.max_dhash_distance
        and calculate_mad(signature_a, signature_b) <= cfg.max_mad
    )
