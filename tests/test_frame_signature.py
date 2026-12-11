"""Unit tests for perceptual frame signature extraction and similarity metrics."""

from io import BytesIO
import sys
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.video.frame_signature import (
    FrameSignature,
    FrameSignatureError,
    SimilarityThresholds,
    are_similar,
    calculate_mad,
    compute_frame_signature,
    hamming_distance,
)


def _encode(arr: np.ndarray, fmt: str = "JPEG") -> bytes:
    img = Image.fromarray(arr, mode="RGB")
    buf = BytesIO()
    img.save(buf, format=fmt, quality=85)
    return buf.getvalue()


def _gradient_scene(width: int = 160, height: int = 120, shift: int = 0) -> np.ndarray:
    x = np.linspace(0, 200, width, dtype=np.int16)[None, :]
    y = np.linspace(0, 40, height, dtype=np.int16)[:, None]
    gray = np.clip(x + y + shift, 0, 255).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def test_identical_images_jpeg_and_webp() -> None:
    scene = _gradient_scene()
    sig_jpg_1 = compute_frame_signature(_encode(scene, "JPEG"), "image/jpeg")
    sig_jpg_2 = compute_frame_signature(_encode(scene, "JPEG"), "image/jpeg")
    sig_webp = compute_frame_signature(_encode(scene, "WEBP"), "image/webp")

    assert len(sig_jpg_1.grayscale_32x32) == 1024
    assert sig_jpg_1.extraction_ns > 0
    assert hamming_distance(sig_jpg_1.dhash, sig_jpg_2.dhash) == 0
    assert calculate_mad(sig_jpg_1, sig_jpg_2) == 0.0
    assert are_similar(sig_jpg_1, sig_jpg_2) is True

    # JPEG and WebP of the same scene should be perceptually similar.
    assert are_similar(sig_jpg_1, sig_webp) is True


def test_slight_brightness_change_remains_similar() -> None:
    base = _gradient_scene(shift=0)
    brighter = _gradient_scene(shift=4)
    sig_a = compute_frame_signature(_encode(base, "JPEG"), "image/jpeg")
    sig_b = compute_frame_signature(_encode(brighter, "JPEG"), "image/jpeg")

    mad = calculate_mad(sig_a, sig_b)
    assert 0.0 < mad <= 0.025
    assert are_similar(sig_a, sig_b, SimilarityThresholds()) is True


def test_significant_visual_change_and_different_scenes() -> None:
    scene_a = _gradient_scene()
    scene_b = scene_a.copy()
    scene_b[:60, :80] = 255  # Large bright occluder in top-left quadrant

    sig_a = compute_frame_signature(_encode(scene_a, "JPEG"), "image/jpeg")
    sig_b = compute_frame_signature(_encode(scene_b, "JPEG"), "image/jpeg")
    assert are_similar(sig_a, sig_b) is False

    # Completely different scene: checkerboard vs gradient
    yy, xx = np.mgrid[0:120, 0:160]
    checker = (((xx // 16) + (yy // 16)) % 2 * 255).astype(np.uint8)
    checker_rgb = np.stack([checker, checker, checker], axis=-1)
    sig_c = compute_frame_signature(_encode(checker_rgb, "WEBP"), "image/webp")

    assert calculate_mad(sig_a, sig_c) > 0.2
    assert hamming_distance(sig_a.dhash, sig_c.dhash) > 10
    assert are_similar(sig_a, sig_c) is False


def test_corrupted_payload_and_invalid_format_raise() -> None:
    with pytest.raises(FrameSignatureError, match="Empty image payload"):
        compute_frame_signature(b"", "image/jpeg")

    with pytest.raises(FrameSignatureError, match="Unsupported image format"):
        compute_frame_signature(b"\xff\xd8\xff", "image/png")

    with pytest.raises(FrameSignatureError, match="Corrupted or invalid JPEG"):
        compute_frame_signature(b"not-a-valid-jpeg", "image/jpeg")

    with pytest.raises(FrameSignatureError, match="Corrupted or invalid WEBP"):
        compute_frame_signature(b"RIFF\x00\x00\x00\x00WEBPbad", "image/webp")


def test_hamming_distance_and_mad_normalization() -> None:
    assert hamming_distance(0b1010, 0b1100) == 2
    assert hamming_distance(0, (1 << 64) - 1) == 64

    black = FrameSignature(dhash=0, grayscale_32x32=bytes([0] * 1024), extraction_ns=1)
    white = FrameSignature(dhash=0, grayscale_32x32=bytes([255] * 1024), extraction_ns=1)
    mid = FrameSignature(dhash=0, grayscale_32x32=bytes([128] * 1024), extraction_ns=1)

    assert calculate_mad(black, black) == 0.0
    assert calculate_mad(black, white) == pytest.approx(1.0)
    assert calculate_mad(black, mid) == pytest.approx(128 / 255.0)
