"""Unit tests for binary audio packet parsing and validation."""

import struct
import sys
from pathlib import Path
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.packet_parser import (
    AudioPacketError,
    EXPECTED_PACKET_BYTES,
    EXPECTED_PAYLOAD_BYTES,
    EXPECTED_SAMPLES,
    SequenceValidator,
    parse_audio_packet,
)


def _build_packet(sequence: int, timestamp_us: int, samples: np.ndarray) -> bytes:
    pcm = samples.astype("<i2").tobytes()
    header = struct.pack(">IQI", sequence, timestamp_us, len(pcm))
    return header + pcm


def test_parse_valid_audio_packet() -> None:
    samples = np.arange(-256, 256, dtype=np.int16)
    raw = _build_packet(sequence=42, timestamp_us=12_345_678, samples=samples)
    assert len(raw) == EXPECTED_PACKET_BYTES

    parsed = parse_audio_packet(raw)
    assert parsed.sequence == 42
    assert parsed.timestamp_us == 12_345_678
    assert len(parsed.pcm_bytes) == EXPECTED_PAYLOAD_BYTES
    assert parsed.samples_int16.shape == (EXPECTED_SAMPLES,)
    assert np.array_equal(parsed.samples_int16, samples)
    assert parsed.samples_float32.dtype == np.float32
    assert np.isclose(parsed.samples_float32[0], -256 / 32768.0)


def test_reject_truncated_header() -> None:
    with pytest.raises(AudioPacketError, match="Incomplete audio packet header"):
        parse_audio_packet(b"\x00" * 10)


def test_reject_unexpected_payload_length_in_header() -> None:
    header = struct.pack(">IQI", 0, 1000, 512)
    with pytest.raises(AudioPacketError, match="Unexpected PCM payload length"):
        parse_audio_packet(header + b"\x00" * 512)


def test_reject_payload_length_mismatch() -> None:
    header = struct.pack(">IQI", 0, 1000, EXPECTED_PAYLOAD_BYTES)
    with pytest.raises(AudioPacketError, match="Payload length mismatch"):
        parse_audio_packet(header + b"\x00" * 500)


def test_sequence_validator_detects_gaps_duplicates_and_out_of_order() -> None:
    samples = np.zeros(EXPECTED_SAMPLES, dtype=np.int16)
    validator = SequenceValidator()

    res0 = validator.validate(parse_audio_packet(_build_packet(0, 1000, samples)))
    assert res0.is_contiguous is True
    assert res0.status == "ok"

    # Duplicate of seq 0
    res_dup = validator.validate(parse_audio_packet(_build_packet(0, 1000, samples)))
    assert res_dup.is_contiguous is False
    assert res_dup.status == "duplicate"
    assert validator.duplicate_count == 1

    # Gap jumping from 1 -> 3 (missing 1, 2) with backwards timestamp
    res_gap = validator.validate(parse_audio_packet(_build_packet(3, 500, samples)))
    assert res_gap.is_contiguous is False
    assert res_gap.status == "gap"
    assert res_gap.missing_count == 2
    assert res_gap.timestamp_status == "backwards"
    assert validator.gap_count == 2
    assert validator.non_monotonic_count == 1

    # Out-of-order older sequence (1 < expected 4)
    res_ooo = validator.validate(parse_audio_packet(_build_packet(1, 2000, samples)))
    assert res_ooo.status == "out_of_order"
    assert validator.out_of_order_count == 1


def test_timestamp_validation_duplicate_backwards_jump_and_recovery() -> None:
    samples = np.zeros(EXPECTED_SAMPLES, dtype=np.int16)
    validator = SequenceValidator(max_timestamp_jump_us=1_000_000)

    assert validator.validate(parse_audio_packet(_build_packet(0, 100_000, samples))).is_contiguous

    # Duplicate timestamp with valid sequence
    dup_ts = validator.validate(parse_audio_packet(_build_packet(1, 100_000, samples)))
    assert dup_ts.status == "ok"
    assert dup_ts.timestamp_status == "duplicate"
    assert dup_ts.requires_recovery is True

    # Backwards timestamp
    back_ts = validator.validate(parse_audio_packet(_build_packet(2, 90_000, samples)))
    assert back_ts.timestamp_status == "backwards"
    assert back_ts.requires_recovery is True

    # Large timestamp jump
    jump_ts = validator.validate(parse_audio_packet(_build_packet(3, 5_000_000, samples)))
    assert jump_ts.timestamp_status == "large_jump"
    assert jump_ts.requires_recovery is True

    # Recovery with normal 32 ms progression
    rec = validator.validate(parse_audio_packet(_build_packet(4, 5_032_000, samples)))
    assert rec.is_contiguous is True
    assert rec.requires_recovery is False
