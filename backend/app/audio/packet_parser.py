"""Binary audio packet parser and sequence/timestamp validator."""

from dataclasses import dataclass
import struct
import numpy as np

HEADER_FORMAT = ">IQI"  # big-endian: uint32 sequence, uint64 timestamp_us, uint32 payload_len
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 16 bytes
EXPECTED_SAMPLES = 512
EXPECTED_PAYLOAD_BYTES = EXPECTED_SAMPLES * 2  # 1024 bytes (PCM16)
EXPECTED_PACKET_BYTES = HEADER_SIZE + EXPECTED_PAYLOAD_BYTES  # 1040 bytes


class AudioPacketError(ValueError):
    """Raised when an incoming binary audio packet fails validation."""


@dataclass(frozen=True, slots=True)
class AudioPacket:
    sequence: int
    timestamp_us: int
    pcm_bytes: bytes
    samples_int16: np.ndarray
    samples_float32: np.ndarray


def parse_audio_packet(packet: bytes) -> AudioPacket:
    """Parse and validate a 1040-byte binary audio packet (pcm_s16le)."""
    if len(packet) < HEADER_SIZE:
        raise AudioPacketError(
            f"Incomplete audio packet header: expected {HEADER_SIZE} bytes, got {len(packet)}"
        )

    sequence, timestamp_us, payload_length = struct.unpack(
        HEADER_FORMAT, packet[:HEADER_SIZE]
    )

    if payload_length != EXPECTED_PAYLOAD_BYTES:
        raise AudioPacketError(
            f"Unexpected PCM payload length: expected {EXPECTED_PAYLOAD_BYTES}, got {payload_length}"
        )

    pcm_bytes = packet[HEADER_SIZE:]
    if len(pcm_bytes) != payload_length:
        raise AudioPacketError(
            f"Payload length mismatch: header={payload_length}, actual={len(pcm_bytes)}"
        )

    samples_int16 = np.frombuffer(pcm_bytes, dtype="<i2")
    samples_float32 = samples_int16.astype(np.float32) / 32768.0

    return AudioPacket(
        sequence=sequence,
        timestamp_us=timestamp_us,
        pcm_bytes=pcm_bytes,
        samples_int16=samples_int16,
        samples_float32=samples_float32,
    )


@dataclass(frozen=True, slots=True)
class SequenceCheckResult:
    status: str  # "ok" | "gap" | "duplicate" | "out_of_order"
    missing_count: int = 0
    non_monotonic_timestamp: bool = False

    @property
    def is_contiguous(self) -> bool:
        return self.status == "ok"


@dataclass
class SequenceValidator:
    """Tracks per-session sequence progression and timestamp monotonicity."""

    expected_sequence: int = 0
    last_timestamp_us: int | None = None
    gap_count: int = 0
    duplicate_count: int = 0
    out_of_order_count: int = 0
    non_monotonic_count: int = 0

    def reset(self) -> None:
        self.expected_sequence = 0
        self.last_timestamp_us = None

    def validate(self, packet: AudioPacket) -> SequenceCheckResult:
        """Classify packet sequence as ok, gap, duplicate, or out_of_order."""
        non_mono = False
        if (
            self.last_timestamp_us is not None
            and packet.timestamp_us < self.last_timestamp_us
        ):
            self.non_monotonic_count += 1
            non_mono = True

        if packet.sequence == self.expected_sequence:
            self.expected_sequence += 1
            self.last_timestamp_us = packet.timestamp_us
            return SequenceCheckResult(status="ok", non_monotonic_timestamp=non_mono)

        if packet.sequence > self.expected_sequence:
            missing = packet.sequence - self.expected_sequence
            self.gap_count += missing
            self.expected_sequence = packet.sequence + 1
            self.last_timestamp_us = packet.timestamp_us
            return SequenceCheckResult(
                status="gap",
                missing_count=missing,
                non_monotonic_timestamp=non_mono,
            )

        if packet.sequence == self.expected_sequence - 1:
            self.duplicate_count += 1
            return SequenceCheckResult(
                status="duplicate", non_monotonic_timestamp=non_mono
            )

        self.out_of_order_count += 1
        return SequenceCheckResult(
            status="out_of_order", non_monotonic_timestamp=non_mono
        )
