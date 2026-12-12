"""Binary audio packet parser, sequence validator, and timestamp validator."""

from dataclasses import dataclass
import struct
import numpy as np

HEADER_FORMAT = ">IQI"  # big-endian: uint32 sequence, uint64 timestamp_us, uint32 payload_len
HEADER_SIZE = struct.calcsize(HEADER_FORMAT)  # 16 bytes
EXPECTED_SAMPLES = 512
EXPECTED_PAYLOAD_BYTES = EXPECTED_SAMPLES * 2  # 1024 bytes (PCM16)
EXPECTED_PACKET_BYTES = HEADER_SIZE + EXPECTED_PAYLOAD_BYTES  # 1040 bytes
DEFAULT_MAX_TIMESTAMP_JUMP_US = 5_000_000  # 5 seconds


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
    timestamp_status: str = "ok"  # "ok" | "duplicate" | "backwards" | "large_jump"
    missing_count: int = 0

    @property
    def is_contiguous(self) -> bool:
        return self.status == "ok" and self.timestamp_status == "ok"

    @property
    def requires_recovery(self) -> bool:
        return self.status == "gap" or self.timestamp_status != "ok"


@dataclass
class SequenceValidator:
    """Tracks per-session sequence progression and browser-domain timestamp validity."""

    max_timestamp_jump_us: int = DEFAULT_MAX_TIMESTAMP_JUMP_US
    expected_sequence: int = 0
    last_timestamp_us: int | None = None
    gap_count: int = 0
    duplicate_count: int = 0
    out_of_order_count: int = 0
    non_monotonic_count: int = 0
    timestamp_duplicate_count: int = 0
    timestamp_jump_count: int = 0

    def reset(self) -> None:
        self.expected_sequence = 0
        self.last_timestamp_us = None

    def _classify_timestamp(self, timestamp_us: int) -> str:
        if self.last_timestamp_us is None:
            return "ok"
        if timestamp_us < self.last_timestamp_us:
            self.non_monotonic_count += 1
            return "backwards"
        if timestamp_us == self.last_timestamp_us:
            self.timestamp_duplicate_count += 1
            return "duplicate"
        if (timestamp_us - self.last_timestamp_us) > self.max_timestamp_jump_us:
            self.timestamp_jump_count += 1
            return "large_jump"
        return "ok"

    def validate(self, packet: AudioPacket) -> SequenceCheckResult:
        """Validate sequence progression and timestamp ordering together."""
        ts_status = self._classify_timestamp(packet.timestamp_us)

        if packet.sequence == self.expected_sequence:
            self.expected_sequence += 1
            if ts_status != "backwards":
                self.last_timestamp_us = packet.timestamp_us
            return SequenceCheckResult(status="ok", timestamp_status=ts_status)

        if packet.sequence > self.expected_sequence:
            missing = packet.sequence - self.expected_sequence
            self.gap_count += missing
            self.expected_sequence = packet.sequence + 1
            if ts_status != "backwards":
                self.last_timestamp_us = packet.timestamp_us
            return SequenceCheckResult(
                status="gap",
                timestamp_status=ts_status,
                missing_count=missing,
            )

        if packet.sequence == self.expected_sequence - 1:
            self.duplicate_count += 1
            return SequenceCheckResult(status="duplicate", timestamp_status=ts_status)

        self.out_of_order_count += 1
        return SequenceCheckResult(status="out_of_order", timestamp_status=ts_status)
