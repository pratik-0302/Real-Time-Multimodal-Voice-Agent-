"""Versioned 46-byte binary audio framing for server-to-client TTS streaming."""

from dataclasses import dataclass
import struct
import uuid

from app.inference.config import SUPPORTED_AUDIO_ENCODINGS
from app.inference.tts import TTSValidationError, validate_tts_audio_params

AUDIO_FRAME_MAGIC = b"VA"
AUDIO_FRAME_VERSION = 1
AUDIO_FRAME_HEADER_FORMAT = ">2sBBI16sIQIBBI"
AUDIO_FRAME_HEADER_SIZE = struct.calcsize(AUDIO_FRAME_HEADER_FORMAT)  # 46 bytes
AUDIO_FLAG_FINAL = 0x01
DEFAULT_MAX_TTS_BINARY_PAYLOAD_BYTES = 256 * 1024

ENCODING_TO_CODE: dict[str, int] = {"pcm_s16le": 1, "pcm_f32le": 2}
CODE_TO_ENCODING: dict[int, str] = {1: "pcm_s16le", 2: "pcm_f32le"}


class BinaryAudioFrameError(ValueError):
    """Raised when a serialized binary TTS audio frame fails validation."""


@dataclass(frozen=True, slots=True)
class BinaryAudioFrame:
    """Decoded 46-byte header + audio payload for one TTS chunk or EOS marker."""

    turn_seq: int
    request_id: uuid.UUID
    chunk_seq: int
    timestamp_us: int
    sample_rate: int
    channels: int
    encoding: str
    is_final: bool
    payload: bytes


def estimate_chunk_duration_ms(
    payload_len: int, sample_rate: int, channels: int, encoding: str
) -> float:
    """Estimate PCM audio duration in milliseconds from byte length."""
    if payload_len <= 0 or sample_rate <= 0 or channels <= 0:
        return 0.0
    bytes_per_sample = 2 if encoding == "pcm_s16le" else 4
    frames = payload_len / (bytes_per_sample * channels)
    return (frames / sample_rate) * 1000.0


def serialize_tts_audio_frame(
    frame: BinaryAudioFrame,
    max_payload_bytes: int = DEFAULT_MAX_TTS_BINARY_PAYLOAD_BYTES,
) -> bytes:
    """Validate and serialize a BinaryAudioFrame into the 46-byte header + payload format."""
    if frame.turn_seq < 0 or frame.turn_seq > 0xFFFFFFFF:
        raise BinaryAudioFrameError(f"turn_seq out of uint32 range: {frame.turn_seq}")
    if frame.chunk_seq < 0 or frame.chunk_seq > 0xFFFFFFFF:
        raise BinaryAudioFrameError(f"chunk_seq out of uint32 range: {frame.chunk_seq}")
    if frame.encoding not in SUPPORTED_AUDIO_ENCODINGS:
        raise BinaryAudioFrameError(f"Unsupported audio encoding: {frame.encoding!r}")
    try:
        validate_tts_audio_params(frame.sample_rate, frame.channels, frame.encoding)
    except TTSValidationError as exc:
        raise BinaryAudioFrameError(str(exc)) from exc

    payload_len = len(frame.payload)
    if frame.is_final:
        if payload_len != 0:
            raise BinaryAudioFrameError(
                f"Final audio marker must have payload_len=0 (got {payload_len})"
            )
    else:
        if payload_len == 0:
            raise BinaryAudioFrameError("Non-final audio frame must have non-empty payload")
        if payload_len > max_payload_bytes:
            raise BinaryAudioFrameError(
                f"Audio payload ({payload_len} bytes) exceeds max ({max_payload_bytes} bytes)"
            )
        bytes_per_sample = 2 if frame.encoding == "pcm_s16le" else 4
        align = bytes_per_sample * frame.channels
        if payload_len % align != 0:
            raise BinaryAudioFrameError(
                f"Audio payload ({payload_len} bytes) is not aligned to {align}-byte {frame.encoding} frames"
            )

    flags = AUDIO_FLAG_FINAL if frame.is_final else 0
    header = struct.pack(
        AUDIO_FRAME_HEADER_FORMAT,
        AUDIO_FRAME_MAGIC,
        AUDIO_FRAME_VERSION,
        flags,
        frame.turn_seq,
        frame.request_id.bytes,
        frame.chunk_seq,
        frame.timestamp_us,
        frame.sample_rate,
        frame.channels,
        ENCODING_TO_CODE[frame.encoding],
        payload_len,
    )
    return header + frame.payload


def parse_tts_audio_frame(
    raw: bytes,
    max_payload_bytes: int = DEFAULT_MAX_TTS_BINARY_PAYLOAD_BYTES,
) -> BinaryAudioFrame:
    """Parse and strictly validate a 46-byte header + payload binary audio frame."""
    if len(raw) < AUDIO_FRAME_HEADER_SIZE:
        raise BinaryAudioFrameError(
            f"Binary audio frame too short: {len(raw)} bytes (expected >= {AUDIO_FRAME_HEADER_SIZE})"
        )

    (
        magic,
        version,
        flags,
        turn_seq,
        request_bytes,
        chunk_seq,
        timestamp_us,
        sample_rate,
        channels,
        encoding_code,
        payload_len,
    ) = struct.unpack(AUDIO_FRAME_HEADER_FORMAT, raw[:AUDIO_FRAME_HEADER_SIZE])

    if magic != AUDIO_FRAME_MAGIC:
        raise BinaryAudioFrameError(f"Invalid binary audio magic: {magic!r}")
    if version != AUDIO_FRAME_VERSION:
        raise BinaryAudioFrameError(f"Unsupported binary audio protocol version: {version}")

    encoding = CODE_TO_ENCODING.get(encoding_code)
    if encoding is None:
        raise BinaryAudioFrameError(f"Unsupported binary audio encoding_code: {encoding_code}")

    try:
        validate_tts_audio_params(sample_rate, channels, encoding)
    except TTSValidationError as exc:
        raise BinaryAudioFrameError(str(exc)) from exc

    actual_payload = raw[AUDIO_FRAME_HEADER_SIZE:]
    if payload_len != len(actual_payload):
        raise BinaryAudioFrameError(
            f"Binary audio payload_len mismatch: header={payload_len}, actual={len(actual_payload)}"
        )

    is_final = bool(flags & AUDIO_FLAG_FINAL)
    if is_final:
        if payload_len != 0:
            raise BinaryAudioFrameError(
                f"Final audio marker must have payload_len=0 (got {payload_len})"
            )
    else:
        if payload_len == 0:
            raise BinaryAudioFrameError("Non-final audio frame must have non-empty payload")
        if payload_len > max_payload_bytes:
            raise BinaryAudioFrameError(
                f"Audio payload ({payload_len} bytes) exceeds max ({max_payload_bytes} bytes)"
            )
        bytes_per_sample = 2 if encoding == "pcm_s16le" else 4
        align = bytes_per_sample * channels
        if payload_len % align != 0:
            raise BinaryAudioFrameError(
                f"Audio payload ({payload_len} bytes) is not aligned to {align}-byte {encoding} frames"
            )

    return BinaryAudioFrame(
        turn_seq=turn_seq,
        request_id=uuid.UUID(bytes=request_bytes),
        chunk_seq=chunk_seq,
        timestamp_us=timestamp_us,
        sample_rate=sample_rate,
        channels=channels,
        encoding=encoding,
        is_final=is_final,
        payload=actual_payload,
    )
