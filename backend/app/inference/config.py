"""Provider configuration and environment-variable validation for Phase 3."""

from dataclasses import dataclass, field
import math
import os
from typing import Literal

VLMProviderMode = Literal["mock", "gemini"]
TTSProviderMode = Literal["mock", "elevenlabs"]

SUPPORTED_SAMPLE_RATES: frozenset[int] = frozenset(
    {16000, 22050, 24000, 44100, 48000}
)
SUPPORTED_CHANNELS: frozenset[int] = frozenset({1, 2})
SUPPORTED_AUDIO_ENCODINGS: frozenset[str] = frozenset({"pcm_s16le", "pcm_f32le"})

ELEVENLABS_PCM_FORMATS: dict[str, tuple[int, int, str]] = {
    "pcm_16000": (16000, 1, "pcm_s16le"),
    "pcm_22050": (22050, 1, "pcm_s16le"),
    "pcm_24000": (24000, 1, "pcm_s16le"),
    "pcm_44100": (44100, 1, "pcm_s16le"),
}

DEFAULT_BINARY_AUDIO_MAX_CHUNKS = 64
DEFAULT_BINARY_AUDIO_MAX_BYTES = 512 * 1024
DEFAULT_BINARY_AUDIO_MAX_DURATION_MS = 8000
DEFAULT_AUDIO_BACKPRESSURE_TIMEOUT_S = 0.5


class ProviderConfigError(ValueError):
    """Raised when provider environment configuration is invalid or incomplete."""


@dataclass(frozen=True)
class InferenceLimitsConfig:
    """Bounded payload, request, and queue backpressure limits."""

    max_vlm_audio_bytes: int = 2 * 1024 * 1024
    max_vlm_image_bytes: int = 1 * 1024 * 1024
    max_vlm_total_raw_bytes: int = 6 * 1024 * 1024
    max_vlm_serialized_request_bytes: int = 12 * 1024 * 1024
    max_tts_binary_payload_bytes: int = 256 * 1024
    binary_audio_max_chunks: int = DEFAULT_BINARY_AUDIO_MAX_CHUNKS
    binary_audio_max_bytes: int = DEFAULT_BINARY_AUDIO_MAX_BYTES
    binary_audio_max_duration_ms: int = DEFAULT_BINARY_AUDIO_MAX_DURATION_MS
    audio_backpressure_timeout_s: float = DEFAULT_AUDIO_BACKPRESSURE_TIMEOUT_S

    def __post_init__(self) -> None:
        if self.max_vlm_audio_bytes <= 0:
            raise ProviderConfigError("max_vlm_audio_bytes must be positive")
        if self.max_vlm_image_bytes <= 0:
            raise ProviderConfigError("max_vlm_image_bytes must be positive")
        if self.max_vlm_total_raw_bytes < self.max_vlm_audio_bytes:
            raise ProviderConfigError(
                "max_vlm_total_raw_bytes must be >= max_vlm_audio_bytes"
            )
        if self.max_vlm_serialized_request_bytes < self.max_vlm_total_raw_bytes:
            raise ProviderConfigError(
                "max_vlm_serialized_request_bytes must be >= max_vlm_total_raw_bytes"
            )
        if self.binary_audio_max_chunks <= 0:
            raise ProviderConfigError("binary_audio_max_chunks must be positive")
        if self.binary_audio_max_bytes <= 0:
            raise ProviderConfigError("binary_audio_max_bytes must be positive")
        if self.binary_audio_max_duration_ms <= 0:
            raise ProviderConfigError("binary_audio_max_duration_ms must be positive")
        if not math.isfinite(self.audio_backpressure_timeout_s) or self.audio_backpressure_timeout_s <= 0:
            raise ProviderConfigError("audio_backpressure_timeout_s must be finite and positive")


@dataclass(frozen=True)
class VLMConfig:
    """Configuration for the VLM provider."""

    provider: VLMProviderMode = "mock"
    gemini_api_key: str = field(default="", repr=False)
    gemini_model: str = "gemini-3.5-flash-lite"
    timeout_s: float = 15.0
    system_prompt: str = (
        "You are a concise, helpful real-time multimodal voice assistant. "
        "Respond naturally to the user's spoken request using the attached camera frames when relevant."
    )

    def __post_init__(self) -> None:
        if self.provider not in ("mock", "gemini"):
            raise ProviderConfigError(f"Unsupported VLM_PROVIDER: {self.provider!r}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ProviderConfigError("GEMINI_TIMEOUT_S must be finite and positive")
        if not self.gemini_model.strip():
            raise ProviderConfigError("GEMINI_MODEL must not be empty")
        if self.provider == "gemini" and not self.gemini_api_key.strip():
            raise ProviderConfigError(
                "GEMINI_API_KEY is required when VLM_PROVIDER='gemini'"
            )

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "gemini_model": self.gemini_model,
            "timeout_s": self.timeout_s,
            "has_api_key": bool(self.gemini_api_key.strip()),
        }


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for the streaming TTS provider."""

    provider: TTSProviderMode = "mock"
    elevenlabs_api_key: str = field(default="", repr=False)
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_flash_v2_5"
    elevenlabs_output_format: str = "pcm_24000"
    stability: float = 0.5
    similarity_boost: float = 0.8
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if self.provider not in ("mock", "elevenlabs"):
            raise ProviderConfigError(f"Unsupported TTS_PROVIDER: {self.provider!r}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ProviderConfigError("TTS_TIMEOUT_S must be finite and positive")
        if not self.elevenlabs_voice_id.strip():
            raise ProviderConfigError("ELEVENLABS_VOICE_ID must not be empty")
        if not self.elevenlabs_model_id.strip():
            raise ProviderConfigError("ELEVENLABS_MODEL_ID must not be empty")
        if self.elevenlabs_output_format not in ELEVENLABS_PCM_FORMATS:
            raise ProviderConfigError(
                f"Unsupported ELEVENLABS_OUTPUT_FORMAT: {self.elevenlabs_output_format!r}. "
                f"Supported PCM formats: {sorted(ELEVENLABS_PCM_FORMATS)}"
            )
        if not math.isfinite(self.stability) or not (0.0 <= self.stability <= 1.0):
            raise ProviderConfigError("stability must be finite and between 0.0 and 1.0")
        if not math.isfinite(self.similarity_boost) or not (0.0 <= self.similarity_boost <= 1.0):
            raise ProviderConfigError("similarity_boost must be finite and between 0.0 and 1.0")
        if self.provider == "elevenlabs" and not self.elevenlabs_api_key.strip():
            raise ProviderConfigError(
                "ELEVENLABS_API_KEY is required when TTS_PROVIDER='elevenlabs'"
            )

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "elevenlabs_voice_id": self.elevenlabs_voice_id,
            "elevenlabs_model_id": self.elevenlabs_model_id,
            "elevenlabs_output_format": self.elevenlabs_output_format,
            "timeout_s": self.timeout_s,
            "has_api_key": bool(self.elevenlabs_api_key.strip()),
        }


@dataclass(frozen=True)
class InferenceConfig:
    """Top-level Phase 3 provider and limit configuration."""

    vlm: VLMConfig = field(default_factory=VLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    limits: InferenceLimitsConfig = field(default_factory=InferenceLimitsConfig)

    @classmethod
    def from_env(cls) -> "InferenceConfig":
        raw_vlm = os.getenv("VLM_PROVIDER", "mock").strip().lower()
        raw_tts = os.getenv("TTS_PROVIDER", "mock").strip().lower()
        try:
            vlm_timeout = float(os.getenv("GEMINI_TIMEOUT_S", "15.0"))
            tts_timeout = float(os.getenv("TTS_TIMEOUT_S", "15.0"))
            backpressure_timeout = float(
                os.getenv(
                    "AUDIO_BACKPRESSURE_TIMEOUT_S",
                    str(DEFAULT_AUDIO_BACKPRESSURE_TIMEOUT_S),
                )
            )
            max_chunks = int(
                os.getenv(
                    "BINARY_AUDIO_MAX_CHUNKS",
                    str(DEFAULT_BINARY_AUDIO_MAX_CHUNKS),
                )
            )
            max_bytes = int(
                os.getenv(
                    "BINARY_AUDIO_MAX_BYTES",
                    str(DEFAULT_BINARY_AUDIO_MAX_BYTES),
                )
            )
            max_dur_ms = int(
                os.getenv(
                    "BINARY_AUDIO_MAX_DURATION_MS",
                    str(DEFAULT_BINARY_AUDIO_MAX_DURATION_MS),
                )
            )
        except ValueError as exc:
            raise ProviderConfigError(f"Invalid numeric inference env var: {exc}") from exc

        vlm_cfg = VLMConfig(
            provider=raw_vlm,  # type: ignore[arg-type]
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            timeout_s=vlm_timeout,
        )
        tts_cfg = TTSConfig(
            provider=raw_tts,  # type: ignore[arg-type]
            elevenlabs_api_key=os.getenv("ELEVENLABS_API_KEY", ""),
            elevenlabs_voice_id=os.getenv(
                "ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM"
            ).strip(),
            elevenlabs_model_id=os.getenv(
                "ELEVENLABS_MODEL_ID", "eleven_flash_v2_5"
            ).strip(),
            elevenlabs_output_format=os.getenv(
                "ELEVENLABS_OUTPUT_FORMAT", "pcm_24000"
            ).strip(),
            timeout_s=tts_timeout,
        )
        limits_cfg = InferenceLimitsConfig(
            binary_audio_max_chunks=max_chunks,
            binary_audio_max_bytes=max_bytes,
            binary_audio_max_duration_ms=max_dur_ms,
            audio_backpressure_timeout_s=backpressure_timeout,
        )
        return cls(vlm=vlm_cfg, tts=tts_cfg, limits=limits_cfg)

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "vlm": self.vlm.to_safe_dict(),
            "tts": self.tts.to_safe_dict(),
            "audio_backpressure_timeout_s": self.limits.audio_backpressure_timeout_s,
            "binary_audio_max_chunks": self.limits.binary_audio_max_chunks,
            "binary_audio_max_bytes": self.limits.binary_audio_max_bytes,
            "binary_audio_max_duration_ms": self.limits.binary_audio_max_duration_ms,
        }
