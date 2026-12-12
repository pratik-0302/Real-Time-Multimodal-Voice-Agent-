"""Provider configuration and environment-variable validation for Phase 3."""

from dataclasses import dataclass, field
import math
import os
from urllib.parse import urlparse
from typing import Literal

VLMProviderMode = Literal["mock", "gemini", "gemini_persistent", "zai"]
TTSProviderMode = Literal["mock", "elevenlabs", "gemini", "piper"]
PipelineMode = Literal["multimodal", "text_first"]
ASRProviderMode = Literal["mock", "gemini", "moonshine", "groq_whisper"]
TextLLMProviderMode = Literal["mock", "gemini", "openai_compatible"]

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


def _parse_bool_env(name: str, default: str) -> bool:
    raw = os.getenv(name, default).strip().lower()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ProviderConfigError(f"Invalid boolean value for {name}: {raw!r}")


def _validate_http_url(url: str, name: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ProviderConfigError(
            f"{name} must be a valid http:// or https:// URL"
        )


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
        if self.max_tts_binary_payload_bytes <= 0:
            raise ProviderConfigError("max_tts_binary_payload_bytes must be positive")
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
    zai_api_key: str = field(default="", repr=False)
    zai_model: str = "glm-4.6v-flash"
    zai_base_url: str = "https://api.z.ai/api/paas/v4"
    zai_timeout_s: float = 15.0
    zai_max_retries: int = 2
    system_prompt: str = (
        "You are a concise, helpful real-time multimodal voice assistant. "
        "Respond naturally to the user's spoken request using the attached camera frames when relevant."
    )

    def __post_init__(self) -> None:
        if self.provider not in ("mock", "gemini", "gemini_persistent", "zai"):
            raise ProviderConfigError(f"Unsupported VLM_PROVIDER: {self.provider!r}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ProviderConfigError("GEMINI_TIMEOUT_S must be finite and positive")
        if not self.gemini_model.strip():
            raise ProviderConfigError("GEMINI_MODEL must not be empty")
        if self.provider in ("gemini", "gemini_persistent") and not self.gemini_api_key.strip():
            raise ProviderConfigError(
                "GEMINI_API_KEY is required when VLM_PROVIDER='gemini'"
            )
        if not math.isfinite(self.zai_timeout_s) or self.zai_timeout_s <= 0:
            raise ProviderConfigError("ZAI_VLM_TIMEOUT_SECONDS must be finite and positive")
        if self.zai_max_retries < 0 or self.zai_max_retries > 5:
            raise ProviderConfigError("ZAI_VLM_MAX_RETRIES must be between 0 and 5")
        if self.provider == "zai":
            if not self.zai_api_key.strip():
                raise ProviderConfigError(
                    "ZAI_API_KEY is required when VLM_PROVIDER='zai'"
                )
            if not self.zai_model.strip():
                raise ProviderConfigError("ZAI_VLM_MODEL must not be empty")
            if not self.zai_base_url.strip().startswith(("http://", "https://")):
                raise ProviderConfigError("ZAI_BASE_URL must start with http:// or https://")

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "gemini_model": self.gemini_model,
            "timeout_s": self.timeout_s,
            "has_api_key": bool(self.gemini_api_key.strip()),
            "zai_model": self.zai_model,
            "zai_base_url": self.zai_base_url,
            "zai_timeout_s": self.zai_timeout_s,
            "has_zai_api_key": bool(self.zai_api_key.strip()),
        }


@dataclass(frozen=True)
class TTSConfig:
    """Configuration for the streaming TTS provider."""

    provider: TTSProviderMode = "mock"
    elevenlabs_api_key: str = field(default="", repr=False)
    elevenlabs_voice_id: str = "21m00Tcm4TlvDq8ikWAM"
    elevenlabs_model_id: str = "eleven_flash_v2_5"
    elevenlabs_output_format: str = "pcm_24000"
    gemini_api_key: str = field(default="", repr=False)
    gemini_tts_model: str = "gemini-3.8-flash-lite-tts"
    gemini_voice_name: str = "Kore"
    piper_model_path: str = "models/piper/en_US-ljspeech-medium.onnx"
    piper_config_path: str = ""
    piper_chunk_bytes: int = 8192
    stability: float = 0.5
    similarity_boost: float = 0.8
    timeout_s: float = 15.0

    def __post_init__(self) -> None:
        if self.provider not in ("mock", "elevenlabs", "gemini", "piper"):
            raise ProviderConfigError(f"Unsupported TTS_PROVIDER: {self.provider!r}")
        if not math.isfinite(self.timeout_s) or self.timeout_s <= 0:
            raise ProviderConfigError("TTS_TIMEOUT_S must be finite and positive")
        if not self.elevenlabs_voice_id.strip():
            raise ProviderConfigError("ELEVENLABS_VOICE_ID must not be empty")
        if not self.elevenlabs_model_id.strip():
            raise ProviderConfigError("ELEVENLABS_MODEL_ID must not be empty")
        if not self.gemini_tts_model.strip():
            raise ProviderConfigError("GEMINI_TTS_MODEL must not be empty")
        if not self.gemini_voice_name.strip():
            raise ProviderConfigError("GEMINI_TTS_VOICE must not be empty")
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
        if self.provider == "gemini" and not self.gemini_api_key.strip():
            raise ProviderConfigError(
                "GEMINI_API_KEY is required when TTS_PROVIDER='gemini'"
            )
        if self.piper_chunk_bytes <= 0 or (self.piper_chunk_bytes % 2) != 0:
            raise ProviderConfigError("PIPER_CHUNK_BYTES must be positive and even (PCM16 aligned)")
        if self.provider == "piper" and not self.piper_model_path.strip():
            raise ProviderConfigError(
                "PIPER_MODEL_PATH is required when TTS_PROVIDER='piper'"
            )

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "provider": self.provider,
            "elevenlabs_voice_id": self.elevenlabs_voice_id,
            "elevenlabs_model_id": self.elevenlabs_model_id,
            "elevenlabs_output_format": self.elevenlabs_output_format,
            "gemini_tts_model": self.gemini_tts_model,
            "gemini_voice_name": self.gemini_voice_name,
            "piper_model_path": self.piper_model_path,
            "piper_chunk_bytes": self.piper_chunk_bytes,
            "timeout_s": self.timeout_s,
            "has_api_key": bool(
                self.elevenlabs_api_key.strip() or self.gemini_api_key.strip()
            ),
            "has_elevenlabs_api_key": bool(self.elevenlabs_api_key.strip()),
            "has_gemini_api_key": bool(self.gemini_api_key.strip()),
        }


@dataclass(frozen=True)
class InferenceConfig:
    """Top-level Phase 3/4 provider and limit configuration."""

    vlm: VLMConfig = field(default_factory=VLMConfig)
    tts: TTSConfig = field(default_factory=TTSConfig)
    limits: InferenceLimitsConfig = field(default_factory=InferenceLimitsConfig)
    pipeline_mode: PipelineMode = "multimodal"
    asr_provider: ASRProviderMode = "mock"
    text_llm_provider: TextLLMProviderMode = "mock"
    moonshine_model_path: str = ""
    moonshine_model_arch: str = "tiny_streaming"
    asr_language: str = "en"
    groq_whisper_model: str = "whisper-large-v3-turbo"
    text_llm_base_url: str = ""
    text_llm_api_key: str = field(default="", repr=False)
    text_llm_model: str = "llama-3.1-8b-instant"
    text_llm_timeout_s: float = 10.0
    text_llm_max_tokens: int = 128
    text_llm_max_retries: int = 2
    text_llm_retry_base_delay_ms: int = 500
    text_llm_retry_max_delay_ms: int = 3000
    prewarm_asr: bool = False
    prewarm_tts: bool = False
    visual_context_refresh_enabled: bool = True
    visual_context_refresh_interval_ms: int = 2000
    visual_context_max_age_ms: int = 5000
    visual_context_turn_wait_timeout_ms: int = 100
    visual_query_max_wait_ms: int = 3500

    def __post_init__(self) -> None:
        if self.text_llm_provider == "openai_compatible":
            if not self.text_llm_base_url.strip():
                raise ProviderConfigError(
                    "TEXT_LLM_BASE_URL is required when TEXT_LLM_PROVIDER='openai_compatible'"
                )
            _validate_http_url(self.text_llm_base_url.strip(), "TEXT_LLM_BASE_URL")
            if not self.text_llm_model.strip():
                raise ProviderConfigError(
                    "TEXT_LLM_MODEL must not be empty when TEXT_LLM_PROVIDER='openai_compatible'"
                )
        if not math.isfinite(self.text_llm_timeout_s) or self.text_llm_timeout_s <= 0:
            raise ProviderConfigError("TEXT_LLM_TIMEOUT must be finite and positive")
        if self.text_llm_max_tokens <= 0:
            raise ProviderConfigError("TEXT_LLM_MAX_TOKENS must be positive")
        if self.text_llm_max_retries < 0:
            raise ProviderConfigError("TEXT_LLM_MAX_RETRIES must be non-negative")
        if self.text_llm_retry_base_delay_ms <= 0:
            raise ProviderConfigError("TEXT_LLM_RETRY_BASE_DELAY_MS must be positive")
        if self.text_llm_retry_max_delay_ms < self.text_llm_retry_base_delay_ms:
            raise ProviderConfigError(
                "TEXT_LLM_RETRY_MAX_DELAY_MS must be >= TEXT_LLM_RETRY_BASE_DELAY_MS"
            )
        if self.visual_context_refresh_interval_ms < 0:
            raise ProviderConfigError("VISUAL_CONTEXT_REFRESH_INTERVAL_MS must be non-negative")
        if self.visual_context_max_age_ms <= 0:
            raise ProviderConfigError("VISUAL_CONTEXT_MAX_AGE_MS must be positive")
        if self.visual_context_turn_wait_timeout_ms < 0:
            raise ProviderConfigError("VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS must be non-negative")
        if self.visual_query_max_wait_ms < 0:
            raise ProviderConfigError("VISUAL_QUERY_MAX_WAIT_MS must be non-negative")

    @classmethod
    def from_env(cls) -> "InferenceConfig":
        raw_vlm = os.getenv("VLM_PROVIDER", "mock").strip().lower()
        raw_tts = os.getenv("TTS_PROVIDER", "mock").strip().lower()
        try:
            vlm_timeout = float(os.getenv("GEMINI_TIMEOUT_S", "15.0"))
            zai_timeout = float(os.getenv("ZAI_VLM_TIMEOUT_SECONDS", "15.0"))
            zai_max_retries = int(os.getenv("ZAI_VLM_MAX_RETRIES", "2"))
            tts_timeout = float(os.getenv("TTS_TIMEOUT_S", "15.0"))
            piper_chunk_bytes = int(os.getenv("PIPER_CHUNK_BYTES", "8192"))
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
            turn_wait_timeout_ms = int(
                os.getenv("VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS", "100")
            )
            visual_query_max_wait_ms = int(
                os.getenv("VISUAL_QUERY_MAX_WAIT_MS", "3500")
            )
        except ValueError as exc:
            raise ProviderConfigError(f"Invalid numeric inference env var: {exc}") from exc

        vlm_cfg = VLMConfig(
            provider=raw_vlm,  # type: ignore[arg-type]
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip(),
            timeout_s=vlm_timeout,
            zai_api_key=os.getenv("ZAI_API_KEY", ""),
            zai_model=os.getenv("ZAI_VLM_MODEL", "glm-4.6v-flash").strip(),
            zai_base_url=os.getenv("ZAI_BASE_URL", "https://api.z.ai/api/paas/v4").strip(),
            zai_timeout_s=zai_timeout,
            zai_max_retries=zai_max_retries,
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
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_tts_model=os.getenv(
                "GEMINI_TTS_MODEL", "gemini-3.8-flash-lite-tts"
            ).strip(),
            gemini_voice_name=os.getenv("GEMINI_TTS_VOICE", "Kore").strip(),
            piper_model_path=os.getenv(
                "PIPER_MODEL_PATH", "models/piper/en_US-ljspeech-medium.onnx"
            ).strip(),
            piper_config_path=os.getenv("PIPER_CONFIG_PATH", "").strip(),
            piper_chunk_bytes=piper_chunk_bytes,
            timeout_s=tts_timeout,
        )
        limits_cfg = InferenceLimitsConfig(
            binary_audio_max_chunks=max_chunks,
            binary_audio_max_bytes=max_bytes,
            binary_audio_max_duration_ms=max_dur_ms,
            audio_backpressure_timeout_s=backpressure_timeout,
        )
        raw_pipeline = os.getenv("PIPELINE_MODE", "multimodal").strip().lower()
        if raw_pipeline not in ("multimodal", "text_first"):
            raise ProviderConfigError(f"Unsupported PIPELINE_MODE: {raw_pipeline!r}")
        raw_asr = os.getenv("ASR_PROVIDER", "mock").strip().lower()
        if raw_asr not in ("mock", "gemini", "moonshine", "groq_whisper"):
            raise ProviderConfigError(f"Unsupported ASR_PROVIDER: {raw_asr!r}")
        raw_text_llm = os.getenv("TEXT_LLM_PROVIDER", "mock").strip().lower()
        if raw_text_llm not in ("mock", "gemini", "openai_compatible"):
            raise ProviderConfigError(f"Unsupported TEXT_LLM_PROVIDER: {raw_text_llm!r}")
        try:
            text_llm_timeout = float(os.getenv("TEXT_LLM_TIMEOUT", "10.0"))
            text_llm_max_tokens = int(os.getenv("TEXT_LLM_MAX_TOKENS", "128"))
            text_llm_max_retries = int(os.getenv("TEXT_LLM_MAX_RETRIES", "2"))
            text_llm_retry_base_ms = int(os.getenv("TEXT_LLM_RETRY_BASE_DELAY_MS", "500"))
            text_llm_retry_max_ms = int(os.getenv("TEXT_LLM_RETRY_MAX_DELAY_MS", "3000"))
            vctx_interval_ms = int(os.getenv("VISUAL_CONTEXT_REFRESH_INTERVAL_MS", "2000"))
            vctx_max_age_ms = int(os.getenv("VISUAL_CONTEXT_MAX_AGE_MS", "5000"))
        except ValueError as exc:
            raise ProviderConfigError(f"Invalid TEXT_LLM/VISUAL_CONTEXT numeric env var: {exc}") from exc
        raw_prewarm_asr = _parse_bool_env("PREWARM_ASR", "false")
        raw_prewarm_tts = _parse_bool_env("PREWARM_TTS", "false")
        raw_vctx_enabled = _parse_bool_env("VISUAL_CONTEXT_REFRESH_ENABLED", "true")
        raw_text_llm_key = os.getenv("TEXT_LLM_API_KEY", "").strip()
        if not raw_text_llm_key or (
            raw_text_llm_key.startswith("${") and raw_text_llm_key.endswith("}")
        ):
            raw_text_llm_key = os.getenv("GROQ_API_KEY", "").strip()
        return cls(
            vlm=vlm_cfg,
            tts=tts_cfg,
            limits=limits_cfg,
            pipeline_mode=raw_pipeline,  # type: ignore[arg-type]
            asr_provider=raw_asr,  # type: ignore[arg-type]
            text_llm_provider=raw_text_llm,  # type: ignore[arg-type]
            moonshine_model_path=os.getenv("MOONSHINE_MODEL_PATH", "").strip(),
            moonshine_model_arch=os.getenv("MOONSHINE_MODEL_ARCH", "tiny_streaming").strip(),
            asr_language=os.getenv("ASR_LANGUAGE", "en").strip() or "en",
            groq_whisper_model=os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo").strip() or "whisper-large-v3-turbo",
            text_llm_base_url=os.getenv("TEXT_LLM_BASE_URL", "").strip(),
            text_llm_api_key=raw_text_llm_key,
            text_llm_model=os.getenv("TEXT_LLM_MODEL", "llama-3.1-8b-instant").strip(),
            text_llm_timeout_s=text_llm_timeout,
            text_llm_max_tokens=text_llm_max_tokens,
            text_llm_max_retries=text_llm_max_retries,
            text_llm_retry_base_delay_ms=text_llm_retry_base_ms,
            text_llm_retry_max_delay_ms=text_llm_retry_max_ms,
            prewarm_asr=raw_prewarm_asr,
            prewarm_tts=raw_prewarm_tts,
            visual_context_refresh_enabled=raw_vctx_enabled,
            visual_context_refresh_interval_ms=vctx_interval_ms,
            visual_context_max_age_ms=vctx_max_age_ms,
            visual_context_turn_wait_timeout_ms=turn_wait_timeout_ms,
            visual_query_max_wait_ms=visual_query_max_wait_ms,
        )

    def to_safe_dict(self) -> dict[str, object]:
        return {
            "vlm": self.vlm.to_safe_dict(),
            "tts": self.tts.to_safe_dict(),
            "pipeline_mode": self.pipeline_mode,
            "asr_provider": self.asr_provider,
            "text_llm_provider": self.text_llm_provider,
            "text_llm_base_url": self.text_llm_base_url,
            "text_llm_model": self.text_llm_model,
            "has_text_llm_api_key": bool(self.text_llm_api_key.strip()),
            "text_llm_max_retries": self.text_llm_max_retries,
            "text_llm_retry_base_delay_ms": self.text_llm_retry_base_delay_ms,
            "text_llm_retry_max_delay_ms": self.text_llm_retry_max_delay_ms,
            "prewarm_asr": self.prewarm_asr,
            "prewarm_tts": self.prewarm_tts,
            "visual_context_refresh_enabled": self.visual_context_refresh_enabled,
            "visual_context_refresh_interval_ms": self.visual_context_refresh_interval_ms,
            "visual_context_max_age_ms": self.visual_context_max_age_ms,
            "visual_context_turn_wait_timeout_ms": self.visual_context_turn_wait_timeout_ms,
            "visual_query_max_wait_ms": self.visual_query_max_wait_ms,
            "audio_backpressure_timeout_s": self.limits.audio_backpressure_timeout_s,
            "binary_audio_max_chunks": self.limits.binary_audio_max_chunks,
            "binary_audio_max_bytes": self.limits.binary_audio_max_bytes,
            "binary_audio_max_duration_ms": self.limits.binary_audio_max_duration_ms,
        }
