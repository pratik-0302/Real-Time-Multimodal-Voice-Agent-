# Development Log

Chronological record of completed phases, preserved benchmark results, and major architectural decisions.

## Phase 1 — Streaming Audio Ingestion & VAD (Committed `bcb13bf`)
- Implemented AudioWorklet 16 kHz PCM16LE capture, 16-byte binary audio protocol, bounded `audio_queue` / `utterance_buffer` with spill protection, `EnergyVAD` + `SileroOnnxVAD` (`models/silero_vad.onnx` gitignored), and `SpeechStateMachine` (`hangover_frames=8`, `min_utterance_ms=200`).

## Phase 2 — Video Buffering & Frame Filtering (Committed `d9d9349`)
- Implemented `frame_signature.py` (`32×32` grayscale dHash + MAD) and `VideoFrameBuffer` (`capacity=12`, `4 MiB`, `5 s` max age, scene-change retention, utterance-aligned `select_frames()`).

## Phase 3.1–3.2 — VLM/TTS Abstractions & Streaming Pipeline (Committed `8eaaf4b`, `29790b8`, `84ea06e`, `24c96eb`)
- Added `VLMProvider`, `TTSProvider`, 46-byte binary TTS framing, 3-lane `OutgoingEventQueue`, `SessionInferenceCoordinator`, and `StreamingAudioPlayer`.
- **Decision**: ElevenLabs free tier blocked WebSocket/HTTP streaming (`403`/`402`), so `MockTTSProvider` was used for initial browser validation (`1,206.07 ms` client TTFAB median with `gemini-3.5-flash-lite`).

## Phase 3.3–3.7 — Piper Local CPU TTS & Production Hardening
- **Decision**: Selected **Piper** (`en_US-ljspeech-medium.onnx`, 22050 Hz mono PCM16LE) for local M1 CPU synthesis (`49.10–79.48 ms` TTFB), kept optional due to `GPL-3.0-or-later`.
- Added WebSocket origin/token auth hooks, `/metrics` session redaction, `AudioWorklet` `public/pcmChunkProcessor.js`, and React unmount cleanup.

## Phase 4.1 — Gemini Live API Feasibility (Committed `295e536`)
- **Decision**: Gemini Live API was not selected because supported live models / audio+video bidirectional streaming did not resolve REST latency reliably on the current account tier.

## Phase 4.2.1–4.2.4 — Baseline, Persistent Gemini VLM & Text-First Prototype
- **4.2.1**: Gemini REST SSE + Piper warm TTFAB `1,662.53 ms` (`4,233.63 ms` with 4 frames).
- **4.2.2**: `PersistentGeminiVLMProvider` (HTTP keep-alive) reduced TestClient warm TTFAB to `1,521.94 ms`, but live Chrome 157 measured `4,176.55 ms` warm median (`6,709.40 ms` P95).
- **4.2.3–4.2.4**: Prototyped `TextFirstInferenceCoordinator` + `VisualContextManager`; `GeminiASRProvider + GeminiTextLLMProvider + Piper` measured `5,166.73 ms` warm median TTFAB.
- **Decision**: Kept Gemini REST (`PersistentGeminiVLMProvider`) as the default multimodal option while investigating faster ASR + Text LLM options.

## Phase 4.3.1–4.3.2 — Local Moonshine Streaming ASR
- **Decision**: Integrated `moonshine-voice==0.1.6` (`tiny-streaming-en`, `MIT`, ~43 MB) to eliminate cloud ASR round-trips (`22.8 ms` warm first partial, `84.83 ms` warm final, `443.91 MB` peak RSS).
- `MoonshineASRProvider + GeminiTextLLMProvider + Piper` cut warm median TTFAB from `5,166.73 ms` to `3,557.77 ms`, still blocked by `GeminiTextLLMProvider` (`1,589.85 ms` TTFT).

## Phase 4.3.3 — Groq LLM Integration
- **Decision**: Reused `OpenAICompatibleTextLLMProvider` with Groq (`https://api.groq.com/openai/v1`).
- **Benchmark (11 turns/model)**: `openai/gpt-oss-20b` (`868.18 ms` warm median TTFAB) and `openai/gpt-oss-120b` (`841.10 ms`) spent ~400 ms on internal reasoning tokens; **`qwen/qwen3.8-27b`** achieved **`454.75 ms` Python** and **`429.5 ms` live Chrome 157** warm median TTFAB (`8/9` warm turns `< 500 ms`, `533.5 ms` P95).
- **Decision**: Selected `qwen/qwen3.8-27b` for experimental `PIPELINE_MODE=text_first`.

## Phase 4.3.4 — Lifespan Pre-Warming & Measurement Hardening
- Pre-warmed Moonshine + Piper in FastAPI `_app_lifespan` (`341.42 ms` startup, `84.30 → 325.78 MB` RSS).
- **Cold Turn 1 TTFAB**: dropped from `1,091.56 ms` → `349.05 ms` (Python) and `1,142.1 ms` → `438.90 ms` (Chrome 157).
- Fixed the Chrome CDP 46-byte binary header parser (`431.20 ms` warm median TTFAB, `447.30 ms` warm median estimated audible). Fixed `VisualContextManager` `retained_entries()` bug.

## Phase 4.3.5 — True Incremental Streaming ASR
- Wired `MoonshineStreamingSession` (`stream.add_audio` during `SpeechState.SPEAKING`) into `_audio_consumer_loop` and `TextFirstInferenceCoordinator`.
- Post-VAD ASR finalization dropped from `199.05 ms` median (`474.63 ms` P95) to **`34.39 ms` median (`60.32 ms` P95)** in Python.
- Live Chrome 157 (`n=7` warm turns before 30 RPM `HTTP 429`): **`357.20 ms` median, `418.70 ms` P95 TTFAB** (`434.50 ms` P95 estimated audible).

## Phase 4.3.6 — Real-World 30-Turn Validation & Resilience
- Added `Retry-After` bounded backoff on pre-generation HTTP `429`, per-session `conversation_history`, and structured frontend `AgentUiStatus` / recoverable error UX.
- Live Chrome 157 (`30` naturally paced turns at ~2.2 s spacing): **`30/30` succeeded, `0` HTTP 429, `0` timeouts**, **`450.0 ms` warm P50 TTFAB**, **`1,080.8 ms` warm P95 TTFAB** (`466.1 ms` P50 / `1,097.0 ms` P95 estimated audible).
