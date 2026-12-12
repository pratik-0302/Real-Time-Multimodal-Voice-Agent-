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

## Phase 4.3.7 — Multimodal Context Correctness & Tail-Latency Optimization
- Fixed Issue A (Turn 27 stale visual context): set default `VISUAL_CONTEXT_MAX_AGE_MS=5000`, excluded expired `visual_context_text` from `TextLLMRequest` and `build_user_prompt()`, and invalidated old descriptions on scene change.
- Instrumented Groq `headers_ms`, `first_byte_ms`, `ttft_ms`, `inter_token_max_ms`: proved `99%+` of Groq P95 TTFT (`445.51 ms` P95, `741.09 ms` max) is server-side pre-header latency.
- Live Chrome 157 (`30/30` turns, `0` 429s, `0` timeouts): warm P50 TTFAB `438.3 ms`, warm P95 TTFAB `728.0 ms` (down from `1,080.8 ms`), warm max `953.3 ms`; Turn 27 answered accurately about Mercury.

## Phase 4.3.8 — Security, Resource & Production Readiness Audit
- Added `MAX_ACTIVE_SESSIONS=32` (`SessionCapacityError` → HTTP `429`), strict boolean env validation (`_parse_bool_env`), `http://`/`https://` URL validation (`_validate_http_url`), and `startingRef` reconnect race guard in `App.tsx`.
- Verified `0` secrets in working tree, `frontend/dist/`, and last 20 commits.
- 50-turn concurrency & memory audit on M1 8GB: `67.25 MB` baseline → `295.09 MB` after Moonshine+Piper → `336.22 MB` at Turn 30 and Turn 50 (`0.00 MB` growth), `0` orphan tasks, `0` active sessions after teardown.

## Phase 4.3.9 — Final Comprehensive Benchmarking & Performance Certification
- 50-turn naturally paced live Chrome 157 (`qwen/qwen3.8-27b`): `50/50` succeeded, `0` 429s, `0` timeouts; cold `644.6 ms` TTFAB; warm (`n=49`) P50 `425.1 ms` (`441.3 ms` est. audible), P90 `782.1 ms`, P95 `1,005.4 ms`, max `1,574.9 ms`.
- 30-prompt 32 ms-paced Moonshine ASR: `14.75%` WER, `10.59%` CER, `46.61 ms` median finalization (`75.89 ms` P95), `0%` empty rate.
- Piper TTS: `37.17 ms` short / `45.03 ms` multi-sentence first chunk (`RTF ~0.027`); 20-turn cancellation: `0.02 ms` median (`1.46 ms` P95), `0` stale audio leaks; fault recovery verified.

## Phase 4.4.1A — Light-Theme Voice-First Frontend Redesign
- Redesigned `frontend/src/App.tsx` into modular components (`AppHeader`, `VoiceOrb`, `AudioWaveform`, `MicrophoneControl`, `ConversationPanel`, `CameraPreview`, `SessionMetrics`, `SettingsPanel`) with `frontend/src/styles/theme.css` and `frontend/src/state/voiceUiState.ts`.
- Preserved all WebSocket/binary protocols, `AudioWorklet`, `StreamingAudioPlayer`, `PlaybackStateController`, and `AgentUiStatus` values. Verified `18/18` frontend tests, `tsc && vite build`, and `129 passed, 6 skipped` backend tests. Live Chrome visual check pending Chrome remote debugging.

## Phase 4.4.2 — Reliable Visual Context Delivery & Refresh Observability
- Added `VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS=100`, `get_or_wait_context()` using `asyncio.shield`, generation-based stale overwrite protection, structured logging (`visual_refresh_start`/`complete`/`failed`/`discarded_stale`), and `SessionMetrics` visual refresh counters/timings.
- Synthetic 20-turn M1 benchmark improved fresh visual context delivery from `30.0%` (`wait=0 ms`) to `90.0%` (`wait=100 ms`, `29.08 ms` P50 wait, `0` leaked tasks).

## Phase 4.4.3 — Multimodal Reliability, Visual Context Correctness & Latency Optimization
- Fixed `visual_context_freshness` contradiction by evaluating `evaluate_visual_freshness()` at LLM dispatch, added 10 visual freshness fields and per-turn tracing (`correlation_id`, `groq_headers_ms`, `groq_ttft_ms`, `first_audio_enqueue_ms`), added `VISUAL_QUERY_MAX_WAIT_MS=1500` and `300 ms` scene-change debounce.
- Switched `.env` `TEXT_LLM_MODEL` from `openai/gpt-oss-20b` (`615.2–630.9 ms` TTFT) to `qwen/qwen3.8-27b` (`162.83 ms` P50 / `301.06 ms` P95 TTFT in 10-turn live benchmark; `250.74 ms` P50 / `513.96 ms` P95 first-audio enqueue).

## Phase 4.5–4.6 — Module-by-Module Audit, Piper Mid-Utterance Cancellation, Playback Sync & Device Hot-Swap
- **4.5**: Audited all backend/frontend modules (`docs/MODULE_BY_MODULE_AUDIT.md`, `docs/ARCHITECTURE_AND_DATA_FLOW.md`) and fixed lifespan cleanup (`mark_closed()`), unbounded image dimension checks (`<= 4096`), Moonshine EOS queue deadlock, pending scene-change coalescing, WS handler detachment, modal focus trapping, and `_VISUAL_QUERY_RE` word boundaries.
- **4.6**:
  - **Piper mid-utterance cancellation (`tts.py`)**: Added `threading.Event` `stop_flag` checked before `_PIPER_SYNTH_LOCK`, at lock entry, and on every yielded chunk inside `voice.synthesize()`, discarding partial PCM on cancel and releasing `_PIPER_SYNTH_LOCK` (`0.02 ms` measured lock release).
  - **Playback lifecycle sync (`streamingAudioPlayer.ts`, `audioSocket.ts`, `App.tsx`, `session.py`)**: Wired `onPlaybackStarted`/`onPlaybackEnded` callbacks to `AudioSocketClient.notifyPlaybackStarted`/`Ended` (single-emission, suppressed on cancel), and added `self.playback.reset()` inside `SessionState.reset_audio_pipeline()`.
  - **Active-session device hot-swap (`audioCapture.ts`, `videoCapture.ts`, `App.tsx`)**: Added `initialSequence` continuity and `onEnded` track-removal listeners, plus `handleSelectAudioDevice` and `handleSelectVideoDevice` in `App.tsx`.
  - **Multi-session benchmark (`backend/scripts/phase4_6_concurrency_benchmark.py`, `reports/phase4_6_benchmarks.json`)**: Moonshine 2-session concurrent (`76.99 ms` / `76.92 ms` vs `73.8 ms` single-session), Piper 2-session concurrent (`235.86 ms` / `328.53 ms` vs `221.26 ms` single-session), peak RSS `365.59 MB`, `0` leaked tasks.

## Phase 4.7 — Real-World Stress Testing, 100-Turn Reliability & Chrome 157 E2E Validation
- **Multi-session stress (`reports/phase4_7_multi_session_stress.json`)**: `1, 2, 5, 10` concurrent sessions (`0` failed requests, `0` leaked tasks, `389.25 MB` peak RSS at 10 sessions); documented linear scaling of serialized ONNX calls (`55.39 ms` → `775.88 ms` ASR finalization P50).
- **100-turn reliability (`reports/phase4_7_100turn_reliability.json`)**: `100/100` turns accounted (`85` completed incl. `10` empty ASR, `10` cancelled, `5` injected failures), `84.36 ms` P50 / `141.84 ms` P99 latency, `0.00 MB` RSS growth from Turn 50 (`253.91 MB`) to Turn 100 (`253.91 MB`), `0` stale audio or visual leaks.
- **Chrome 157 E2E (`reports/phase4_7_chrome_e2e.json`)**: Verified all 15 steps live (mic+cam start, streamed TTS `495.08 ms` server first-enqueue, scene-change visual refresh `1,715.12 ms`, barge-in + follow-up, mic/cam hot-swap, device disconnect notice, WS reconnect, teardown). Fixed `onEnded` capture cleanup in `frontend/src/App.tsx`.
- **Report**: `docs/PHASE_4_7_STRESS_TEST_REPORT.md`.

## Z.AI GLM-4.6V-Flash VLM Provider & Camera-Toggle Gating
- **Z.AI VLM (`backend/app/inference/vlm.py`, `config.py`, `main.py`):** Added `ZaiVLMProvider` (`VLM_PROVIDER=zai`, `ZAI_VLM_MODEL=glm-4.6v-flash`, `ZAI_BASE_URL=https://api.z.ai/api/paas/v4`, `ZAI_VLM_TIMEOUT_SECONDS=15`, `ZAI_API_KEY`) using OpenAI-compatible SSE `/chat/completions` with `data:image/<mime>;base64,...`, persistent keep-alive client, HTTP 429 bounded retry/backoff, and cancellation/timeout handling while preserving `GeminiVLMProvider` and `MockVLMProvider`.
- **Camera ON/OFF VLM gating (`session.py`, `visual_context.py`, `text_first_pipeline.py`, `audioSocket.ts`, `App.tsx`):** Disabling the camera sends `{ type: "camera_state", enabled: false }`, cancels in-flight VLM refreshes, clears `video_buffer` and `VisualContextManager`, and routes turns purely to `TextLLM` (`Groq`); re-enabling resumes VLM visual context.
- **Groq Whisper ASR (`asr.py`, `config.py`, `main.py`):** Added `ASR_PROVIDER=groq_whisper` (`whisper-large-v3-turbo`) and `evaluate_transcript_quality()` (`transcript_guard.py`) per `docs/ASR_ACCURACY_AUDIT.md`.
