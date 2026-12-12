# Real-Time Multimodal Voice Agent

Sub-500ms Video-to-Speech Streaming Voice Agent with browser `AudioWorklet` capture, neural Voice Activity Detection (Silero VAD), color-aware visual frame buffering, streaming multimodal/text-first inference, local CPU TTS (Piper), and real-time barge-in cancellation.

---

## A. Project Overview

This system is a low-latency, full-duplex conversational voice assistant that sees through the user's webcam and responds with streamed speech:
- **Decoupled Audio & Visual Pipelines:** Audio turns flow continuously through VAD → ASR → Conversational LLM → Piper TTS without waiting for synchronous VLM image analysis on every utterance.
- **Asynchronous Visual Context:** Camera frames are filtered locally via color-aware perceptual hashing, refreshed asynchronously via `ZaiVLMProvider` (`glm-4.6v-flash`) or `GeminiVLMProvider` (`gemini-3.5-flash-lite`), and injected into the conversational prompt only when fresh and camera-enabled.
- **M1 8 GB CPU-Compatible:** Local Silero VAD, Moonshine ONNX, and Piper ONNX run on Apple Silicon CPU without CUDA.

---

## B. Architecture

```mermaid
flowchart LR
  subgraph AudioPipeline["Audio & Speech Pipeline"]
    Mic["Browser Mic (16 kHz PCM16 AudioWorklet)"] --> AudioWS["/ws/audio/{session_id}"]
    AudioWS --> VAD["Silero / Energy VAD + SpeechStateMachine"]
    VAD --> ASR["ASR (Groq Whisper / Moonshine)"]
    ASR --> Guard["Transcript Quality Guard"]
    Guard --> Coord["TextFirstInferenceCoordinator"]
    Coord --> LLM["Conversational LLM (Groq qwen/qwen3.8-27b)"]
    LLM --> TTS["Piper CPU TTS (22050 Hz PCM16LE)"]
    TTS --> OutQ["3-Lane OutgoingEventQueue (46B VA frames)"]
    OutQ --> Player["Browser StreamingAudioPlayer"]
  end

  subgraph VisualPipeline["Visual Context Pipeline"]
    Cam["Browser Camera (640x480 JPEG, 2 FPS)"] --> VideoWS["/ws/video/{session_id}"]
    VideoWS --> VBuf["VideoFrameBuffer (dHash + RGB/Gray MAD)"]
    VBuf --> VCtx["VisualContextManager (Generation + Cooldown)"]
    VCtx --> VLM["VLM (Z.AI glm-4.6v-flash / Gemini)"]
    VLM --> VCtx
    VCtx -->|"Fresh visual context (if camera ON)"| Coord
  end
```

---

## C. Key Features

- **Streaming Audio Ingestion & VAD:** 16 kHz mono PCM16LE capture (`32 ms` chunks) with `SileroOnnxVAD` and `EnergyVAD`, pre-roll ring buffering (`256 ms`), hysteresis endpointing, and minimum utterance filtering (`200 ms`).
- **Streaming & Cloud Speech Recognition:** Supports `GroqWhisperASRProvider` (`whisper-large-v3-turbo`), incremental `MoonshineASRProvider` (`tiny_streaming` / `small_streaming`), `GeminiASRProvider`, and `MockASRProvider`.
- **Transcript Quality Filtering:** `evaluate_transcript_quality()` ([transcript_guard.py](backend/app/inference/transcript_guard.py)) preserves raw transcripts and intercepts non-lexical noise, tiny fragments, and truncated incomplete utterances with a spoken repeat prompt instead of sending garbage to the LLM.
- **Color-Aware Visual Buffering:** `frame_signature.py` combines 64-bit dHash, 32×32 grayscale MAD, and per-channel RGB MAD (`calculate_rgb_mad`) so color changes with identical geometry/luminance (e.g., red → blue object) are detected without breaking static-scene deduplication.
- **Multimodal Visual Understanding & Camera ON/OFF Gating:** Supports `ZaiVLMProvider` (`glm-4.6v-flash`), `PersistentGeminiVLMProvider` / `GeminiVLMProvider`, and `MockVLMProvider`. Toggling the camera OFF sends `camera_state: false`, cancels in-flight VLM refreshes, clears buffered frames, and switches immediately to LLM-only replies; toggling ON resumes VLM refreshes.
- **Rate Limiting, Overload & Error Handling:** Bounded `HTTP 429` exponential backoff distinguishes temporary overload (e.g. Z.AI `code=1305`) from quota exhaustion (`rate_limit`) and auth failures (`401`/`403`) without exposing API keys. Text-only conversations keep working if the VLM is unavailable.
- **Streaming Speech Playback & Barge-In:** 46-byte `"VA"` binary TTS framing, 3-lane prioritized `OutgoingEventQueue`, turn-ID invalidation, mid-utterance Piper `stop_flag` cancellation, and client `playback_started`/`playback_ended` synchronization.

---

## D. Provider Configuration

Copy `.env.example` to `.env` and set your keys. **Never commit `.env` or expose API keys.**

Exact environment variables implemented in `backend/app/inference/config.py` and `backend/app/main.py`:

| Variable | Default | Options / Description |
|---|---|---|
| `PIPELINE_MODE` | `multimodal` | `multimodal` or `text_first` |
| `VAD_MODE` | `energy` | `energy` or `silero` (requires `SILERO_VAD_ONNX_PATH`) |
| `SILERO_VAD_ONNX_PATH` | `""` | Path to Silero ONNX model (e.g., `models/silero_vad.onnx`) |
| `ASR_PROVIDER` | `mock` | `mock`, `moonshine`, `gemini`, or `groq_whisper` |
| `MOONSHINE_MODEL_ARCH` | `tiny_streaming` | `tiny_streaming`, `small_streaming`, etc. |
| `GROQ_WHISPER_MODEL` | `whisper-large-v3-turbo` | Model used when `ASR_PROVIDER=groq_whisper` |
| `TEXT_LLM_PROVIDER` | `mock` | `mock`, `gemini`, or `openai_compatible` |
| `TEXT_LLM_BASE_URL` | `""` | `https://api.groq.com/openai/v1` for Groq |
| `GROQ_API_KEY` | `""` | Used for Groq Text LLM and Groq Whisper ASR |
| `TEXT_LLM_API_KEY` | `${GROQ_API_KEY}` | Falls back to `GROQ_API_KEY` if unset or `${GROQ_API_KEY}` |
| `TEXT_LLM_MODEL` | `llama-3.1-8b-instant` | e.g., `qwen/qwen3.8-27b` |
| `TEXT_LLM_TIMEOUT` | `10.0` | Text LLM timeout in seconds |
| `TEXT_LLM_MAX_TOKENS` | `128` | Max completion tokens |
| `VLM_PROVIDER` | `mock` | `mock`, `gemini`, `gemini_persistent`, or `zai` |
| `ZAI_API_KEY` | `""` | Required when `VLM_PROVIDER=zai` |
| `ZAI_VLM_MODEL` | `glm-4.6v-flash` | Z.AI vision model |
| `ZAI_BASE_URL` | `https://api.z.ai/api/paas/v4` | Z.AI OpenAI-compatible base URL |
| `ZAI_VLM_TIMEOUT_SECONDS` | `15.0` | Z.AI VLM request timeout in seconds |
| `GEMINI_API_KEY` | `""` | Required when `VLM_PROVIDER=gemini` / `gemini_persistent` |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model ID |
| `GEMINI_TIMEOUT_S` | `15.0` | Gemini request timeout in seconds |
| `TTS_PROVIDER` | `mock` | `mock`, `piper`, `gemini`, or `elevenlabs` |
| `PIPER_MODEL_PATH` | `models/piper/en_US-ljspeech-medium.onnx` | Local Piper ONNX voice model |
| `PREWARM_ASR` / `PREWARM_TTS` | `false` | `true` to prewarm local models at FastAPI startup |
| `VISUAL_CONTEXT_REFRESH_INTERVAL_MS` | `2000` | Background VLM refresh interval |
| `VISUAL_CONTEXT_MAX_AGE_MS` | `5000` | Max age before cached visual context expires |

---

## E. Setup & Running

1. **Python environment & backend dependencies:**
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r backend/requirements.txt
   ```
   Optional local models:
   - Silero VAD: `models/silero_vad.onnx`
   - Piper TTS (optional, `GPL-3.0-or-later`): `models/piper/en_US-ljspeech-medium.onnx`
   - Moonshine `tiny-streaming-en` downloads automatically on first use when `ASR_PROVIDER=moonshine`.
2. **Frontend dependencies:**
   ```bash
   npm --prefix frontend install
   ```
3. **Environment setup:**
   ```bash
   cp .env.example .env
   # Add your ZAI_API_KEY, GROQ_API_KEY, and/or GEMINI_API_KEY in .env (keep .env private)
   ```
4. **Run backend & frontend:**
   ```bash
   PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
   npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
   ```
   Open `http://127.0.0.1:5173/` in Chrome.

---

## F. Testing

```bash
.venv/bin/python -m compileall -q backend/app
PYTHONPATH=backend .venv/bin/python -m pytest tests/ --ignore=tests/test_vlm_provider.py -q
PYTHONPATH=backend .venv/bin/python -m pytest tests/test_vlm_provider.py -k "not optional" -q
npm --prefix frontend test
npm --prefix frontend run build
```

- `tests/test_frame_signature.py`, `test_video_buffer.py`, `test_video_selection.py`, `test_phase2_validation.py`: Color-aware RGB+dHash deduplication, scene-change detection, buffer caps, and keyframe selection.
- `tests/test_zai_vlm_provider.py`, `test_vlm_provider.py`, `test_phase4_4_2_visual_context_reliability.py`, `test_phase4_4_3_multimodal_reliability.py`: Z.AI & Gemini VLM contracts, HTTP 429/overload/auth handling, camera toggle gating, and visual freshness.
- `tests/test_asr_accuracy_and_guard.py`, `test_vad.py`, `test_state_machine.py`, `test_phase4_3_5_incremental_asr.py`: Silero/Energy VAD, Whisper/Moonshine ASR, natural pauses, and transcript quality guard.
- `tests/test_phase4_6_concurrency_playback_devices.py`, `tests/test_phase4_7_stress_and_resilience.py`: Concurrency, Piper mid-utterance cancellation, playback sync, provider failures, and session cleanup.
- `frontend/tests/frontend.test.ts`: AudioWorklet resampling, packet framing, `StreamingAudioPlayer`, playback lifecycle callbacks, and UI state reducers.

---

## G. Known Limitations

- **Cloud VLM availability:** Live visual understanding depends on external provider quota, account tier, and service load (e.g., Gemini free-tier RPD/RPM limits or Z.AI `1305` overload).
- **CPU inference serialization:** Local Moonshine and Piper ONNX calls use per-call/per-synthesis locks (`_MOONSHINE_SYNTH_LOCK`, `_PIPER_SYNTH_LOCK`) to keep memory safe on an 8 GB M1 Mac; multi-session latency scales linearly under heavy local concurrency.
- **Synthetic vs. real microphone testing:** Automated offline ASR stress suites use Piper-synthesized audio with injected pauses/noise and are not a substitute for human microphone recordings; use `benchmarks/asr_mic_benchmark.py --manifest` for real microphone evaluation.
- **Visual signature scope:** `frame_signature.py` uses a `32×32` downsampled RGB + grayscale dHash/MAD representation, so sub-pixel or very small distant objects may require a periodic interval refresh rather than triggering an immediate scene-change event.
