# Real-Time Multimodal Voice Agent

Sub-500ms Video-to-Speech Streaming Voice Agent with browser `AudioWorklet` capture, Voice Activity Detection (VAD), intelligent visual frame buffering, streaming multimodal/text-first inference, local CPU TTS, and real-time barge-in cancellation.

## Key Features

- **Streaming Audio Ingestion & VAD**: 16 kHz mono PCM16LE capture (`32 ms` chunks) with `EnergyVAD` and `SileroOnnxVAD`, pre-roll ring buffering, hangover (`256 ms`), and minimum utterance filtering (`200 ms`).
- **Dynamic Visual Buffering**: Perceptual `32×32` dHash + MAD frame deduplication, scene-change detection, bounded retention (`12` frames / `4 MiB` / `5 s`), and utterance-aligned keyframe selection.
- **Dual Inference Pipelines**:
  - **Multimodal (`PIPELINE_MODE=multimodal`, default)**: `PersistentGeminiVLMProvider` (or `GeminiVLMProvider`) + `PiperTTSProvider`.
  - **Experimental Text-First (`PIPELINE_MODE=text_first`)**: True incremental `MoonshineASRProvider` (`moonshine-voice==0.1.6`) + `OpenAICompatibleTextLLMProvider` (Groq `qwen/qwen3.8-27b`, `Retry-After` resilience, per-session conversation history) + async `VisualContextManager` + `PiperTTSProvider`.
- **Web Audio Playback & Barge-In**: 46-byte binary TTS framing, 3-lane prioritized `OutgoingEventQueue`, turn generation IDs, and `< 20 ms` server/client playback cancellation.

## Architecture

```
Browser (React/TS + AudioWorklet + Webcam)
  ├── /ws/audio/{session_id}?inference=1  (16B PCM in | JSON + 46B TTS audio out)
  └── /ws/video/{session_id}              (22B JPEG/WebP in)
FastAPI Backend (backend/app/)
  ├── Audio VAD + SpeechStateMachine ──► MoonshineStreamingSession (text_first)
  ├── VideoFrameBuffer ──► VisualContextManager (async VLM refresh)
  ├── SessionInferenceCoordinator / TextFirstInferenceCoordinator
  └── SentenceClauseChunker ──► PiperTTSProvider ──► OutgoingEventQueue
```

## Technology Stack

- **Backend**: Python 3.13, FastAPI, Uvicorn, `httpx`, `numpy`, `Pillow`, `onnxruntime`, `moonshine-voice`, `piper-tts`
- **Frontend**: React 18, TypeScript, Vite, Web Audio API (`AudioWorklet`)
- **Providers**: Google Gemini (REST SSE), Groq (OpenAI-compatible SSE), Moonshine ONNX (local CPU), Piper ONNX (local CPU)

## Repository Structure

```
backend/
  app/
    audio/          # Packet parser, Energy/Silero VAD, SpeechStateMachine, diagnostics
    inference/      # VLM, ASR, TextLLM, TTS, coordinators, config, audio framing
    monitoring/     # SessionMetrics & /metrics redaction
    playback/       # PlaybackStateManager
    video/          # Frame signatures & VideoFrameBuffer
    main.py         # FastAPI app, lifespan pre-warming, WebSocket endpoints
    session.py      # SessionState, UtteranceBuffer, SessionManager
  scripts/          # Phase 4.3.3–4.3.6 benchmarks & Chrome CDP runner
  requirements.txt
frontend/
  public/           # pcmChunkProcessor.js AudioWorklet
  src/              # React App, audio/video capture, WebSockets, StreamingAudioPlayer
  tests/            # Node test suite
tests/              # Pytest backend suite
docs/               # Architecture, handover, status, dev log, phase reports
reports/            # Benchmark JSON outputs
```

## Installation & Setup

1. **Backend**:
   ```bash
   python3 -m venv .venv
   .venv/bin/pip install -r backend/requirements.txt
   ```
   (Optional local models: place Piper `.onnx` at `models/piper/en_US-ljspeech-medium.onnx` and Silero at `models/silero_vad.onnx`; Moonshine `tiny-streaming-en` downloads on first use.)

2. **Frontend**:
   ```bash
   npm --prefix frontend install
   ```

3. **Environment**:
   ```bash
   cp .env.example .env
   # Edit .env with your API keys (never commit .env)
   ```

## Running the Application

- **Backend**:
  ```bash
  PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **Frontend**:
  ```bash
  npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173
  ```
Open `http://127.0.0.1:5173/` in Chrome.

## Testing & Verification

```bash
.venv/bin/python -m compileall -q backend/app
.venv/bin/python -m pytest tests/ -q
npm --prefix frontend test
npm --prefix frontend run build
git diff --check
```

## Current Benchmark Summary (Phase 4.3.6, Chrome 157, M1 8GB)

- **Configuration**: `PIPELINE_MODE=text_first`, `Moonshine tiny-streaming-en` + `Groq qwen/qwen3.8-27b` + `Piper en_US-ljspeech-medium.onnx` (`PREWARM_ASR=true`, `PREWARM_TTS=true`).
- **30 naturally paced turns**: `30/30` succeeded, `0` HTTP 429s, `0` timeouts.
- **Cold Turn 1 TTFAB**: `661.3 ms`.
- **Warm Turns (`n=29`)**:
  - **TTFAB**: P50 `450.0 ms`, P95 `1,080.8 ms`, Max `1,653.0 ms`
  - **TTFAS**: P50 `450.3 ms`, P95 `1,081.2 ms`, Max `1,653.1 ms`
  - **Estimated Audible**: P50 `466.1 ms`, P95 `1,097.0 ms`, Max `1,668.9 ms`
- **Barge-in**: `0.1 ms` local `AudioContext` stop, `17.5 ms` server `stop_playback` ack.
- **Server RSS**: `305.59 MB` (`525.89 ms` startup pre-warm).

## Known Limitations

- Warm P50 TTFAB is below `500 ms` (`450.0 ms`), but **warm P95 TTFAB is `1,080.8 ms`** due to Groq cloud TTFT tail variance (`699.84 ms` P95, `1,458.97 ms` max).
- Stale visual context descriptions can leak into non-visual follow-up turns (observed on Turn 27).
- Occasional small-model Moonshine phonetic misses (`"desk lamp"` → `"desk flat"`).
- `piper-tts` is `GPL-3.0-or-later` and kept optional (see `THIRD_PARTY_LICENSES.md`).

## Project Documentation & Handover

- [AGENTS.md](AGENTS.md) — AI coding agent instructions, rules, and verification commands
- [docs/PROJECT_HANDOVER.md](docs/PROJECT_HANDOVER.md) — Complete system handover guide
- [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) — Authoritative phase completion status
- [docs/DEVELOPMENT_LOG.md](docs/DEVELOPMENT_LOG.md) — Chronological engineering & benchmark log
- [docs/NEXT_STEPS.md](docs/NEXT_STEPS.md) — Roadmap starting at Phase 4.3.7
