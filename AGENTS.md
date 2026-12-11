# AGENTS.md — AI Coding Agent Instructions

## 1. Project Identity

- **Project**: Real-Time Multimodal Voice Agent — Sub-500ms Video-to-Speech Streaming
- **Repository**: `https://github.com/pratik-0302/Real-Time-Multimodal-Voice-Agent-`
- **Current branch**: `phase3-task2-integration`
- **Status**: Phases 1 through 4.3.6 completed; ready to begin **Phase 4.3.7**.
- **Objective**: Real-time browser-to-backend-to-browser multimodal voice agent (audio + webcam video → VAD → streaming inference → streaming TTS → Web Audio playback with barge-in) targeting `< 500 ms` Time to First Audio Byte (TTFAB).

## 2. Technical Architecture

- **Frontend (`frontend/src/`)**: React + TypeScript + Vite (`http://127.0.0.1:5173`).
  - `audio/audioCapture.ts` + `public/pcmChunkProcessor.js` (`AudioWorklet`): captures 16 kHz mono PCM16LE audio (`512` samples = `32 ms` chunks, 16-byte big-endian binary header).
  - `video/videoCapture.ts`: captures webcam frames (JPEG/WebP, 22-byte big-endian binary header).
  - `playback/streamingAudioPlayer.ts` + `playback/playbackState.ts`: parses 46-byte big-endian binary TTS frames (`magic 0x56 0x41`, version `1`), schedules PCM playback on `AudioContext`, enforces turn generation IDs, and executes immediate barge-in stop/flush.
  - `App.tsx` + `audio/audioSocket.ts`: manages session lifecycle, `AgentUiStatus` (`idle`, `listening`, `transcribing`, `thinking`, `speaking`, `interrupted`, `rate_limited`, `connection_lost`, `session_failed`), and recoverable error/reconnect controls.
- **Backend (`backend/app/`)**: FastAPI + `uvicorn` (`http://127.0.0.1:8000`).
  - `main.py`: FastAPI `_app_lifespan` (pre-warms Moonshine ASR and Piper TTS when `PREWARM_ASR=true` / `PREWARM_TTS=true`), `/api/session`, `/health`, `/metrics`, `/ws/audio/{session_id}`, `/ws/video/{session_id}`, 3-lane `OutgoingEventQueue` (`critical` JSON > `normal` JSON > bounded FIFO `binary_audio`).
  - `audio/vad.py` + `audio/state_machine.py`: `EnergyVAD` and `SileroOnnxVAD` with `SpeechStateMachine` (`hangover_frames=8`, `min_utterance_ms=200`).
  - `video/frame_buffer.py` + `video/frame_signature.py`: `VideoFrameBuffer` (capacity `12`, `4 MiB`, `5 s` max age, dHash/MAD deduplication, scene-change detection, utterance-aligned `select_frames()`).
  - `inference/vlm.py` + `inference/pipeline.py`: `SessionInferenceCoordinator` (default multimodal pipeline: `PersistentGeminiVLMProvider` / `GeminiVLMProvider` / `MockVLMProvider`).
  - `inference/asr.py`: `MoonshineASRProvider` (`moonshine-voice==0.1.6`, `tiny-streaming-en`, `MIT`), `MoonshineStreamingSession` (incremental `stream.add_audio` during `SpeechState.SPEAKING`), `GeminiASRProvider`, `MockASRProvider`.
  - `inference/text_llm.py`: `OpenAICompatibleTextLLMProvider` (Groq `https://api.groq.com/openai/v1`, `qwen/qwen3.8-27b`, `Retry-After` bounded backoff, `TextLLMRateLimitError`), `GeminiTextLLMProvider`, `MockTextLLMProvider`.
  - `inference/tts.py`: `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`, 22050 Hz mono PCM16LE, optional `GPL-3.0-or-later`), `ElevenLabsTTSProvider`, `GeminiTTSProvider`, `MockTTSProvider`.
  - `inference/visual_context.py` + `inference/text_first_pipeline.py`: `VisualContextManager` (async background VLM refresh) and `TextFirstInferenceCoordinator` (experimental `PIPELINE_MODE=text_first`, per-session `conversation_history`).

## 3. Development Environment

- **Hardware**: Apple Silicon M1, 8 GB RAM, `arm64`, no NVIDIA GPU.
- **Python**: `.venv` (Python `3.13.7`), dependencies in `backend/requirements.txt`.
- **Frontend**: Node.js + npm (`frontend/package.json`).

## 4. Coding Rules

- Inspect existing files and `git status` before modifying anything.
- Preserve existing Phase 1–4.3.6 architecture, binary protocols (16B audio in, 22B video in, 46B audio out), and provider abstractions.
- Prefer small, testable changes; do not introduce unnecessary providers.
- Never fabricate or extrapolate benchmark results.
- Never hardcode API keys or commit `.env` / model weights.
- Keep all queues bounded; never silently evict completed utterances or binary audio chunks.
- Preserve cancellation, turn generation IDs, and per-session isolation.
- Never block the `asyncio` event loop (use `asyncio.to_thread()` for CPU/ONNX work).

## 5. Git Rules

- Inspect `git status` before every implementation task.
- Preserve existing user changes; never run `git reset --hard` or `git clean`.
- Never force-push or rewrite published history.
- Do not commit unless explicitly requested by the user.

## 6. Verification Commands

```bash
python -m compileall -q backend/app
pytest tests/ -q
npm --prefix frontend test
npm --prefix frontend run build
git diff --check
```

## 7. Current Next Task

**Phase 4.3.7 — Reliability, Visual Context Freshness, and Tail-Latency Investigation** (see `docs/NEXT_STEPS.md`). Do not begin until the user requests it.
