# Project Handover Guide

## 1. Project Overview
Real-Time Multimodal Voice Agent is a low-latency browser-to-backend-to-browser conversational AI system streaming live microphone audio and webcam video to a FastAPI backend and playing back synthesized speech incrementally via Web Audio API.

## 2. Problem Statement
Multimodal cloud VLMs (such as Gemini REST SSE) incur `1.5–4.2 s` time-to-first-token latency when processing audio + video frames per turn, exceeding the `< 500 ms` interactive voice-response target.

## 3. Goals & Latency Target
- **Primary target**: End-to-end browser Time to First Audio Byte (**TTFAB**) `< 500 ms` with live inference, while preserving visual understanding, multi-turn context, and `< 20 ms` barge-in interruption.
- **Current status**: Under `PIPELINE_MODE=text_first` (`MoonshineASRProvider + Groq qwen/qwen3.8-27b + PiperTTSProvider`), live Chrome 157 achieved **450.0 ms warm P50 TTFAB** (`466.1 ms` estimated audible) across 30 naturally paced turns, while **warm P95 TTFAB is 1,080.8 ms** due to Groq cloud TTFT tail variance.

## 4. Full Architecture
- **Default (`PIPELINE_MODE=multimodal`)**: Audio → VAD → `UtteranceBuffer` → `SessionInferenceCoordinator` → `VideoFrameBuffer.select_frames()` → `PersistentGeminiVLMProvider` → `SentenceClauseChunker` → `PiperTTSProvider` → 46-byte binary frames → `StreamingAudioPlayer`.
- **Experimental (`PIPELINE_MODE=text_first`)**: Audio → VAD → incremental `MoonshineStreamingSession` → `TextFirstInferenceCoordinator` (+ `VisualContextManager` cached scene + `conversation_history`) → `OpenAICompatibleTextLLMProvider` (Groq `qwen/qwen3.8-27b`) → `SentenceClauseChunker` → `PiperTTSProvider` → 46-byte binary frames → `StreamingAudioPlayer`.

## 5. Audio Pipeline
- `frontend/public/pcmChunkProcessor.js` (`AudioWorklet`) resamples microphone audio to **16 kHz mono PCM16LE** in `512`-sample (`32 ms`) chunks.
- `frontend/src/audio/audioPacket.ts` prepends a 16-byte big-endian header (`sequence`, `timestamp_us`, `payload_len`).
- `backend/app/audio/packet_parser.py` validates alignment and sequence monotonicity; `backend/app/session.py` buffers frames in a bounded `AudioQueueItem` queue (`audio_queue`).

## 6. VAD Implementation
- `backend/app/audio/vad.py`: `EnergyVAD` (default, scale `0.05`, entry `0.55`, exit `0.40`) and `SileroOnnxVAD` (`VAD_MODE=silero`, `SILERO_VAD_ONNX_PATH=models/silero_vad.onnx`).
- `backend/app/audio/state_machine.py`: `SpeechStateMachine` (`normal_confirm_frames=3`, `barge_in_confirm_frames=2`, `hangover_frames=8` = `256 ms`, `min_utterance_ms=200`).

## 7. Incremental Moonshine ASR
- `backend/app/inference/asr.py`: `MoonshineASRProvider` wraps `moonshine-voice==0.1.6` (`tiny-streaming-en`, `MIT` license).
- `MoonshineStreamingSession` feeds `float32` 16 kHz mono frames incrementally during `SpeechState.SPEECH_START` / `SPEAKING` / `ENDPOINT_PENDING` via `transcriber.create_stream(update_interval=0.25)` and `stream.add_audio()`, then calls `stream.stop()` on `SPEECH_END`.
- `_MOONSHINE_SYNTH_LOCK` protects individual C-API calls inside `asyncio.to_thread()` without locking across an entire utterance.

## 8. Groq LLM Integration
- `backend/app/inference/text_llm.py`: `OpenAICompatibleTextLLMProvider` uses a persistent `httpx.AsyncClient` keep-alive pool against `https://api.groq.com/openai/v1` (`qwen/qwen3.8-27b`).
- Handles HTTP `429` via `Retry-After` / `x-ratelimit-reset-*` header parsing and bounded exponential backoff + jitter (only when `seq == 0`, before any token is emitted), raising recoverable `TextLLMRateLimitError`.

## 9. Piper TTS Integration
- `backend/app/inference/tts.py`: `PiperTTSProvider` (`en_US-ljspeech-medium.onnx`, 22050 Hz mono PCM16LE) with singleton voice caching, `prewarm()`, and `asyncio.to_thread()` synthesis.

## 10. Video & Visual Context Pipeline
- `backend/app/video/frame_signature.py`: Pillow grayscale `32×32` dHash + MAD similarity.
- `backend/app/video/frame_buffer.py`: `VideoFrameBuffer` (capacity `12`, `4 MiB`, `5 s` max age, scene-change retention, `select_frames()`).
- `backend/app/inference/visual_context.py`: `VisualContextManager` asynchronously refreshes scene descriptions on scene changes / interval (`VISUAL_CONTEXT_REFRESH_INTERVAL_MS=2000`, `VISUAL_CONTEXT_MAX_AGE_MS=10000`).

## 11. WebSocket Communication
- `backend/app/main.py`: `/ws/audio/{session_id}` (binary audio in, JSON control + 46-byte binary TTS audio out via 3-lane `OutgoingEventQueue`) and `/ws/video/{session_id}` (22-byte header + JPEG/WebP payload).
- Binary TTS frames use a 46-byte header (`magic=VA`, `version=1`, `flags`, `turn_seq`, `request_id` UUID, `chunk_seq`, `timestamp_us`, `sample_rate`, `channels`, `encoding`, `payload_len`).

## 12. Frontend Playback
- `frontend/src/playback/streamingAudioPlayer.ts` + `playbackState.ts`: validates 46-byte headers, enforces contiguous `chunkSeq` and active `turnSeq`, schedules `AudioBufferSourceNode` on `AudioContext`, and tracks `TTFAB`, `TTFAS`, and estimated audible latency.

## 13. Cancellation & Interruption
- New utterances or barge-in call `cancel_active_turn()`, set `turn.cancel_event`, purge queued turn audio via `OutgoingEventQueue.purge_turn_audio_nowait()`, emit `stop_playback` + `inference_cancelled` on the critical lane, and advance `PlaybackStateManager` generation IDs.

## 14. Conversation History
- `TextFirstInferenceCoordinator` maintains bounded `self._history` (max 10 turns / 20 messages), snapshotted per turn into `TextLLMRequest.history`. Only finalized, non-cancelled, non-error turns are appended.

## 15. Configuration & Environment Variables
- `backend/app/inference/config.py`: `InferenceConfig.from_env()` loads `.env` (`override=False`), falls back from `TEXT_LLM_API_KEY` to `GROQ_API_KEY`, validates numeric bounds, and redacts keys in `to_safe_dict()`. See `.env.example`.

## 16. Repository Directory Structure
- `backend/app/` — FastAPI app, audio VAD/state machine, video buffer/signature, inference providers & coordinators, monitoring, playback state.
- `backend/scripts/` — Phase 4.3.3–4.3.6 reproducible benchmark and Chrome CDP scripts.
- `frontend/src/` — React UI, AudioWorklet capture, WebSocket clients, Web Audio player.
- `tests/` — Pytest suite (`122 passed, 6 skipped`).
- `benchmarks/`, `docs/`, `reports/` — Phase 1–4.3.6 scripts, reports, and JSON evidence.

## 17. Completed Phases & 18. Benchmark History
- See `docs/PROJECT_STATUS.md` and `docs/DEVELOPMENT_LOG.md`.

## 19. Important Technical Decisions
- Keep `PIPELINE_MODE=multimodal` (`PersistentGeminiVLMProvider`) as default; keep `PIPELINE_MODE=text_first` (`Moonshine + Groq Qwen + Piper`) opt-in.
- Reuse `OpenAICompatibleTextLLMProvider` for Groq rather than creating a separate Groq class.
- Pre-warm Moonshine + Piper in FastAPI `_app_lifespan` (`~315–526 ms` startup, `~306–326 MB` RSS).

## 20. Known Limitations
1. Stale visual descriptions can still be injected into non-visual follow-ups (observed on Turn 27 in Phase 4.3.6).
2. Occasional `tiny-streaming-en` phonetic misses (`"desk lamp"` → `"desk flat"`).
3. Groq free-tier 30 RPM quota and cloud TTFT tail variance (`699.84 ms` P95, `1,458.97 ms` max) keep 30-turn warm P95 TTFAB at `1,080.8 ms` (`> 500 ms`), even though warm P50 is `450.0 ms`.

## 21. Licensing Concerns
- `moonshine-voice==0.1.6` + `tiny-streaming-en`: `MIT`.
- `piper-tts`: `GPL-3.0-or-later` (kept optional; see `THIRD_PARTY_LICENSES.md`).

## 22. Next Roadmap & 23. How to Continue
- See `docs/NEXT_STEPS.md`. Start from **Phase 4.3.7**.
