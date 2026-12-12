# Architecture & Data Flow

**Project:** Real-Time Multimodal Voice Agent — Sub-500ms Video-to-Speech Streaming
**Primary Runtime Mode:** `PIPELINE_MODE=text_first` (multimodal `PIPELINE_MODE=multimodal` also preserved)

---

## 1. High-Level Data Flow

```text
Browser (React + TypeScript + Vite)
  ├── Mic (16 kHz mono PCM16LE, 512 samples / 32 ms, 16B header) ──▶ WS /ws/audio/{id}?inference=1
  │     └── FastAPI audio_websocket -> SessionState.audio_queue (64)
  │           └── _audio_consumer_loop:
  │                 ├── Silero/Energy VAD + SpeechStateMachine (hangover=8, min_utt=200ms)
  │                 ├── Incremental MoonshineStreamingSession (during SPEAKING)
  │                 └── CompletedUtterance -> UtteranceBuffer
  │                       └── TextFirstInferenceCoordinator:
  │                             1. Evaluate VisualContextManager cache (<=100ms wait)
  │                             2. Finalize Moonshine ASR (~32-85ms)
  │                             3. If visual query & !fresh: bounded fallback (<=3500ms)
  │                             4. Authoritative freshness check at LLM dispatch
  │                             5. Stream Groq TextLLM (qwen/qwen3.8-27b) -> SentenceClauseChunker
  │                             6. Stream Piper TTS (22050Hz PCM16LE) -> 46B "VA" frames
  │                             7. 3-lane OutgoingEventQueue (critical > normal > binary_audio)
  │                                   └── _ws_writer_loop ──▶ Browser StreamingAudioPlayer
  └── Camera (640x480 JPEG, ~2 fps, 22B header) ─────────────────▶ WS /ws/video/{id}
        └── FastAPI video_websocket -> VideoFrameBuffer (12 frames, 4MiB, 5s age, dHash+MAD)
              └── VisualContextManager.schedule_background_refresh()
                    └── Async Gemini VLM (gemini-3.5-flash-lite) -> Monotonic scene cache
```

---

## 2. Binary & JSON Protocol Contracts

1. **Client Audio In (`/ws/audio/{id}`):** 16-byte big-endian header (`uint32 sequence`, `uint64 timestamp_us`, `uint32 payload_len=1024`) + 512 little-endian `int16` samples (`1040` bytes total).
2. **Client Video In (`/ws/video/{id}`):** 22-byte big-endian header (`uint32 sequence`, `uint64 timestamp_us`, `uint16 width`, `uint16 height`, `uint8 format`, `uint8 reserved`, `uint32 payload_len`) + JPEG/WebP bytes (`<= 2 MiB`).
3. **Server Audio Out (`/ws/audio/{id}`):** 46-byte big-endian `"VA"` v1 header (`magic`, `version=1`, `flags` incl. `isFinal`, `turn_seq`, `request_id` UUID, `chunk_seq`, `timestamp_us`, `sample_rate`, `channels`, `encoding`, `payload_len`) + PCM16LE/F32LE bytes.
4. **Server JSON Control Events:** `speech_start`, `speech_end`, `short_utterance_rejected`, `barge_in`, `stop_playback`, `asr_partial`, `asr_final`, `inference_started`, `vlm_text_delta`, `vlm_completed`, `tts_started`, `tts_completed`, `inference_cancelled`, `inference_error`, `audio_overflow`, `session_error`.

---

## 3. Visual Context Lifecycle & Ordering

- **Three paths:** (1) Async background refresh on video ingestion (`VISUAL_CONTEXT_REFRESH_INTERVAL_MS=2000`, `300 ms` scene-change debounce with `_pending_scene_seq` coalescing), (2) `100 ms` `asyncio.shield` turn-start wait (`VISUAL_CONTEXT_TURN_WAIT_TIMEOUT_MS`), and (3) `3500 ms` bounded visual-query fallback (`VISUAL_QUERY_MAX_WAIT_MS`) only for `_is_visual_query()` transcripts.
- **Monotonicity & freshness:** `VisualContextManager.evaluate_visual_freshness()` is the single source of truth checking existence, generation match (`entry.generation == self._generation`), and `age_us <= VISUAL_CONTEXT_MAX_AGE_MS * 1000` at the exact moment of LLM dispatch.
