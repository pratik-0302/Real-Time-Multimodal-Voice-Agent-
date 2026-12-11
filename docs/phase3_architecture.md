# Phase 3 Architecture — Pipelined Multimodal Inference (VLM + TTS)

- **Project:** Real-Time Multimodal Voice Agent — Sub-500ms Video-to-Speech Streaming
- **Status:** Final Revised Architecture Specification (Pre-Implementation)
- **Hardware Profile:** Apple Silicon M1, 8 GB RAM, macOS, no NVIDIA GPU (hosted async inference via `httpx` / `websockets`)

---

## 1. End-to-End Pipeline Overview

```text
Browser Mic + Webcam
   │  (Phase 1: 16-byte PCM -> /ws/audio | Phase 2: 22-byte JPEG/WebP -> /ws/video)
   ▼
UtteranceBuffer (bounded asyncio.Queue, maxsize=16)
   │
   ▼  SessionInferenceCoordinator (dedicated utterance-dispatch loop; supersedes active turn)
   ├──► 1. Visual Context: SessionState.select_visual_context(start_us, end_us, max_frames=4)
   ├──► 2. Validation & Packaging: PCM16 reconstruction -> 44-byte WAV + chronological frames
   │       (raw size limits + Base64 serialized JSON request size limit)
   ├──► 3. VLM Streaming: GeminiVLMProvider (streamGenerateContent?alt=sse)
   │         │  (incremental text_delta)
   │         ▼  [Sentence/clause chunker -> bounded text_queue (maxsize=32)]
   ├──► 4. TTS Streaming: ElevenLabsTTSProvider (wss://.../stream-input?output_format=pcm_24000)
   │         │  (BOS init message sent before text deltas; raw 24 kHz pcm_s16le chunks)
   │         ▼
   └──► 5. Multiplexed Outbound Queue -> single _ws_writer_loop on /ws/audio/{session_id}
             ├── Critical JSON lane (stop_playback, barge_in, inference_cancelled, errors)
             ├── Normal JSON lane (inference_started, vlm_text_delta, vlm_completed, tts_*)
             └── Binary Audio lane (FIFO backpressure; 46-byte versioned header + pcm_s16le)
                   │
                   ▼
             Browser AudioSocketClient -> StreamingAudioPlayer (Web Audio API AudioContext)
```

---

## 2. Provider Choices & Rationale

### 2.1 VLM Provider: Google Gemini (Configurable, Default `gemini-2.5-flash`)
- **Interface:** `VLMProvider` ABC in `backend/app/inference/vlm.py` (`GeminiVLMProvider`, `MockVLMProvider`).
- **Endpoint:** `POST https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse` using `httpx.AsyncClient` and header `x-goog-api-key: $GEMINI_API_KEY` (never placed in URL query strings).
- **Verified Capabilities:** `gemini-2.5-flash` natively accepts multimodal `contents[].parts[]` containing `inlineData` for both `audio/wav` and `image/jpeg` / `image/webp` in one request and streams incremental text via SSE `data:` JSON frames (`candidates[0].content.parts[*].text`) with `usageMetadata` (`promptTokenCount`, `candidatesTokenCount`, `totalTokenCount`) reported on completion.
- **Configuration:**
  - `VLM_PROVIDER` (`mock` | `gemini`, default `mock`)
  - `GEMINI_API_KEY`
  - `GEMINI_MODEL` (default `gemini-2.5-flash`)
  - `GEMINI_TIMEOUT_S` (default `15.0`)

### 2.2 TTS Provider: ElevenLabs Streaming WebSocket (Primary)
- **Interface:** `TTSProvider` ABC in `backend/app/inference/tts.py` (`ElevenLabsTTSProvider`, `MockTTSProvider`). No dependency on OpenAI TTS models.
- **Endpoint:** `wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id={model_id}&output_format={output_format}` using `websockets` (header `xi-api-key: $ELEVENLABS_API_KEY`).
- **Required Initialization Handshake:** Immediately after connecting, `ElevenLabsTTSProvider` sends the required Beginning-Of-Stream (BOS) configuration message before any VLM text deltas are forwarded:
  ```json
  {
    "text": " ",
    "voice_settings": {
      "stability": 0.5,
      "similarity_boost": 0.8
    },
    "xi_api_key": "<ELEVENLABS_API_KEY>"
  }
  ```
- **Streaming Behavior:**
  - `output_format=pcm_24000` (configurable, e.g. `pcm_16000`) returns base64-encoded raw 16-bit signed little-endian mono PCM (`pcm_s16le`) chunks with no container header.
  - Incremental text segments are sent with `{"text": "<segment>", "try_trigger_generation": true}`; end-of-stream is signaled with `{"text": ""}`.
  - Closing the upstream WebSocket immediately aborts synthesis on cancellation.
- **Configuration:**
  - `TTS_PROVIDER` (`mock` | `elevenlabs`, default `mock`)
  - `ELEVENLABS_API_KEY`
  - `ELEVENLABS_VOICE_ID`
  - `ELEVENLABS_MODEL_ID` (default `eleven_flash_v2_5`)
  - `ELEVENLABS_OUTPUT_FORMAT` (default `pcm_24000`)

---

## 3. Input Validation & Packaging Rules

Before calling `VLMProvider.stream_response()`:
1. **PCM Packet Reconstruction:** Concatenate `CompletedUtterance.frames` payloads, verify non-empty audio, even byte count (`len % 2 == 0` for `pcm_s16le`), `sample_rate == 16000`, and `len(pcm_bytes) <= MAX_VLM_AUDIO_BYTES` (default `2 * 1024 * 1024`).
2. **WAV Wrapping:** Prepend a standard 44-byte RIFF/WAVE PCM16 mono header (`16000 Hz`, `1` channel, `16` bits/sample) in memory without disk I/O.
3. **Visual Frame Validation:** Verify `select_visual_context()` frames are non-decreasing in `timestamp_us` (chronological), `encoding in ("jpeg", "webp")`, and each frame `<= MAX_VLM_IMAGE_BYTES` (default `1 * 1024 * 1024`). Empty visual context (`0` frames) is handled gracefully as audio-only multimodal input.
4. **Raw & Base64-Serialized Request Size Limits:**
   - Enforce raw media limit: `len(wav_bytes) + sum(len(img) for img in frames) <= MAX_VLM_TOTAL_RAW_BYTES` (default `6 * 1024 * 1024`).
   - Enforce actual compact JSON UTF-8 serialized request limit: serialize the full request payload (including `systemInstruction`, prompt, and Base64 `inlineData` parts) with `json.dumps(..., separators=(",", ":"), ensure_ascii=False)` and verify `serialized_bytes <= MAX_VLM_SERIALIZED_REQUEST_BYTES` (default `12 * 1024 * 1024`). Only non-scene-change frames are trimmed chronologically; if the request remains oversized with no removable non-scene-change frames, raise `VLMValidationError`.

---

## 4. Multiplexed Outbound WebSocket & Event Schemas

`/ws/audio/{session_id}` uses a **single `_ws_writer_loop`** draining a **3-lane bounded `MultiplexedOutgoingQueue`**:

| Priority | Lane | Maxsize | Overflow / Backpressure Policy | Contents |
|---|---|---:|---|---|
| 1 (Highest) | `critical` JSON | 32 | Raise `CriticalEventQueueFullError` -> fail session | `barge_in`, `stop_playback`, `session_error`, `audio_overflow`, `utterance_overflow`, `inference_cancelled`, `inference_error` |
| 2 | `normal` JSON | 128 | Evict oldest `normal` item | `speech_start`, `speech_end`, `stream_discontinuity`, `inference_started`, `vlm_text_delta`, `vlm_completed`, `tts_started`, `tts_completed` |
| 3 | `binary_audio` | 64 chunks, 512 KiB, 8,000 ms | **Never evict individual chunks.** Apply FIFO backpressure (`await put` up to configurable `AUDIO_BACKPRESSURE_TIMEOUT_S`, default `0.5` s); if still saturated, cancel the entire active turn (`stop_playback` + `inference_cancelled`/`inference_error` on `critical` lane) and purge queued chunks for that turn. Instrument `binary_audio_backpressure_waits`, `binary_audio_saturation_cancellations`, `binary_audio_queue_depth`, and `binary_audio_queue_bytes`. | Versioned 46-byte header + raw TTS PCM payload |

### 4.1 JSON Control & Inference Events
Every Phase 3 JSON event includes `session_id`, `turn_id`, `turn_seq`, and `request_id` (UUID4 string):
- `inference_started`: `{type, session_id, turn_id, turn_seq, request_id, utterance_id, last_voiced_timestamp_us, selected_frames, visual_payload_bytes, server_ns}`
- `vlm_text_delta`: `{type, session_id, turn_id, turn_seq, request_id, delta, seq, server_ns}`
- `vlm_completed`: `{type, session_id, turn_id, turn_seq, request_id, text, finish_reason, usage, server_ns}` (`usage` is `null` if provider omits token counts)
- `tts_started`: `{type, session_id, turn_id, turn_seq, request_id, encoding, sample_rate, channels, server_ns}`
- `tts_completed`: `{type, session_id, turn_id, turn_seq, request_id, total_chunks, server_ns}`
- `inference_cancelled`: `{type, session_id, turn_id, turn_seq, request_id, reason, server_ns}`
- `inference_error`: `{type, session_id, turn_id, turn_seq, request_id, stage, error, server_ns}`
- Client → Server cancellation: `{type: "cancel_response", turn_id?: string, reason?: string}`

### 4.2 Versioned Binary Audio Protocol (Server → Client, 46-Byte Header)
All multi-byte fields are big-endian (`>`), struct format `>2sBBI16sIQIBBI` (`46` bytes):

| Offset | Size | Type | Field | Description |
|---|---:|---|---|---|
| 0 | 2 | `2s` | `magic` | `b"VA"` (`0x5641`) |
| 2 | 1 | `uint8` | `version` | Protocol version `1` |
| 3 | 1 | `uint8` | `flags` | Bit `0`: `1` = end-of-stream (`is_final`), `0` = audio chunk |
| 4 | 4 | `uint32` | `turn_seq` | Monotonic per-session turn counter (`1, 2, ...`) |
| 8 | 16 | `16s` | `request_uuid` | 128-bit UUID4 bytes (collision-safe `request_id`) |
| 24 | 4 | `uint32` | `chunk_seq` | 0-based per-turn audio chunk sequence |
| 28 | 8 | `uint64` | `timestamp_us` | Server monotonic chunk timestamp (`perf_counter_ns() // 1000`) |
| 36 | 4 | `uint32` | `sample_rate` | Audio sample rate in Hz (e.g., `24000`) |
| 40 | 1 | `uint8` | `channels` | Channel count (`1` = mono) |
| 41 | 1 | `uint8` | `encoding_code` | `1 = pcm_s16le`, `2 = pcm_f32le` |
| 42 | 4 | `uint32` | `payload_len` | Payload byte length |
| 46 | N | `bytes` | `payload` | Raw audio bytes matching `encoding_code`, `sample_rate`, `channels` |

### 4.3 Binary Framing Semantics & Validation Rules
- **Contiguous Chunk Sequences & Final Audio Marker Semantics:** Chunks within a turn must arrive with strictly contiguous `chunk_seq` (`0, 1, ..., N - 1`). Duplicates (`chunk_seq < expected_chunk_seq`) and gaps (`chunk_seq > expected_chunk_seq`) are rejected. End-of-stream is signaled by a dedicated frame with `flags & 0x01 == 1`, `payload_len == 0`, and `chunk_seq == N` (`expected_chunk_seq`). Any audio frame arriving after the final marker is rejected.
- **Supported Formats & Encoding-Specific Alignment:**
  - Supported sample rates: `{16000, 22050, 24000, 44100, 48000}` Hz.
  - Supported channel counts: `{1, 2}`.
  - Alignment: for `encoding_code == 1` (`pcm_s16le`), every non-final frame must satisfy `payload_len > 0` and `payload_len % (2 * channels) == 0`; for `encoding_code == 2` (`pcm_f32le`), `payload_len > 0` and `payload_len % (4 * channels) == 0`.
- **Payload-Length & Protocol-Version Validation:** Both backend serializer and frontend parser must enforce:
  1. `total_bytes >= 46`
  2. `magic == b"VA"`
  3. `version == 1` (reject unsupported protocol versions explicitly)
  4. `payload_len == total_bytes - 46` and `payload_len <= MAX_TTS_BINARY_PAYLOAD_BYTES` (`256 * 1024`)
  5. Supported `sample_rate`, `channels`, and `encoding_code in (1, 2)`
  6. Non-final frames have `payload_len > 0`; final frames (`flags & 0x01 == 1`) have `payload_len == 0`.

---

## 5. Cancellation Ownership, Supersession & Stale Playback Prevention

- **Owner:** `SessionInferenceCoordinator` (1:1 with `SessionState`).
- **Decoupled Dispatch Loop:** `SessionInferenceCoordinator` runs a dedicated utterance-consumer loop (`await session.consume_utterance()`) independent of the active inference `asyncio.Task`. Therefore, new completed utterances are received immediately even while an older inference task is still streaming VLM or TTS.
- **Turn Supersession:** When a new `CompletedUtterance` arrives while a previous turn is active:
  1. Coordinator immediately marks the previous turn cancelled (`prev_cancel_event.set()`, `PlaybackStateManager.cancel_active_turn(reason="superseded_by_new_utterance")`), adds `prev_request_id` to `cancelled_requests` (`maxlen=128`), and enqueues `stop_playback` + `inference_cancelled` on the **critical** lane.
  2. Coordinator purges any queued `binary_audio` frames matching `(prev_turn_seq, prev_request_uuid)` from `MultiplexedOutgoingQueue`.
  3. Coordinator cancels `prev_task` (aborting `httpx` SSE / ElevenLabs WebSocket) and immediately starts the new turn's `asyncio.Task` without waiting for remote socket close.
- **Other Cancellation Triggers:** `barge_in` from VAD, client `cancel_response`, `session.reset()`, `session_delete`, or `binary_audio` backpressure saturation follow the same ownership path.
- **Browser Enforcement:** `PlaybackStateController` drops any binary or JSON event whose `turn_id` or `request_id` is cancelled or non-active, and immediately stops all scheduled `AudioBufferSourceNode`s.

---

## 6. Latency Instrumentation (Monotonic Clocks)

- **Browser Timeline (`performance.now()`, same clock — zero cross-clock subtraction):**
  - Anchored to `last_voiced_sample_ms` (from the browser's capture timestamp on the last voiced audio packet, echoed in `inference_started.last_voiced_timestamp_us`).
  - Tracked as **three separate metrics**:
    1. `first_audio_received_ms` (`TTFAB_recv = first_audio_received_ms - last_voiced_sample_ms`)
    2. `first_audio_scheduled_ms` (`first_audio_scheduled_ms - last_voiced_sample_ms`)
    3. `estimated_first_audible_ms` (`first_audio_scheduled_ms + outputLatencyMs`, using `audioCtx.outputLatency * 1000` when supported, else `baseLatency * 1000` fallback, with `latency_source` recorded; `TTFAP_est = estimated_first_audible_ms - last_voiced_sample_ms`)
- **Server Timeline (`time.perf_counter_ns()`):**
  - Tracks `utterance_completed_ns`, `visual_selection_ns`, `vlm_start_ns`, `vlm_first_token_ns`, `vlm_complete_ns`, `tts_start_ns`, `tts_first_chunk_ns`, `first_audio_byte_sent_ns`, `response_complete_ns`, `selected_frames_count`, `visual_payload_bytes`, and provider-reported `usage` (`None` when unavailable).

---

## 7. Backward Compatibility & Testing Strategy

- **Phase 1 & Phase 2 Compatibility:** Upstream 16-byte audio packets, 22-byte video packets, `EnergyVAD`/`SileroOnnxVAD`, `UtteranceBuffer`, `VideoFrameBuffer`, and `select_frames()` remain unchanged. Phase 4 is not implemented in Phase 3.
- **Test Strategy (Mocked Providers + Optional Env-Gated Live Tests):**
  - **Backend:** VLM/TTS contracts, ElevenLabs BOS init handshake ordering, PCM16 reconstruction & WAV wrapping, raw + Base64 serialized request size limits, chronological frame validation, empty visual context, streaming text→TTS pipelining, 46-byte binary framing & final marker `chunk_seq`, **binary queue saturation -> full turn cancellation without chunk eviction**, **new-utterance supersession during active inference**, **cancellation during active WebSocket sending**, **malformed binary headers** (bad magic, unsupported version, truncated header, `payload_len` mismatch, unaligned PCM16), timeouts, provider errors, client disconnect, session deletion, and metrics.
  - **Frontend:** 46-byte binary header parser & malformed header rejection, `request_uuid`/`turn_seq` validation, **missing audio chunk (`chunk_seq` gap) detection**, `AudioContext` scheduling/buffering, separate `first_audio_received_ms` / `first_audio_scheduled_ms` / `estimated_first_audible_ms` metrics, end-of-stream, cancellation flush, and resource cleanup.
