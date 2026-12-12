# Phase 3 — Live Gemini + Mock TTS Validation Report

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Validation Script:** `benchmarks/phase3_live_gemini_mock_tts_benchmark.py`
- **Machine-Readable Results:** `reports/phase3_live_gemini_mock_tts.json`

---

## 1. Environment & Provider Configuration (Secrets Redacted)

Active `.env` configuration (gitignored):
```env
VLM_PROVIDER=gemini
GEMINI_API_KEY=<REDACTED>
GEMINI_MODEL=gemini-3.5-flash-lite
TTS_PROVIDER=mock
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
ELEVENLABS_MODEL_ID=eleven_flash_v2_5
ELEVENLABS_OUTPUT_FORMAT=pcm_24000
```

- **Active VLM:** `GeminiVLMProvider` (`gemini-3.5-flash-lite`, REST SSE `streamGenerateContent?alt=sse`, `x-goog-api-key` header).
- **Active TTS:** `MockTTSProvider` (`24000 Hz`, `1` channel, `pcm_s16le`, `20 ms` synthetic tone chunks + EOS marker).
- **ElevenLabs Status:** Preserved in `backend/app/inference/tts.py`, not active due to account/tier restrictions (HTTP 403 on WebSocket `/stream-input`, HTTP 402 on HTTP `/stream` for library voice).

---

## 2. Test Setup

- **Audio Input:** Real spoken English (`"Describe what is visible in front of you."`) synthesized via macOS `say` + `afconvert` to 16 kHz mono 16-bit PCM (`LEI16@16000`), chunked into 512-sample (32 ms) Phase 1 binary packets followed by 8 silent hangover packets (256 ms).
- **Visual Input:** Two 320×240 frames sent over `/ws/video/{session_id}`:
  - Frame 0 (JPEG, `100_000 us`): Red rectangle on a blue background.
  - Frame 1 (WebP, `600_000 us`): Yellow circle on a green background.

---

## 3. Live Gemini Multimodal Results (`gemini-3.5-flash-lite`)

- **Direct Multimodal Request (`audio/wav` + JPEG + WebP):**
  - **Response Text:** `"The first image shows a red square in the center of a larger blue rectangle. The second image shows a yellow circle in the center of a larger green rectangle."`
  - **Streaming Deltas:** `4` SSE chunks, `finish_reason: "STOP"`.
  - **Token Usage (`usageMetadata`):** `prompt_tokens=2244`, `candidates_tokens=32`, `total_tokens=2276`.
  - **TTFT / Total:** `3161.17 ms` / `3174.91 ms`.
  - **Mid-Stream Cancellation:** Setting `cancel_event` after chunk 1 aborted the stream after `1` chunk (`1850.94 ms` total).

---

## 4. End-to-End Pipeline Execution (Live Gemini + Mock TTS)

Executed 5 completed turns + 1 interrupted turn over FastAPI `TestClient` (`/ws/video/{sid}` + `/ws/audio/{sid}?inference=1`):
- **Turn 1 (`selected_frames=2`):** Gemini grounded response (`"The first image has a red square on a blue background, and the second image has a yellow circle on a green background."`), `usage: {prompt_tokens: 2241, candidates_tokens: 25, total_tokens: 2266}`, `2` binary TTS chunks + final marker, `client_ttfab_ms = 2226.36 ms`.
- **Turns 2–5 (`selected_frames=0`, audio-only after initial video window):** `1–4` binary TTS chunks per turn, `client_ttfab_ms` = `1323.94 ms`, `1160.52 ms`, `994.57 ms`, `1206.07 ms`.
- **Pipeline Accounting:** `completed_utterances_count=6`, `inference_turns_started=6`, `inference_turns_completed=5`, `inference_turns_cancelled=1`, `inference_errors=0`.

---

## 5. Interruption & Cancellation Results

- **Live `cancel_response` during active Gemini turn:**
  - Critical `stop_playback` and `inference_cancelled` events delivered in **`5.31 ms`** (`< 150 ms` target met).
- **Stage-level mocked interruption tests (`tests/test_inference_pipeline.py`):**
  - Verified cancellation during blocked Gemini SSE, stalled ElevenLabs producer, full `text_queue` (`maxsize=1`), new-utterance supersession, binary audio queue saturation (`audio_queue_saturated`), and session shutdown.

---

## 6. Performance Measurements

### 6.1 Live Gemini + Mock TTS (5 Completed Turns)

| Metric (Clock Domain) | Samples | Median (ms) | P95 (ms) | P99 (ms) | Max (ms) | Notes |
|---|---:|---:|---:|---:|---:|---|
| **Video Selection** (Backend `perf_counter_ns`) | 6 | 0.0017 | 0.0046 | 0.0046 | 0.0720 | Phase 2 `select_frames` |
| **Gemini VLM TTFT** (Backend `perf_counter_ns`) | 5 | 1188.24 | 1268.65 | 1268.65 | 2212.56 | **Live Gemini** |
| **Gemini VLM Total** (Backend `perf_counter_ns`) | 5 | 1193.29 | 1323.55 | 1323.55 | 2217.62 | **Live Gemini** |
| **Mock TTS TTFB** (Backend `perf_counter_ns`) | 5 | 1185.67 | 1308.50 | 1308.50 | 2209.70 | **Mock TTS** (includes waiting for 1st VLM clause) |
| **Pipeline First Audio Enqueue** (Backend `perf_counter_ns`) | 5 | 1190.82 | 1312.44 | 1312.44 | 2214.24 | Utterance completion -> 1st binary packet |
| **Client TTFAB** (Client `perf_counter`) | 5 | 1206.07 | 2045.88 | 2190.27 | 2226.36 | **Live Gemini + Mock TTS** (`first_audio_recv - last_voiced_send`) |
| **Live Cancellation Latency** (Client `perf_counter`) | 1 | — | — | — | 5.31 | `cancel_response` -> `stop_playback` + `inference_cancelled` |

### 6.2 Browser-Side Timing Instrumentation (`StreamingAudioPlayer`)
- Browser `performance.now()` metrics (`ttfabRecvMs`, `ttfapEstMs`, `cancellationLatencyMs`) are unit-tested in `frontend/tests/frontend.test.ts` (simulated `AudioContext` + fallback timer). Live interactive browser `AudioContext` playback remains unmeasured in this headless run.

---

## 7. Target Attainment & Limitations

- **TTFAB `< 500 ms` Target:** **NOT YET MET** with `gemini-3.5-flash-lite` REST SSE (`median 1206.07 ms`). Live Gemini TTFT alone (`1188.24 ms` median, `994–2212 ms` range) exceeds 500 ms before adding 256 ms VAD hangover and real TTS synthesis latency. Achieving `< 500 ms` in Phase 4 will require faster/streaming-audio VLM transport (e.g., Gemini Live `BidiGenerateContent`) and reduced endpointing/hangover latency.
- **Interruption Cancellation `< 150 ms` Target:** **MET** in `TestClient` live cancellation (`5.31 ms`) and mocked unit tests.
- **Mock TTS Limitation:** `MockTTSProvider` emits synthetic 440 Hz PCM16 tones with near-zero synthesis latency; it does not represent real ElevenLabs network/synthesis latency.
- **ElevenLabs Blocker:** Current ElevenLabs account/key returns HTTP 403 (`WebSocket upgrades are not allowed`) and HTTP 402 (`Free users cannot use library voices via the API`).
