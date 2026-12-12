# Phase 4.7 — Real-World Stress Testing, End-to-End Validation & Production Reliability Report

**Repository:** `https://github.com/pratik-0302/Real-Time-Multimodal-Voice-Agent-`
**Branch:** `phase3-task2-integration`
**Environment:** Apple Silicon M1, 8 GB RAM, macOS ARM64 (`darwin`), CPU-only, Python 3.13.7, Chrome `157.0.8103.81`, Node v24.14.0, Vite `6.4.6`

---

## 1. Test Methodology & Execution Categories

All tests clearly separate **offline/mocked provider isolation**, **local real-model inference** (Moonshine Tiny Streaming + Piper `en_US-ljspeech-medium.onnx`), and **live external-provider browser E2E** (Chrome 157 + FastAPI + Gemini `gemini-3.5-flash-lite` + Groq `qwen/qwen3.8-27b`):

1. **Multi-Session Stress (`backend/scripts/phase4_7_multi_session_stress.py` → `reports/phase4_7_multi_session_stress.json`):** Real Moonshine ASR + Real Piper TTS + `TextFirstInferenceCoordinator` + `MockTextLLMProvider` (isolated from Groq rate limits) across `1, 2, 5, 10` concurrent sessions with a `MAX_SAFE_RSS_MB = 1536.0` safety guard.
2. **100-Turn Reliability (`backend/scripts/phase4_7_100turn_reliability.py` → `reports/phase4_7_100turn_reliability.json`):** 100 controlled turns mixing short, long, repeated, empty ASR, visual (fresh & expired), interrupted, and provider-failure turns with periodic `reset_audio_pipeline()` resets.
3. **Barge-In, Provider Resilience & Cleanup (`tests/test_phase4_7_stress_and_resilience.py`):** Deterministic pytest coverage of 6 barge-in scenarios, 8 provider failure modes (via `httpx.MockTransport` and scripted providers), and 5-cycle REST+WS session teardown.
4. **Chrome 157 End-to-End Validation (`backend/scripts/phase4_7_chrome_e2e.py` → `reports/phase4_7_chrome_e2e.json`):** Real React UI + FastAPI backend + live Gemini/Groq/Moonshine/Piper across all 15 user-journey steps.

---

## 2. Multi-Session Stress Results (1, 2, 5, 10 Concurrent Sessions)

| Concurrent Sessions | Wall Time (ms) | Failed Req | ASR Total P50 / Max (ms) | ASR Final P50 / Max (ms) | Piper 1st Chunk P50 / Max (ms) | Max Audio Q Depth | Peak Active Tasks | Leaked Tasks | Active Sessions End | RSS (MB) | Cancel Ack / Lock Release (ms) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 380.80 | 0 | 145.09 / 145.09 | 55.39 / 55.39 | 70.48 / 70.48 | 26 | 7 | 0 | 0 | 353.30 | 0.02 / 0.02 |
| 2 | 729.39 | 0 | 260.59 / 260.90 | 162.24 / 162.37 | 72.59 / 95.42 | 26 | 13 | 0 | 0 | 353.30 | 0.00 / 0.01 |
| 5 | 1,888.35 | 0 | 573.42 / 574.63 | 459.20 / 460.66 | 131.18 / 252.39 | 26 | 27 | 0 | 0 | 354.00 | 0.00 / 0.00 |
| 10 | 3,624.76 | 0 | 879.51 / 881.97 | 775.88 / 777.71 | 347.95 / 529.40 | 26 | 46 | 0 | 0 | 389.25 | 0.00 / 0.00 |

- **Memory safety:** Baseline RSS `66.16 MB` → after prewarm `290.39 MB` → peak at 10 concurrent sessions `389.25 MB` (well within `1536.0 MB` guard).
- **Concurrency model honesty:** Sessions interleave cleanly at the asyncio and per-C-call level, but native ONNX calls inside a shared model instance are serialized by `_MOONSHINE_SYNTH_LOCK` and `_PIPER_SYNTH_LOCK`. Consequently, `wall_time_ms` and `asr_finalization_ms` scale linearly with concurrency (`55.39 ms` at 1 session → `775.88 ms` at 10 sessions) rather than executing in true CPU-parallelism.

---

## 3. 100-Turn Long-Running Session Reliability

- **Turn Mix (`100` total):** `75` normal/visual/short/long turns, `10` empty ASR turns, `10` interrupted turns, `5` injected provider failures, plus `reset_audio_pipeline()` every 25 turns.
- **Turn Accounting:** `metrics_turns_started = 100`, `metrics_turns_completed = 85` (`75 + 10` empty ASR), `metrics_turns_cancelled = 10`, `metrics_inference_errors = 5` (`85 + 10 + 5 = 100`).
- **Completed Turn Latency (`n = 75`, real Piper TTS + controlled ASR/LLM):**
  - **P50:** `84.36 ms`
  - **P90:** `133.67 ms`
  - **P95:** `136.41 ms`
  - **P99:** `141.84 ms`
  - **Max:** `144.00 ms`
- **Memory & Invariants:**
  - RSS: `66.02 MB` start → `161.41 MB` prewarm → `253.91 MB` at Turn 50 → `253.91 MB` at Turn 100 → `253.91 MB` after teardown (`0.00 MB` growth from Turn 50 to Turn 100).
  - `stale_audio_after_cancel = 0`, `stale_visual_injected = 0`, `max_history_len = 20`, `utterance_queue_depth_end = 0`, `audio_queue_depth_end = 0`, `leaked_tasks = 0`, `active_sessions_end = 0`.

---

## 4. Barge-In, Cancellation & Provider Resilience (`tests/test_phase4_7_stress_and_resilience.py`)

All **6** tests passed (`1.31 s`):
- **Barge-in stress:** Interrupt before TTS starts, interrupt during 1st Piper sentence, interrupt during later sentence, 3 rapid back-to-back barge-ins, immediate follow-up turn completion, and `_PIPER_SYNTH_LOCK` confirmed free.
- **Provider resilience:**
  - Groq HTTP 429 (`OpenAICompatibleTextLLMProvider`): bounded to `1 + 2 = 3` attempts (no request storm), raises `TextLLMRateLimitError` without leaking `api_key`.
  - Groq timeout (`ReadTimeout`), network disconnect (`ConnectError`), invalid credentials (`401`): raise `TextLLMTimeoutError` / `TextLLMError` without leaking secrets.
  - Gemini timeout (`ReadTimeout`) & malformed SSE (`data: {not valid json`): raise `VLMTimeoutError` / `VLMError` without leaking `gemini_api_key`.
  - Coordinator recovery: recovers cleanly after `ASRError`, `TextLLMTimeoutError`, and `TTSError`, completing the next turn normally.
- **Resource cleanup (5 REST + audio/video WS cycles):** `playback.is_playing` resets to `False`, `audio_queue.qsize() == 0`, and `session_manager.active_count` returns to baseline (`0`).

---

## 5. Chrome 157 End-to-End Browser Validation (`reports/phase4_7_chrome_e2e.json`)

Executed against live `uvicorn` (`127.0.0.1:8000`) + `vite` (`127.0.0.1:5173`) with real Moonshine, Gemini `gemini-3.5-flash-lite`, Groq `qwen/qwen3.8-27b`, and Piper TTS:

| Steps | Scenario | Measured Result |
|---|---|---|
| 1–3 | Start session, mic + camera enabled | `audioOpen: true`, `videoOpen: true`, `mic-1` + `cam-1` active |
| 4–5 | Normal question + streamed audio | `tts_completed` (`turn_001`, 3 chunks), `asr_finalization_ms: 64.98 ms`, `groq_ttft_ms: 337.34 ms`, `tts_synthesis_ttfb_ms: 90.56 ms`, server `first_audio_enqueue_ms: 495.08 ms`, `binaryFramesRx: 4` (browser `firstAudioRxMs: 4395.6 ms` from page load vs `send_start_ms: 3103.9 ms`) |
| 6–8 | Camera question + scene change (`BLUE SQUARE` → `RED CIRCLE`) | `visual_context_source: "on_demand_refresh"`, `visual_on_demand_refresh_ms: 1715.12 ms`, `visual_context_fresh_at_llm_dispatch: true`, `groq_ttft_ms: 136.16 ms`, `tts_completed` (`turn_002`, 26 chunks) |
| 9–10 | Interrupt spoken output + follow-up | `inference_cancelled` (`turn_003`, `e2e_barge_in`), `stop_playback` (`turn_002`), follow-up `turn_004` `tts_completed` (`groq_ttft_ms: 676.43 ms`, `first_audio_enqueue_ms: 773.92 ms`) |
| 11–12 | Mid-session mic & camera hot-swap | `mic-1` → `mic-2`, `cam-1` → `cam-2`, `tracksStopped: 2` |
| 13 | Unexpected camera track `ended` event | Recoverable notice displayed (`hasNotice: true`) |
| 14 | WebSocket disconnect & reconnect | `Reconnect Session` shown (`hadReconnectButton: true`), `audioOpenAfterReconnect: true` |
| 15 | End session cleanup | `active_sessions: 0`, `audioContextsClosed: 8`, `tracksStopped: 5` (see Bug #1 below) |

*Note on browser audible onset:* In headless/automated Chrome CDP without a physical speaker hardware loopback, `firstAudioRxMs` and `tts_started` are directly measured on the browser monotonic clock, while actual acoustic speaker onset is inferred from `AudioContext.baseLatency` scheduling (tested in `frontend/tests/frontend.test.ts`).

---

## 6. Bugs Found & Fixed in Phase 4.7

1. **Bug: Unexpected device `ended` event left capture controller unstopped (`frontend/src/App.tsx`)**
   - **Reproduction:** In Chrome E2E Step 13 (`13_device_disconnect_notice`), dispatching `ended` on `cam-2` left `tracksStopped = 5` vs `tracksCreatedCount = 6` at session end because `App.tsx` cleared `videoCapRef.current = null` without calling `createdCap?.stop()` (and similarly for `audioCapRef` on mic `ended`, leaving its `AudioContext` / `AudioWorkletNode` open until `Stop Session`).
   - **Root cause:** `onEnded` callbacks in `startCameraIntoSession`, `handleSelectAudioDevice`, and `handleStart` updated UI state without stopping the dead capture controller.
   - **Fix:** Updated all 4 `onEnded` handlers in `frontend/src/App.tsx` to invoke `stop()` on the ended capture controller and clear `stopAudioCapture` / `stopVideoCapture`.
   - **Verification:** Re-verified via `npm --prefix frontend test` (`21 passed`) and `npm --prefix frontend run build` (`tsc && vite build`).

---

## 7. Remaining Limitations

1. **Native ONNX serialization:** `_MOONSHINE_SYNTH_LOCK` and `_PIPER_SYNTH_LOCK` serialize native inference across sessions; scaling beyond ~2–5 concurrent low-latency sessions on one process requires multi-worker processes or per-worker model replicas (trading ~250–300 MB RAM per worker).
2. **External cloud latency & free-tier rate limits:** Live end-to-end latency remains sensitive to Groq TTFT variance (`136.16 ms`–`676.43 ms` observed in Chrome E2E) and Gemini VLM refresh latency (`1,715.12 ms` on-demand refresh).
3. **Piper licensing:** `piper-tts` remains optional (`GPL-3.0-or-later`) and is not bundled into the repository.
