# Phase 3.5 — Full Pipeline Integration & Reliability Audit

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Hardware / OS:** Apple Silicon Mac M1 (`arm64`), 8 GB RAM, CPU-only (`CPUExecutionProvider`), macOS, Python 3.13.7

---

## 1. Bugs Found & Fixes Applied

1. **Cold-load cancellation gap in `PiperTTSProvider.stream_audio()` ([tts.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/tts.py)):**
   - **Root cause:** `stream_audio()` previously awaited `_get_or_load_voice()` directly without racing `request.cancel_event`, so cancelling during a ~300–520 ms cold `PiperVoice.load()` blocked until loading completed. Also contained a redundant `lambda: None` thread call.
   - **Fix:** Raced `_get_or_load_voice()` against `request.cancel_event.wait()` via `asyncio.wait(..., FIRST_COMPLETED)` with cancellation-safe cleanup of pending tasks.
2. **Concurrent `espeak-ng` synthesis thread safety ([tts.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/tts.py)):**
   - **Root cause:** Multiple concurrent sessions share the cached `PiperVoice` instance and invoke `voice.synthesize()` inside `asyncio.to_thread()`, which calls `espeak-ng` C phonemization.
   - **Fix:** Guarded `_synthesize_piper_pcm()` with `_PIPER_SYNTH_LOCK` (`threading.Lock`), preventing concurrent `espeak-ng` global state races while keeping `cancel_event` non-blocking for cancelled coroutines.
3. **Late `asyncio.to_thread()` / superseded-turn guard in `_tts_consumer()` ([pipeline.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/backend/app/inference/pipeline.py)):**
   - **Root cause:** Cancelled `asyncio.to_thread()` awaits return immediately while the underlying worker thread may finish later; `_tts_consumer()` checked `turn.cancel_event.is_set()` but not `session.playback.is_turn_valid(turn.turn_id)`.
   - **Fix:** Added `not self._session.playback.is_turn_valid(turn.turn_id)` check alongside `turn.cancel_event.is_set()` before validating and enqueueing any chunk or `is_final` marker.

---

## 2. End-to-End Integration, Cancellation & Concurrent Session Verification

All verified in [test_phase3_5_integration.py](file:///Users/partiksuryavanshi/Documents/realtime-voice-agent/tests/test_phase3_5_integration.py):
- **End-to-end WebSocket flow (`TestClient(app)` + `/ws/video/{sid}` + `/ws/audio/{sid}?inference=1`):** Video JPEG frame ingested and selected (`selected_frames == 1`), `MockVLMProvider` deltas chunked into Piper `22050 Hz` mono `pcm_s16le` frames, `is_final=True` delivered strictly after all audio chunks, followed by `tts_completed` and clean `DELETE /api/session/{sid}`.
- **Cancellation correctness:** Verified cancellation during blocked cold Piper load (`< 0.4 s`, `0` chunks), cancellation while `asyncio.to_thread()` is blocked in `synthesize()` (late worker output never enters `OutgoingEventQueue`, `binary_audio_queue_depth == 0`, `stop_playback` + `inference_cancelled` emitted), plus existing Phase 3.2 VLM/text-queue/binary-queue/playback cancellation tests.
- **Concurrent sessions (`sess-a` and `sess-b`):** Ran 2 independent sessions simultaneously with distinct visual frames and utterances sharing `PiperTTSProvider` (`load_calls == 1`). Zero cross-session audio or visual leakage, `is_final` strictly last on both turns, and `active_count == 0` after teardown.

---

## 3. Performance & Clock Methodology (`reports/phase3_5_integration_benchmark.json`)

- **Clock methodology:** Backend stage timings use Python `time.perf_counter_ns()`. Browser-side `AudioContext` measurements use Chrome `performance.now()` monotonic timestamps (never subtracting server timestamps from browser timestamps).
- **End-to-end `MockVLM + live PiperTTS` (6 turns via `TestClient`):**
  - `vad_inference` median: `0.0084 ms` (`p95`: `0.0383 ms`, `max`: `0.0643 ms`)
  - `vlm_ttft` median (`MockVLMProvider`): `0.2496 ms`
  - `tts_ttfb` median (`PiperTTSProvider`): `23.87 ms` (`max` cold turn 1: `304.01 ms`)
  - `pipeline_first_audio_enqueue` median: `24.23 ms` (`max` cold turn 1: `304.49 ms`)
  - Cold Turn 1 `client_ttfab_ms`: `309.43 ms`; **Warm Turns 2–6 `client_ttfab_ms` median: `28.38 ms`** (`27.33–31.12 ms`)
- **Live Chrome 157 Browser Validation (`TTS_PROVIDER=piper`, `VLM_PROVIDER=mock`):**
  - Cold session (`session_398aaece09c5`): `tts_ttfb = 411.58 ms`, `pipeline_first_audio_enqueue = 413.96 ms`, `12` chunks (`87,040 B`), `sawFinalMarker = true`.
  - Warm session (`session_73e6522b3a29`): `tts_ttfb = 64.66 ms`, `pipeline_first_audio_enqueue = 66.87 ms`, `11` chunks (`86,528 B`, `22050 Hz`), `AudioContext` decode/schedule overhead `3.20 ms`.

---

## 4. Remaining Limitations

1. **End-to-end `< 500 ms` TTFAB with live cloud VLM:** While `PiperTTSProvider` achieves `23.87–64.66 ms` warm TTS TTFB, pairing it with hosted Gemini REST SSE VLM (`1,188–3,307 ms` TTFT) still exceeds `500 ms` end-to-end TTFAB. Sub-500ms end-to-end requires a faster VLM path (e.g., Gemini Live API or local/edge VLM).
2. **`asyncio.to_thread()` worker completion:** Cancelling an active Piper synthesis turn immediately stops coroutine emission and prevents late audio from entering queues, but an already-started `voice.synthesize()` C call still finishes its current ~60–120 ms clause in the background thread.
3. **`piper-tts` licensing:** `piper-tts==1.9.0` is `GPL-3.0-or-later` (documented in `THIRD_PARTY_LICENSES.md`).
