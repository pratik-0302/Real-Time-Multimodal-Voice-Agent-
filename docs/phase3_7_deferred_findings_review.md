# Phase 3.7 — Deferred Findings Resolution & Production Readiness Audit

- **Date:** 2026-12-11
- **Branch:** `phase3-task2-integration`
- **Scope:** Resolution and triage of all 11 deferred findings from Phase 3.6 (`docs/phase3_6_comprehensive_code_review.md`)

---

## 1. Classification Summary of the 11 Deferred Findings

| # | Finding | Orig. Severity | Classification | Status in Phase 3.7 | Regression Risk |
|---|---|---|---|---|---|
| 1 | `AudioWorklet` URL (`new URL("./audioWorklet.ts", import.meta.url)`) broken in Vite production build | Medium | **Must fix before submission** | **FIXED** (`frontend/public/pcmChunkProcessor.js` + `audioCapture.ts`) & verified in Chrome 157 `vite preview` | Low |
| 2 | Missing API/WebSocket auth, Origin checks, and `/metrics` session ID exposure | Medium | **Must fix before submission** (configurable) | **FIXED** (`API_AUTH_TOKEN`, `ALLOWED_WS_ORIGINS`, `EXPOSE_METRICS_SESSION_IDS` in `main.py`) | Low |
| 3 | Per-session `ort.InferenceSession` allocation in `SessionManager._create_vad()` | Medium | **Must fix before submission** | **FIXED** (shared `_silero_ort_session` in `session.py`) | Low |
| 4 | Helper-task leaks on external cancellation (`put_binary_audio`, `GeminiVLMProvider`, `GeminiTTSProvider`) | Medium | **Must fix before submission** | **FIXED** (`try...finally` cleanup in `main.py`, `vlm.py`, `tts.py`) | Low |
| 5 | Double-counted capacity + memory eviction metrics & stale eviction before signature validation | Low | **Must fix before submission** | **FIXED** (`frame_buffer.py`: signature validated first; single eviction counter per victim) | Low |
| 6 | Missing `python-dotenv` in `backend/requirements.txt` | Low | **Must fix before submission** | **FIXED** (`backend/requirements.txt` & `THIRD_PARTY_LICENSES.md`, `BSD-3-Clause`) | None |
| 7 | `AudioContext` leaked on React unmount (`App.tsx`) & pre-open WebSocket close hanging `connect()` | Medium / Low | **Must fix before submission** | **FIXED** (`useEffect` cleanup in `App.tsx`; `settled` reject on `onclose` in `audioSocket.ts`/`videoSocket.ts`) | Low |
| 8 | No automatic WebSocket reconnection on mid-session drop | High | **Safe to defer** | Deferred: requires stateful session-resume protocol; silent reconnect would corrupt sequence/VAD continuity | High if rushed |
| 9 | `tts_completed` JSON drains before `binary_audio` in `OutgoingEventQueue` | Medium | **Safe to defer** | Deferred: intentional priority design; `StreamingAudioPlayer` uses binary `isFinal` marker, not `tts_completed` | Medium |
| 10 | `playback_started` / `playback_ended` client events unused; unconsumed audio on disconnect; second hard-overflow edge case | Medium | **Safe to defer** | Deferred: `is_turn_valid` + `cancelTurn` handle barge-in without round-trip; `backpressure_close` closes WS on first hard overflow | Medium |
| 11 | Gradual multi-frame scene transitions (`0.025 <= mad < 0.08`), dead negative-phase branch in `PcmResamplerChunker`, and `GPL-3.0-or-later` `piper-tts` optional license | Low / Policy | **Requires challenge-manager clarification** | Visual filtering preserved per Phase 2 benchmark; `piper-tts` is optional behind `TTS_PROVIDER=piper` | Low |

---

## 2. Verification Results

- **Python compile (`python -m compileall -q backend/app`):** Passed (`exit 0`).
- **Offline backend tests (`pytest tests/ -q`):** **`95 passed, 4 skipped`** (9 warnings). Includes `tests/test_phase3_7_hardening.py` (auth, origin, metrics redaction, Silero session reuse, VideoFrameBuffer validation/metrics).
- **Live Piper tests (`RUN_LIVE_TTS_TESTS=1 pytest tests/ -k "piper" -v`):** **`6 passed`** (93 deselected).
- **Frontend tests (`npm --prefix frontend test`):** **`15 passed, 0 failed`** (includes `pcmChunkProcessor.js` syntax/existence check).
- **Frontend production build (`npm --prefix frontend run build`):** Passed (`tsc && vite build`, 37 modules, `449ms`; `dist/pcmChunkProcessor.js` emitted).
- **Live Chrome 157 Production Preview Smoke Test (`vite preview` on `http://127.0.0.1:4173`):** `workletLoaded: true`, `nodeCreated: true`, `error: null`.

---

## 3. Readiness Decision

- **Ready for Phase 4.2 (Latency Optimization):** **YES.** All 7 "Must fix before submission" items are resolved and verified, including the production `AudioWorklet` loading bug in Chrome 157 and configurable security controls.
- **Ready for Final Challenge Submission:** **NOT YET** until Phase 4.2 reduces end-to-end TTFAB below the `< 500 ms` target (currently `1,188–3,307 ms` when using hosted Gemini REST VLM, vs `28.38 ms` warm local Piper + `MockVLM`), and challenge-manager confirmation is obtained if optional `piper-tts` (`GPL-3.0-or-later`) is enabled.
