# Next Steps & Roadmap

## Phase 4.3.7 — Reliability and Latency (Completed)
- Fixed stale visual context exclusion (`VISUAL_CONTEXT_MAX_AGE_MS=5000`), scene-change invalidation, Groq stage instrumentation, and 32 ms paced ASR benchmarking (see `docs/phase4_3_7_context_and_latency.md`).

## Phase 4.3.8 — Security and Resource Audit (Completed)
- Implemented session cap (`MAX_ACTIVE_SESSIONS`), strict boolean/URL validation, `startingRef` guard, and verified 50-turn memory stability & licensing (see `docs/phase4_3_8_security_resource_audit.md`).

## Phase 4.3.9 — Final Benchmarking (Completed)
- Certified 50-turn live Chrome 157 (`425.1 ms` warm P50 TTFAB, `1,005.4 ms` warm P95 TTFAB), 30-prompt ASR WER/CER (`14.75%`/`10.59%`), Piper TTS, 20-turn cancellation, and fault recovery (see `docs/phase4_3_9_final_benchmark_report.md`).

## Phase 4.4.1A — Light-Theme Voice-First Frontend Redesign (Completed)
- Redesigned frontend with light theme, animated orb/waveform, deduplicated conversation panel, camera preview with freshness badge, collapsible session metrics, and accessible settings modal (see `docs/phase4_4_1a_frontend_redesign.md`). Verified in Chrome 157 across `1440px`, `1280px`, `768px`, and `390px` with zero horizontal overflow.

## Phase 4.4.2 — Reliable Visual Context & Refresh Observability (Completed)
- Implemented bounded `100 ms` `asyncio.shield` wait for in-flight visual refreshes, generation-based stale overwrite protection, structured refresh logging, and `SessionMetrics` counters/timings (see `docs/phase4_4_2_visual_context_reliability.md`).

## Phase 4.4.3 — Multimodal Reliability, Visual Context Correctness & Latency Optimization (Completed)
- Fixed freshness metric inconsistency at LLM dispatch, added per-turn tracing, `VISUAL_QUERY_MAX_WAIT_MS=1500`, `300 ms` scene debounce, failure recovery tests, and Groq TTFT optimization (`qwen/qwen3.8-27b`, see `docs/phase4_4_3_multimodal_reliability_latency.md`).

## Phase 4.5 — Complete Module-by-Module Code Audit (Completed)
- Completed full backend and frontend audit (`docs/MODULE_BY_MODULE_AUDIT.md`, `docs/ARCHITECTURE_AND_DATA_FLOW.md`) and fixed confirmed lifecycle, validation, and concurrency bugs.

## Phase 4.6 — Inference Concurrency, Playback Lifecycle & Live Device Reliability (Completed)
- Implemented Piper `stop_flag` mid-utterance cancellation, `StreamingAudioPlayer` -> `AudioSocketClient` `playback_started`/`playback_ended` synchronization, `reset_audio_pipeline()` playback reset, and active-session mic/camera hot-swapping with `initialSequence` continuity (`reports/phase4_6_benchmarks.json`).

## Phase 4.7 — Real-World Stress Testing, 100-Turn Reliability & Chrome E2E Validation (Completed)
- Validated 1/2/5/10-session stress (`389.25 MB` peak RSS), 100-turn reliability (`0` leaked tasks/stale frames), barge-in & 8 provider failure modes (`tests/test_phase4_7_stress_and_resilience.py`), and 15-step Chrome 157 E2E (`docs/PHASE_4_7_STRESS_TEST_REPORT.md`). Fixed `onEnded` capture controller cleanup in `frontend/src/App.tsx`.

## Phase 4.4 & Final Submission Hardening (Completed)
- Clean-clone Offline/Mock defaults in `.env.example`, optional `backend/requirements-local-models.txt`, actionable prewarm errors, idle-session TTL cleanup (`SESSION_IDLE_TTL_S`), optional frontend `VITE_API_AUTH_TOKEN`, `.github/workflows/ci.yml`, `README.md` setup/benchmark polish, `docs/FINAL_SUBMISSION_AUDIT.md`, `docs/FINAL_SUBMISSION_CHECKLIST.md`, and `docs/KNOWN_LIMITATIONS.md`.
