# Next Steps & Roadmap

## Phase 4.3.7 — Reliability and Latency (Next Task)

### Priority 1: Visual Context Freshness & Prompt Hygiene
- Fix stale visual descriptions being injected into non-visual follow-up prompts (observed on Turn 27 in Phase 4.3.6).
- Respect visual-context freshness and expiration (`VISUAL_CONTEXT_MAX_AGE_MS`); omit or clearly gate expired visual context when the user is not asking a visual question.
- Add regression tests for visual context lifecycle and non-visual follow-up turns.

### Priority 2: Groq TTFT Tail Variance
- Investigate Groq `qwen/qwen3.8-27b` TTFT P95 of `699.84 ms` and maximum of `1,458.97 ms` (which pushed 30-turn Chrome P95 TTFAB to `1,080.8 ms`).
- Evaluate a paid Groq tier or suitable low-jitter alternative.
- Benchmark provider options before changing the default.

### Priority 3: Burst-Fed Audio & ASR Finalization P95
- Investigate burst-fed audio and ASR finalization P95 of `223.02 ms` in automated CDP runs vs `34.39 ms` median / `60.32 ms` P95 under paced streaming.
- Validate natural real-time 32 ms audio pacing.
- Improve tail latency without sacrificing transcription accuracy.

## Phase 4.3.8 — Security and Resource Audit
- API key handling and redaction across logs/reports.
- Authentication (`API_AUTH_TOKEN`) and WebSocket origin restrictions (`ALLOWED_WS_ORIGINS`).
- Memory leaks, background task cleanup, bounded queues, and graceful shutdown under load.

## Phase 4.3.9 — Final Benchmarking
- Cold and warm latency (P50 / P95 / P99), ASR accuracy, TTFAB, TTFAS, estimated audible latency, cancellation latency, RSS memory, and failure rates.

## Phase 4.4 — Submission Preparation
- Architecture diagram, `README.md` polish, setup instructions, demo, benchmark report, `THIRD_PARTY_LICENSES.md` verification, and deployment documentation.
