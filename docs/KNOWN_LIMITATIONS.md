# Known Limitations

1. **Cloud API Quotas & Tail Latency:**
   - Live VLM (`ZaiVLMProvider` / `GeminiVLMProvider`) and cloud LLM/ASR (`Groq`) depend on external API rate limits and upstream latency.
   - Under Phase 4.3.9 live Chrome 157 benchmarking (`Moonshine tiny_streaming` + `Groq qwen/qwen3.8-27b` + `Piper`), warm median TTFAB achieved `425.1 ms` (`< 500 ms`), while warm P95 reached `1,005.4 ms` due to cloud LLM TTFT variance.
   - If the VLM hits `HTTP 429` or quota exhaustion, `VisualContextManager` backs off and informs the user or falls back to text-only conversation rather than fabricating visual descriptions.

2. **CPU-Only Inference Serialization (M1 8 GB RAM):**
   - Local `MoonshineASRProvider` and `PiperTTSProvider` use per-call/per-synthesis locks (`_MOONSHINE_SYNTH_LOCK`, `_PIPER_SYNTH_LOCK`) so shared ONNX sessions remain thread-safe and memory stays bounded on an 8 GB Apple Silicon M1 machine. Heavy multi-session concurrency on local CPU models serializes native inference across sessions.

3. **Optional GPL-3.0-or-Later Component (`piper-tts`):**
   - `piper-tts` (`GPL-3.0-or-later`) and `moonshine-voice` (`MIT`) are isolated in `backend/requirements-local-models.txt` rather than `backend/requirements.txt`, so the core repository installs cleanly with permissive dependencies and Offline/Mock mode works without them.

4. **Visual Frame Signature Resolution:**
   - `backend/app/video/frame_signature.py` downsamples frames to `32×32` for dHash + grayscale/RGB MAD comparison. Large color/scene changes are detected immediately, while very small or subtle details rely on the periodic `VISUAL_CONTEXT_REFRESH_INTERVAL_MS` (`2000 ms`) refresh.

5. **Synthetic vs. Real Microphone Evaluation:**
   - Automated CI and stress suites (`tests/test_asr_accuracy_and_guard.py`, `tests/test_phase4_7_stress_and_resilience.py`) use deterministic/synthesized audio fixtures. Real microphone accuracy across accents/acoustics should be evaluated with `benchmarks/asr_mic_benchmark.py --manifest`.

6. **Single-Process In-Memory Session Store:**
   - `SessionManager` stores active sessions in process memory (`max_sessions=32`, idle TTL `SESSION_IDLE_TTL_S=1800` for sessions with no active WebSockets). Multi-worker horizontal scaling would require sticky WebSocket routing or an external session store.

7. **WebSocket Query-String Authentication (`?token=`):**
   - When `API_AUTH_TOKEN` and `VITE_API_AUTH_TOKEN` are set, the frontend authenticates WebSocket connections via `?token=<token>` because browser `WebSocket` constructors cannot send custom `Authorization` headers. Query-string tokens may appear in server access logs, reverse-proxy logs, or monitoring tools. For production deployments, use short-lived tokens, `Sec-WebSocket-Protocol` subprotocol negotiation, or HTTP-only session cookies, and avoid exposing long-lived credentials in local demonstrations.
