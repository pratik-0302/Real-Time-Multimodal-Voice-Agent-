# Phase 4.3.8 — Security, Resource & Production Readiness Audit

## 1. Scope & Methodology

Audited secret hygiene, FastAPI HTTP endpoints, WebSocket audio/video ingestion, configuration validation, concurrent session isolation, 50-turn memory/task stability on Apple Silicon M1 (8 GB RAM), frontend media lifecycle, and third-party dependency licensing.

## 2. Secret & Credential Audit

- **Working tree & `frontend/dist/` bundle scan**: `0` hardcoded API keys or bearer tokens found.
- **Git history scan (last 20 commits)**: `0` secrets found in repository commits.
- **`.gitignore` & `.env.example`**: `.env` and `models/` are gitignored; `.env.example` contains placeholders only; `InferenceConfig.to_safe_dict()` redacts all API keys.

## 3. Security & Configuration Findings

| ID | Severity | Finding | Fix Implemented |
| --- | --- | --- | --- |
| SEC-1 | **Medium** | `SessionManager.create_session()` had no maximum active session cap (`POST /api/session`), allowing unbounded memory growth under flood/reconnect loops. | Added `max_sessions=32` (`MAX_ACTIVE_SESSIONS`) and `SessionCapacityError` → HTTP `429` in `session.py` / `main.py`. |
| SEC-2 | **Medium** | Boolean env vars (`PREWARM_ASR`, `PREWARM_TTS`, `VISUAL_CONTEXT_REFRESH_ENABLED`) silently treated invalid strings as `False`. | Added strict `_parse_bool_env()` raising `ProviderConfigError` on invalid boolean values in `config.py`. |
| SEC-3 | **Medium** | `TEXT_LLM_BASE_URL` did not validate `http://` or `https://` URL schemes. | Added `_validate_http_url()` in `config.py` and `OpenAICompatibleTextLLMProvider.__init__()` in `text_llm.py`. |
| SEC-4 | **Low** | Double-clicking Reconnect / Start in `App.tsx` lacked a synchronous `startingRef` guard against overlapping `handleStart()` calls. | Added `startingRef` guard in `frontend/src/App.tsx`. |

### Remaining Deployment Considerations
- `API_AUTH_TOKEN` and `ALLOWED_WS_ORIGINS` are optional (unset by default for local `127.0.0.1` dev); both must be set in non-local/public deployments.
- No per-IP HTTP rate limiter is bundled; reverse proxy rate limiting is recommended for public exposure.

## 4. Resource, Concurrency & Memory Benchmark (`reports/phase4_3_8_audit_results.json`)

Measured on `macOS-27.0.1-arm64` (M1, 8 GB RAM, Python `3.13.7`) across 2 concurrent sessions and 50 consecutive turns (Mock ASR/LLM + real Piper TTS):
- **Baseline RSS (before models)**: `67.25 MB`
- **After Moonshine pre-warm**: `229.89 MB` (`+162.64 MB`)
- **After Piper pre-warm**: `295.09 MB` (`+65.20 MB`)
- **Two active sessions**: `295.45 MB`
- **After 30 turns**: `336.22 MB`
- **After 50 turns**: **`336.22 MB`** (`0.00 MB` growth from Turn 30 to Turn 50)
- **Bounds & Cleanup**:
  - `s1_turns_completed = 50`, `s2_turns_completed = 5`
  - `s1_history_len_bounded = 20` (`max = 20`), `s1_video_retained_len = 3` (`capacity = 12`)
  - `active_sessions_after_delete = 0`, **`orphan_tasks = 0`** (`1` task before, `1` task after teardown).

## 5. Dependency & Licensing Audit (`THIRD_PARTY_LICENSES.md`)

- **Permissive core stack**: FastAPI (`MIT`), Uvicorn (`BSD-3-Clause`), React (`MIT`), TypeScript (`Apache-2.0`), Pillow (`MIT-CMU`), ONNX Runtime (`MIT`), Silero VAD (`MIT`), `moonshine-voice` + `tiny-streaming-en` (`MIT`).
- **Optional TTS package vs model distinction**:
  - `piper-tts==1.9.0` is **`GPL-3.0-or-later`** (kept optional behind `TTS_PROVIDER=piper`).
  - `en_US-ljspeech-medium.onnx` voice weights are **Public Domain** (LJ Speech dataset).
  - Redistribution of a bundled binary/container with `piper-tts` installed triggers GPL-3.0 obligations; cloud TTS (`gemini`/`elevenlabs`) or `mock` avoids GPL-3.0 if required by submission rules.
