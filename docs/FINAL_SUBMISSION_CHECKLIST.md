# Final Submission Checklist (Human Live-Demo Verification)

1. **Clean Environment Check (Offline/Mock Mode):**
   - [ ] `python3 -m venv .venv && .venv/bin/pip install -r backend/requirements.txt`
   - [ ] `npm --prefix frontend ci`
   - [ ] `cp .env.example .env`
   - [ ] Start backend (`PYTHONPATH=backend .venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8000`) and verify `GET /health` returns `200 OK`.
   - [ ] Start frontend (`npm --prefix frontend run dev -- --host 127.0.0.1 --port 5173`) and open `http://127.0.0.1:5173/` in Chrome.

2. **Live Multimodal Demo Check (Optional, requires API keys & local models):**
   - [ ] Install optional models: `.venv/bin/pip install -r backend/requirements-local-models.txt`
   - [ ] Ensure `models/silero_vad.onnx` and `models/piper/en_US-ljspeech-medium.onnx` (+ `.onnx.json`) exist locally.
   - [ ] Set `GROQ_API_KEY` and `ZAI_API_KEY` (or `GEMINI_API_KEY`) in `.env` (never commit `.env`).
   - [ ] Start a session in Chrome, grant microphone & camera permissions, ask a visual question (e.g., object color), toggle camera OFF and confirm LLM-only reply, toggle camera ON and confirm visual context resumes, and test voice barge-in interruption during playback.

3. **Security, Branch & Repository Hygiene:**
   - [ ] Confirm evaluator/submission instructions point to branch **`phase3-task2-integration`** (or merge to `main` only after reviewing the final diff).
   - [ ] Confirm `.env`, `models/`, `.venv/`, `frontend/node_modules/`, and `frontend/dist/` are ignored by Git (`git status --short`).
   - [ ] Confirm no secrets appear in `.env.example`, `docs/`, `reports/`, `tests/`, or `frontend/src/`, and avoid long-lived credentials if testing `API_AUTH_TOKEN` / `?token=`.
   - [ ] Run full offline verification suite (`compileall`, `pytest`, `npm test`, `npm run build`, `git diff --check`).
