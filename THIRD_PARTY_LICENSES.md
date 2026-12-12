# Third-Party Dependencies and Licenses

All core backend (`backend/requirements.txt`) and frontend (`frontend/package.json`) dependencies use permissive open-source licenses (MIT, Apache-2.0, BSD-3-Clause, MIT-CMU). Optional local neural speech packages are isolated in `backend/requirements-local-models.txt` so `piper-tts` (`GPL-3.0-or-later`) is never installed as a mandatory core dependency. Final challenge-manager approval should be confirmed against the official challenge specification.

## Backend (`backend/requirements.txt`)
| Package | License | Purpose |
|---|---|---|
| `fastapi` | MIT | REST & WebSocket server |
| `uvicorn[standard]` | BSD-3-Clause | ASGI server |
| `numpy` | BSD-3-Clause | PCM audio array processing |
| `onnxruntime` | MIT | Silero VAD inference runtime |
| `websockets` | BSD-3-Clause | WebSocket protocol support |
| `pytest` | MIT | Automated testing |
| `httpx` | BSD-3-Clause | FastAPI `TestClient` / HTTP testing |
| `pillow` | MIT-CMU | JPEG/WebP image decoding for Phase 2 frame signatures |
| `python-dotenv` | BSD-3-Clause | `.env` configuration loading |
| `moonshine-voice` (`backend/requirements-local-models.txt`, optional) | MIT | Local CPU streaming ASR (`ASR_PROVIDER=moonshine`) |
| `piper-tts` (`backend/requirements-local-models.txt`, optional) | GPL-3.0-or-later | Local CPU ONNX speech synthesis (`TTS_PROVIDER=piper`) |
| `pathvalidate` (transitive via `piper-tts`) | MIT | Safe path validation for `piper-tts` |

## Frontend (`frontend/package.json`)
| Package | License | Purpose |
|---|---|---|
| `react` / `react-dom` / `@types/react` / `@types/react-dom` | MIT | UI framework & TypeScript definitions |
| `typescript` | Apache-2.0 | Type-safe client code |
| `vite` / `@vitejs/plugin-react` | MIT | Frontend build & dev server |

## Optional Local Model Assets (Gitignored)
| Asset | License | Purpose |
|---|---|---|
| Silero VAD (`models/silero_vad.onnx`) | MIT | Voice Activity Detection |
| Piper `en_US-ljspeech-medium` (`rhasspy/piper-voices`) | Public Domain (LJ Speech dataset); runtime `piper-tts` is GPL-3.0-or-later | Local CPU ONNX TTS voice model |
| Moonshine `tiny-streaming-en` (`moonshine-voice`) | MIT | Local CPU streaming ASR model |

## External Cloud APIs (Optional Runtime Providers)
Cloud providers (`Groq`, `Z.AI`, `Google Gemini`, `ElevenLabs`) are optional runtime integrations configured via `.env` and are subject to each provider's respective Terms of Service; no proprietary SDKs or credentials are bundled in this repository.
