# Third-Party Dependencies and Licenses

All third-party libraries used in Phase 1 use permissive open-source licenses compatible with Topcoder's guidelines (MIT / Apache-2.0 / BSD-3-Clause). Final challenge-manager approval should be confirmed against the official challenge specification.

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

## Frontend (`frontend/package.json`)
| Package | License | Purpose |
|---|---|---|
| `react` / `react-dom` | MIT | UI framework |
| `typescript` | Apache-2.0 | Type-safe client code |
| `vite` / `@vitejs/plugin-react` | MIT | Frontend build & dev server |

## Optional / Candidate Model
| Asset | License | Purpose |
|---|---|---|
| Silero VAD (ONNX) | MIT | Voice Activity Detection |
