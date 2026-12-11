"""Phase 1 latency benchmark.

Separates:
1. EnergyVAD local development baseline (does NOT represent Silero VAD performance).
2. SileroOnnxVAD real ONNX inference benchmark when SILERO_VAD_ONNX_PATH is set.
3. Component-level timings: packet parse, VAD, state machine, queue wait, and WS dispatch.
"""

import os
import platform
import statistics
import struct
import sys
import time
from pathlib import Path
from fastapi.testclient import TestClient
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.packet_parser import EXPECTED_SAMPLES, parse_audio_packet
from app.audio.state_machine import SpeechStateMachine, VADConfig
from app.audio.vad import EnergyVAD, SileroOnnxVAD
from app.main import app


def _make_packet(seq: int, timestamp_us: int, amplitude: int) -> bytes:
    samples = np.full(EXPECTED_SAMPLES, amplitude, dtype=np.int16)
    pcm = samples.astype("<i2").tobytes()
    header = struct.pack(">IQI", seq, timestamp_us, len(pcm))
    return header + pcm


def _summarize_ms(samples_ns: list[int]) -> dict[str, float]:
    ordered = sorted(samples_ns)
    n = len(ordered)
    p95_idx = min(n - 1, int(0.95 * (n - 1)))
    p99_idx = min(n - 1, int(0.99 * (n - 1)))
    return {
        "count": n,
        "median_ms": round(statistics.median(ordered) / 1_000_000.0, 4),
        "p95_ms": round(ordered[p95_idx] / 1_000_000.0, 4),
        "p99_ms": round(ordered[p99_idx] / 1_000_000.0, 4),
        "max_ms": round(ordered[-1] / 1_000_000.0, 4),
    }


def benchmark_components(warmup: int = 50, iterations: int = 500) -> dict[str, dict[str, float]]:
    vad = EnergyVAD()
    sm = SpeechStateMachine(VADConfig())
    raw_packet = _make_packet(0, 32_000, amplitude=3000)

    for _ in range(warmup):
        pkt = parse_audio_packet(raw_packet)
        res = vad.predict(pkt.samples_float32)
        sm.process_frame(pkt, res.probability, is_ai_playing=False)
    sm.reset()

    parse_ns: list[int] = []
    vad_ns: list[int] = []
    sm_ns: list[int] = []

    for i in range(iterations):
        t0 = time.perf_counter_ns()
        pkt = parse_audio_packet(raw_packet)
        t1 = time.perf_counter_ns()
        res = vad.predict(pkt.samples_float32)
        t2 = time.perf_counter_ns()
        sm.process_frame(pkt, res.probability, is_ai_playing=False)
        t3 = time.perf_counter_ns()

        parse_ns.append(t1 - t0)
        vad_ns.append(res.inference_ns)
        sm_ns.append(t3 - t2)
        if i % 50 == 49:
            sm.reset()

    return {
        "packet_parse": _summarize_ms(parse_ns),
        "energy_vad_dev_baseline": _summarize_ms(vad_ns),
        "state_machine": _summarize_ms(sm_ns),
    }


def benchmark_silero_onnx(
    model_path: Path, warmup: int = 20, iterations: int = 500
) -> dict[str, float]:
    vad = SileroOnnxVAD(model_path)
    frame = np.zeros(EXPECTED_SAMPLES, dtype=np.float32)

    for _ in range(warmup):
        vad.predict(frame)

    durations_ns = [vad.predict(frame).inference_ns for _ in range(iterations)]
    return _summarize_ms(durations_ns)


def benchmark_ws_barge_in_dispatch(trials: int = 20) -> dict[str, object]:
    client = TestClient(app)
    durations_ns: list[int] = []
    queue_wait_stats: dict[str, float] = {}

    for trial in range(trials):
        session_id = client.post("/api/session").json()["session_id"]
        try:
            with client.websocket_connect(f"/ws/audio/{session_id}") as ws:
                ws.send_json(
                    {
                        "type": "playback_started",
                        "session_id": session_id,
                        "turn_id": f"turn_{trial:03d}",
                    }
                )
                ws.send_bytes(_make_packet(0, 32_000, amplitude=4000))
                t0 = time.perf_counter_ns()
                ws.send_bytes(_make_packet(1, 64_000, amplitude=4000))
                barge_in = ws.receive_json()
                _stop = ws.receive_json()
                _start = ws.receive_json()
                t1 = time.perf_counter_ns()
                assert barge_in["type"] == "barge_in"
                durations_ns.append(t1 - t0)

            status = client.get(f"/api/session/{session_id}").json()
            queue_wait_stats = status["metrics"]["audio_queue_wait"]
        finally:
            client.delete(f"/api/session/{session_id}")

    return {
        "ws_2nd_frame_to_barge_in_dispatch": _summarize_ms(durations_ns),
        "audio_queue_wait_sample": queue_wait_stats,
    }


if __name__ == "__main__":
    print(
        f"Environment: {platform.system()} {platform.machine()}, "
        f"Python {platform.python_version()}, ORT Provider: CPUExecutionProvider"
    )
    comp = benchmark_components()
    for name, stats in comp.items():
        print(f"  {name}: {stats}")

    ws_stats = benchmark_ws_barge_in_dispatch()
    print(f"  in_process_ws_barge_in (does not include browser mic/playback): {ws_stats}")

    silero_path = os.getenv("SILERO_VAD_ONNX_PATH")
    if silero_path and Path(silero_path).exists():
        print(
            "  SileroOnnxVAD (20 warmup, 500 frames): "
            f"{benchmark_silero_onnx(Path(silero_path))}"
        )
    else:
        print(
            "  SileroOnnxVAD benchmark skipped: set SILERO_VAD_ONNX_PATH to measure real ONNX inference."
        )
