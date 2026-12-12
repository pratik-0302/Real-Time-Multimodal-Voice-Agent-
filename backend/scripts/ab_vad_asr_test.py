"""Controlled A/B benchmark for Test 1 (silero + tiny_streaming) vs Test 2 (silero + small_streaming)."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import struct
import subprocess
import sys
import time
import urllib.request

import numpy as np
import websockets

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.config import TTSConfig  # noqa: E402
from app.inference.tts import PiperTTSProvider, _synthesize_piper_pcm  # noqa: E402

PROMPTS = [
    "What is the color of my jacket right now?",
    "Can you tell me how many fingers I am holding up?",
    "Briefly explain how neural voice activity detection works.",
    "Remind me to check the oven in ten minutes.",
    "What is on my desk next to the laptop?",
    "Please summarize the weather forecast for tomorrow morning.",
    "Turn off the living room lights and set an alarm for seven.",
    "How far is the earth from the moon in kilometers?",
    "Read the text written on the whiteboard behind me.",
    "Thank you, that answers my question completely.",
]


def _http_json(url: str, method: str = "GET") -> dict:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(url, method=method)
    with opener.open(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _normalize_words(text: str) -> list[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return [w for w in cleaned.split() if w]


def _edit_distance(a: list[str] | str, b: list[str] | str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            if ca == cb:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _wer_cer(refs: list[str], hyps: list[str]) -> tuple[float, float]:
    w_err, w_tot = 0, 0
    c_err, c_tot = 0, 0
    for ref, hyp in zip(refs, hyps):
        rw = _normalize_words(ref)
        hw = _normalize_words(hyp)
        w_err += _edit_distance(rw, hw)
        w_tot += len(rw)
        rc = " ".join(rw)
        hc = " ".join(hw)
        c_err += _edit_distance(rc, hc)
        c_tot += len(rc)
    wer = round((w_err / max(1, w_tot)) * 100.0, 2)
    cer = round((c_err / max(1, c_tot)) * 100.0, 2)
    return wer, cer


def _build_chunks(tts: PiperTTSProvider, text: str) -> list[bytes]:
    pcm_bytes, src_sr, _ = _synthesize_piper_pcm(tts._voice, text)
    f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_sr != 16000 and len(f32) > 0:
        target_len = max(1, int(round(len(f32) * (16000.0 / src_sr))))
        x_old = np.linspace(0.0, 1.0, len(f32), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        f32 = np.interp(x_new, x_old, f32).astype(np.float32)
    # Add 160ms leading silence + 480ms trailing silence
    f32 = np.concatenate([np.zeros(5 * 512, dtype=np.float32), f32, np.zeros(15 * 512, dtype=np.float32)])
    i16 = np.clip(f32 * 32767.0, -32768, 32767).astype(np.int16)
    chunks: list[bytes] = []
    for offset in range(0, len(i16), 512):
        seg = i16[offset : offset + 512]
        if len(seg) < 512:
            seg = np.pad(seg, (0, 512 - len(seg)))
        chunks.append(seg.tobytes())
    return chunks


def _server_ps(port: int = 8000) -> dict[str, float | int | None]:
    try:
        pid_out = subprocess.check_output(["lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN"], text=True).strip()
        pid = int(pid_out.splitlines()[0])
        ps_out = subprocess.check_output(["ps", "-o", "rss=,pcpu=", "-p", str(pid)], text=True).strip()
        rss_kb, pcpu = ps_out.split()
        return {"pid": pid, "rss_mb": round(int(rss_kb) / 1024.0, 2), "cpu_pct": float(pcpu)}
    except Exception:
        return {"pid": None, "rss_mb": None, "cpu_pct": None}


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    health = _http_json("http://127.0.0.1:8000/health")
    tts = PiperTTSProvider(
        TTSConfig(
            provider="piper",
            piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"),
        )
    )
    await tts.prewarm()
    prompt_chunks = [_build_chunks(tts, p) for p in PROMPTS]

    sess_info = _http_json("http://127.0.0.1:8000/api/session", method="POST")
    sid = sess_info["session_id"]

    transcripts: list[str] = []
    asr_finals_ms: list[float] = []

    try:
        async with websockets.connect(
            f"ws://127.0.0.1:8000/ws/audio/{sid}?inference=1",
            max_size=8 * 1024 * 1024,
            proxy=None,
        ) as ws:
            seq = 0
            ts_us = 1_000_000

            for idx, chunks in enumerate(prompt_chunks):
                for pcm in chunks:
                    pkt = struct.pack(">IQII", seq, ts_us, 1024, 0)[:16]
                    # 16-byte header: uint32 seq, uint64 ts_us, uint32 payload_len
                    pkt = struct.pack(">IQI", seq, ts_us, 1024) + pcm
                    await ws.send(pkt)
                    seq += 1
                    ts_us += 32_000
                    await asyncio.sleep(0.015)

                # Wait for asr_final + tts_completed, and drain any split utterance tail for this prompt
                prompt_texts: list[str] = []
                deadline = time.monotonic() + 8.0
                while time.monotonic() < deadline:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=0.45)
                    except asyncio.TimeoutError:
                        if prompt_texts:
                            break
                        continue
                    if isinstance(msg, bytes):
                        continue
                    ev = json.loads(msg)
                    if ev.get("type") == "asr_final":
                        t_val = str(ev.get("text", "")).strip()
                        if t_val:
                            prompt_texts.append(t_val)
                    elif ev.get("type") in ("tts_completed", "inference_error"):
                        st = ev.get("stage_timings_ms") or {}
                        if isinstance(st.get("asr_finalization_ms"), (int, float)):
                            asr_finals_ms.append(float(st["asr_finalization_ms"]))
                transcripts.append(" ".join(prompt_texts))

        metrics = _http_json("http://127.0.0.1:8000/metrics")["sessions"][sid]
        ps_stats = _server_ps(8000)
    finally:
        try:
            _http_json(f"http://127.0.0.1:8000/api/session/{sid}", method="DELETE")
        except Exception:
            pass

    wer, cer = _wer_cer(PROMPTS, transcripts)
    result = {
        "label": args.label,
        "health": health,
        "server_ps": ps_stats,
        "vad_metrics": {
            "vad_inference": metrics["vad_inference"],
            "speech_start_count": metrics["speech_start_count"],
            "speech_end_count": metrics["speech_end_count"],
            "short_utterances_rejected": metrics["short_utterances_rejected"],
            "completed_utterances_count": metrics["completed_utterances_count"],
        },
        "asr_metrics": {
            "wer_pct": wer,
            "cer_pct": cer,
            "asr_finalization_ms_median": round(float(np.median(asr_finals_ms)), 2) if asr_finals_ms else None,
            "asr_finalization_ms_max": round(max(asr_finals_ms), 2) if asr_finals_ms else None,
        },
        "samples": [
            {"ref": r, "hyp": h} for r, h in zip(PROMPTS, transcripts)
        ],
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
