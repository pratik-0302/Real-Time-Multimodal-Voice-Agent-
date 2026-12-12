"""Phase 4.3.9 Task C: 30-prompt Moonshine ASR WER, CER, RTF, and paced latency benchmark."""

import argparse
import asyncio
import json
import math
from pathlib import Path
import re
import statistics
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.inference.asr import MockASRProvider, MoonshineASRProvider, clear_moonshine_cache

PIPER_MODEL = ROOT / "models/piper/en_US-ljspeech-medium.onnx"

DATASET_30: list[tuple[str, str, str]] = [
    ("Turn on the desk lamp.", "short_command", "normal"),
    ("Stop playback now.", "short_command", "normal"),
    ("Mute the microphone.", "short_command", "normal"),
    ("Open the camera preview.", "short_command", "normal"),
    ("Say goodbye briefly.", "short_command", "normal"),
    ("What is the capital of France?", "question", "normal"),
    ("How long is a day on Mars?", "question", "follow_up"),
    ("Why does the sky look blue during the day?", "long_sentence", "normal"),
    ("Explain photosynthesis in one brief sentence.", "long_sentence", "normal"),
    ("Give me one tip to stay focused while studying.", "long_sentence", "normal"),
    ("What is two plus two?", "numbers", "normal"),
    ("Multiply twelve by four.", "numbers", "normal"),
    ("Count from one to five.", "numbers", "rapid"),
    ("Set a timer for twenty five minutes.", "numbers", "normal"),
    ("What is three hundred sixty divided by twelve?", "numbers", "normal"),
    ("Explain WebSocket backpressure in simple terms.", "technical", "normal"),
    ("What is the difference between latency and throughput?", "technical", "normal"),
    ("How does Voice Activity Detection reduce bandwidth?", "technical", "normal"),
    ("Describe asynchronous Python event loops briefly.", "technical", "normal"),
    ("Why do we use PCM sixteen kilohertz mono audio?", "technical", "normal"),
    ("What did I just ask you to turn on?", "follow_up", "normal"),
    ("Is it hotter than Earth?", "follow_up", "normal"),
    ("Summarize what you see in one sentence.", "follow_up", "normal"),
    ("Keep your answer under ten words.", "follow_up", "rapid"),
    ("Remind me what color the notebook was.", "follow_up", "normal"),
    ("Name two oceans on Earth.", "noisy", "noisy"),
    ("Name three primary colors.", "noisy", "noisy"),
    ("What is the fastest land animal?", "noisy", "noisy"),
    ("Give me one reason to drink water.", "quiet", "quiet"),
    ("What planet is closest to the Sun?", "normal", "normal"),
]


def _normalize_words(text: str) -> list[str]:
    clean = re.sub(r"[^a-z0-9\s]", "", text.lower())
    return [w for w in clean.split() if w]


def _levenshtein(a: list[str] | str, b: list[str] | str) -> int:
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, m + 1):
            cur = dp[j]
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[m]


def _summarize(vals: list[float]) -> dict[str, object]:
    if not vals:
        return {"count": 0, "median_ms": None, "p90_ms": None, "p95_ms": None, "max_ms": None}
    o = sorted(vals)
    n = len(o)
    return {
        "count": n,
        "median_ms": round(statistics.median(o), 2),
        "p90_ms": round(o[min(n - 1, math.ceil(0.90 * (n - 1)))], 2),
        "p95_ms": round(o[min(n - 1, math.ceil(0.95 * (n - 1)))], 2),
        "max_ms": round(o[-1], 2),
    }


async def run_asr_accuracy_benchmark(offline: bool = False) -> dict[str, object]:
    if offline:
        results = []
        for idx, (ref, cat, cond) in enumerate(DATASET_30, start=1):
            p = MockASRProvider(transcript=ref)
            t0 = time.perf_counter_ns()
            evs = [e async for e in p.transcribe_stream(__import__("app.inference.asr", fromlist=["ASRRequest"]).ASRRequest("s", f"t{idx}", f"r{idx}", b"\x01\x00" * 1600))]
            ms = round((time.perf_counter_ns() - t0) / 1e6, 2)
            pred = evs[-1].text
            results.append({"id": idx, "category": cat, "condition": cond, "reference": ref, "prediction": pred, "wer": 0.0, "cer": 0.0, "finalization_ms": ms})
        return {"mode": "offline_mock", "samples": len(results), "overall_wer": 0.0, "overall_cer": 0.0, "empty_transcript_rate": 0.0, "finalization_ms": _summarize([r["finalization_ms"] for r in results]), "items": results}

    from piper_tts import PiperVoice

    voice = PiperVoice.load(str(PIPER_MODEL))
    asr = MoonshineASRProvider(model_arch="tiny_streaming", language="en")
    await asr.prewarm()

    total_word_edits = 0
    total_ref_words = 0
    total_char_edits = 0
    total_ref_chars = 0
    empty_count = 0
    final_ms: list[float] = []
    first_partial_ms: list[float] = []
    rtfs: list[float] = []
    items: list[dict[str, object]] = []

    try:
        for idx, (ref, cat, cond) in enumerate(DATASET_30, start=1):
            pcm22k = b"".join(c.audio_int16_bytes for c in voice.synthesize(ref))
            f22k = np.frombuffer(pcm22k, dtype="<i2").astype(np.float32) / 32768.0
            n16k = max(1, int(len(f22k) * 16000 / 22050))
            f16k = np.interp(np.linspace(0, len(f22k) - 1, n16k), np.arange(len(f22k)), f22k).astype(np.float32)
            if cond == "quiet":
                f16k = f16k * 0.45
            elif cond == "noisy":
                rng = np.random.default_rng(100 + idx)
                f16k = f16k + rng.normal(0.0, 0.008, size=f16k.shape).astype(np.float32)
            audio_dur_ms = (len(f16k) / 16000.0) * 1000.0

            frames = [f16k[off : off + 512] for off in range(0, len(f16k), 512)]
            frames.extend([np.zeros(512, dtype=np.float32) for _ in range(8)])

            first_p_ns: dict[str, int | None] = {"t": None}
            t_start_ns = time.perf_counter_ns()
            st = asr.create_streaming_session(
                "asr_acc",
                f"u_{idx}",
                on_partial=lambda _txt, _seq, srv_ns: first_p_ns.__setitem__(
                    "t", first_p_ns["t"] or srv_ns
                ),
            )
            st.start()
            for fr in frames[:-1]:
                st.push_pcm_float32(fr)
                await asyncio.sleep(0.032)
            st.push_pcm_float32(frames[-1])
            st.mark_end_of_speech()
            res = await st.finish()

            pred = res.text.strip()
            if not pred:
                empty_count += 1
            ref_w = _normalize_words(ref)
            pred_w = _normalize_words(pred)
            w_ed = _levenshtein(ref_w, pred_w)
            ref_c = " ".join(ref_w)
            pred_c = " ".join(pred_w)
            c_ed = _levenshtein(ref_c, pred_c)

            total_word_edits += w_ed
            total_ref_words += len(ref_w)
            total_char_edits += c_ed
            total_ref_chars += len(ref_c)

            final_ms.append(res.post_utterance_finalization_ms)
            if first_p_ns["t"] is not None:
                first_partial_ms.append(round((first_p_ns["t"] - t_start_ns) / 1e6, 2))
            rtf = round(res.post_utterance_finalization_ms / audio_dur_ms, 4) if audio_dur_ms > 0 else 0.0
            rtfs.append(rtf)
            items.append(
                {
                    "id": idx,
                    "category": cat,
                    "condition": cond,
                    "reference": ref,
                    "prediction": pred,
                    "wer": round(w_ed / max(1, len(ref_w)), 4),
                    "cer": round(c_ed / max(1, len(ref_c)), 4),
                    "finalization_ms": res.post_utterance_finalization_ms,
                    "post_vad_rtf": rtf,
                }
            )
    finally:
        clear_moonshine_cache()

    return {
        "mode": "live_moonshine_tiny_streaming_32ms_paced",
        "samples": len(items),
        "overall_wer": round(total_word_edits / max(1, total_ref_words), 4),
        "overall_cer": round(total_char_edits / max(1, total_ref_chars), 4),
        "total_word_edits": total_word_edits,
        "total_ref_words": total_ref_words,
        "empty_transcript_rate": round(empty_count / max(1, len(items)), 4),
        "first_partial_ms": _summarize(first_partial_ms),
        "finalization_ms": _summarize(final_ms),
        "post_vad_rtf_median": round(statistics.median(rtfs), 4) if rtfs else None,
        "items": items,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    print(json.dumps(asyncio.run(run_asr_accuracy_benchmark(offline=args.offline)), indent=2))
