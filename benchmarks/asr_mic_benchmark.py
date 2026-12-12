"""Reproducible ASR & VAD benchmark harness for real microphone WAV manifests and acoustic stress."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
import resource
import sys
import time
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.audio.packet_parser import AudioPacket  # noqa: E402
from app.audio.state_machine import SpeechState, SpeechStateMachine, VADConfig  # noqa: E402
from app.audio.vad import EnergyVAD, SileroOnnxVAD  # noqa: E402
from app.inference.asr import ASRRequest, GroqWhisperASRProvider, MoonshineASRProvider  # noqa: E402
from app.inference.config import TTSConfig  # noqa: E402
from app.inference.tts import PiperTTSProvider, _synthesize_piper_pcm  # noqa: E402

STRESS_DATASET_20: list[tuple[str, str, bool]] = [
    ("short_command", "Stop now.", False),
    ("short_command", "What is on my desk?", False),
    ("short_command", "Hello, can you hear me?", False),
    ("long_sentence", "Please explain how voice activity detection decides when an utterance has finished.", False),
    ("long_sentence", "Can you summarize the difference between streaming and batch speech recognition?", False),
    ("technical", "Check the WebSocket binary header and PCM16 little endian framing.", False),
    ("technical", "Why did FastAPI return HTTP four two nine from the Gemini endpoint?", False),
    ("natural_pauses", "Turn off the living room lights and set an alarm for seven.", True),
    ("natural_pauses", "First check the temperature, then tell me if it will rain.", True),
    ("natural_pauses", "Look at my jacket and tell me what color it is.", True),
    ("numbers_names", "Call Rajesh Sharma at nine eight two zero one four five.", False),
    ("numbers_names", "Schedule the meeting with Priya Nair on March fifteenth at four thirty.", False),
    ("numbers_names", "The model uses twenty seven million parameters on Apple Silicon.", False),
    ("background_noise", "Read the text written on the whiteboard behind me.", False),
    ("background_noise", "How many fingers am I holding up right now?", False),
    ("background_noise", "Remind me to check the oven in ten minutes.", False),
    ("indian_english_phrasing", "Kindly revert back once the deployment is completed.", False),
    ("indian_english_phrasing", "What is the time in Bengaluru right now?", False),
    ("indian_english_phrasing", "Tell me whether the server is running on port eight thousand.", False),
    ("short_command", "Thank you, that answers my question completely.", True),
]


def _rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)


def _norm_words(text: str) -> list[str]:
    cleaned = "".join(ch.lower() if ch.isalnum() or ch.isspace() else " " for ch in text)
    return [w for w in cleaned.split() if w]


def _edit_dist(a: list[str] | str, b: list[str] | str) -> int:
    dp = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, cb in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev if ca == cb else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _load_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit PCM WAV, got {sw*8}-bit")
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if ch > 1:
        samples = samples.reshape(-1, ch).mean(axis=1)
    if sr != 16000 and len(samples) > 0:
        n_out = max(1, int(round(len(samples) * (16000.0 / sr))))
        samples = np.interp(
            np.linspace(0.0, 1.0, n_out, endpoint=False),
            np.linspace(0.0, 1.0, len(samples), endpoint=False),
            samples,
        ).astype(np.float32)
    return samples


def _synth_stress_audio(tts: PiperTTSProvider, text: str, inject_pause: bool, add_noise: bool) -> np.ndarray:
    pcm_bytes, src_sr, _ = _synthesize_piper_pcm(tts._voice, text)
    f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if src_sr != 16000 and len(f32) > 0:
        n_out = max(1, int(round(len(f32) * (16000.0 / src_sr))))
        f32 = np.interp(
            np.linspace(0.0, 1.0, n_out, endpoint=False),
            np.linspace(0.0, 1.0, len(f32), endpoint=False),
            f32,
        ).astype(np.float32)
    if inject_pause and len(f32) > 3200:
        mid = len(f32) // 2
        # Inject a realistic 350ms mid-sentence breath/pause (11 frames > 256ms hangover)
        f32 = np.concatenate([f32[:mid], np.zeros(int(0.35 * 16000), dtype=np.float32), f32[mid:]])
    if add_noise:
        rng = np.random.default_rng(42)
        f32 = np.clip(f32 + rng.normal(0.0, 0.004, size=len(f32)).astype(np.float32), -1.0, 1.0)
    # 160ms lead + 640ms trail silence
    return np.concatenate([np.zeros(2560, dtype=np.float32), f32, np.zeros(10240, dtype=np.float32)])


async def _eval_config(
    name: str,
    samples: list[tuple[str, str, np.ndarray]],
    vad_kind: str,
    hangover_frames: int,
    asr_provider,
) -> dict[str, object]:
    vad = (
        SileroOnnxVAD(str(ROOT / "models" / "silero_vad.onnx"))
        if vad_kind == "silero"
        else EnergyVAD()
    )
    sm = SpeechStateMachine(VADConfig(hangover_frames=hangover_frames))

    w_err = w_tot = c_err = c_tot = exact = empty_count = split_count = 0
    fin_latencies_ms: list[float] = []

    for idx, (_cat, ref, audio_f32) in enumerate(samples):
        sm.reset()
        vad.reset()
        utterances: list[list[AudioPacket]] = []
        active_frames: list[AudioPacket] = []

        for f_idx, off in enumerate(range(0, len(audio_f32), 512)):
            chunk = audio_f32[off : off + 512]
            if len(chunk) < 512:
                chunk = np.pad(chunk, (0, 512 - len(chunk)))
            i16 = np.clip(chunk * 32767.0, -32768, 32767).astype(np.int16)
            pkt = AudioPacket(
                sequence=f_idx,
                timestamp_us=(f_idx + 1) * 32_000,
                pcm_bytes=i16.tobytes(),
                samples_int16=i16,
                samples_float32=chunk.astype(np.float32),
            )
            prob = vad.predict(pkt.samples_float32).probability
            tr = sm.process_frame(pkt, prob)
            if tr.state == SpeechState.SPEECH_START:
                active_frames = list(tr.forwarded_frames)
            elif tr.state in (SpeechState.SPEAKING, SpeechState.ENDPOINT_PENDING):
                active_frames.extend(tr.forwarded_frames)
            elif tr.state == SpeechState.SPEECH_END:
                active_frames.extend(tr.forwarded_frames)
                utterances.append(active_frames)
                active_frames = []
        if active_frames:
            utterances.append(active_frames)

        if len(utterances) > 1:
            split_count += 1

        hyp_parts: list[str] = []
        for u_idx, u_frames in enumerate(utterances):
            pcm = b"".join(f.pcm_bytes for f in u_frames)
            t0 = time.perf_counter_ns()
            req = ASRRequest(
                session_id="bench",
                turn_id=f"t_{idx}_{u_idx}",
                request_id=f"r_{idx}_{u_idx}",
                pcm_audio=pcm,
            )
            final_txt = ""
            async for ev in asr_provider.transcribe_stream(req):
                if ev.is_final:
                    final_txt = ev.text
            fin_latencies_ms.append((time.perf_counter_ns() - t0) / 1e6)
            if final_txt.strip():
                hyp_parts.append(final_txt.strip())

        hyp = " ".join(hyp_parts).strip()
        if not hyp:
            empty_count += 1
        rw = _norm_words(ref)
        hw = _norm_words(hyp)
        if rw == hw:
            exact += 1
        w_err += _edit_dist(rw, hw)
        w_tot += len(rw)
        c_err += _edit_dist(" ".join(rw), " ".join(hw))
        c_tot += len(" ".join(rw))

    lat_sorted = sorted(fin_latencies_ms)
    p95_idx = min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1)))) if lat_sorted else 0
    return {
        "config": name,
        "samples": len(samples),
        "wer_pct": round((w_err / max(1, w_tot)) * 100.0, 2),
        "cer_pct": round((c_err / max(1, c_tot)) * 100.0, 2),
        "exact_match_pct": round((exact / max(1, len(samples))) * 100.0, 2),
        "avg_finalization_ms": round(float(np.mean(fin_latencies_ms)), 2) if fin_latencies_ms else None,
        "p95_finalization_ms": round(lat_sorted[p95_idx], 2) if lat_sorted else None,
        "empty_rate_pct": round((empty_count / max(1, len(samples))) * 100.0, 2),
        "utterance_split_rate_pct": round((split_count / max(1, len(samples))) * 100.0, 2),
        "rss_mb": _rss_mb(),
    }


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=None, help="JSON manifest of real mic WAV files.")
    parser.add_argument("--allow-external-upload", action="store_true", help="Explicitly authorize uploading WAVs to external ASR providers.")
    parser.add_argument("--out", type=Path, default=ROOT / "reports" / "asr_ab_comparison.json")
    args = parser.parse_args()

    samples: list[tuple[str, str, np.ndarray]] = []
    source_mode = "simulated_acoustic_stress_piper"
    if args.manifest is not None:
        data = json.loads(args.manifest.read_text(encoding="utf-8"))
        for row in data["samples"]:
            samples.append((row["category"], row["ground_truth"], _load_wav_16k_mono(ROOT / row["wav_path"])))
        source_mode = "real_microphone_manifest"
    else:
        tts = PiperTTSProvider(
            TTSConfig(provider="piper", piper_model_path=str(ROOT / "models" / "piper" / "en_US-ljspeech-medium.onnx"))
        )
        await tts.prewarm()
        for cat, text, pause in STRESS_DATASET_20:
            samples.append((cat, text, _synth_stress_audio(tts, text, pause, cat == "background_noise")))

    tiny = MoonshineASRProvider(model_arch="tiny_streaming")
    small = MoonshineASRProvider(model_arch="small_streaming")
    await tiny.prewarm()
    await small.prewarm()

    results = [
        await _eval_config("energy_hangover8_tiny", samples, "energy", 8, tiny),
        await _eval_config("silero_hangover8_tiny", samples, "silero", 8, tiny),
        await _eval_config("silero_hangover14_tiny", samples, "silero", 14, tiny),
        await _eval_config("silero_hangover14_small", samples, "silero", 14, small),
    ]

    if args.allow_external_upload and os.getenv("GROQ_API_KEY"):
        groq_asr = GroqWhisperASRProvider(api_key=os.environ["GROQ_API_KEY"])
        results.append(await _eval_config("silero_hangover14_groq_whisper", samples, "silero", 14, groq_asr))

    payload = {"source_mode": source_mode, "sample_count": len(samples), "results": results}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
