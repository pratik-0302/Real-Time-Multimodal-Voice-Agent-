"""Regression tests for Phase 4.3.5: True incremental streaming ASR & session isolation."""

import asyncio
from dataclasses import dataclass
import sys
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.inference.asr import (
    ASRValidationError,
    MoonshineASRProvider,
    MoonshineStreamingSession,
)
from app.inference.pipeline import QueuedBinaryAudio
from app.inference.text_first_pipeline import TextFirstInferenceCoordinator
from app.inference.text_llm import MockTextLLMProvider
from app.inference.tts import MockTTSProvider
from app.inference.vlm import MockVLMProvider
from app.session import AudioPacket, CompletedUtterance, SessionManager


@dataclass
class _FakeLine:
    text: str


@dataclass
class _FakeResult:
    lines: list[_FakeLine]


class _FakeIncrementalStream:
    def __init__(self, partials_by_step: list[str], final_text: str, delay_s: float = 0.0) -> None:
        self._partials = list(partials_by_step)
        self._final_text = final_text
        self._delay_s = delay_s
        self._step = 0
        self.started = False
        self.stopped = False
        self.closed = False
        self.received_samples: list[float] = []
        self._stream_time = 0.0
        self._last_update_time = 0.0

    def start(self) -> None:
        self.started = True

    def add_audio(self, samples: list[float], sample_rate: int = 16000) -> None:
        assert sample_rate == 16000
        if self._delay_s > 0:
            time.sleep(self._delay_s)
        self.received_samples.extend(samples)
        self._stream_time += len(samples) / sample_rate

    def update_transcription(self) -> _FakeResult:
        self._last_update_time = self._stream_time
        if self._step < len(self._partials):
            txt = self._partials[self._step]
            self._step += 1
            return _FakeResult([_FakeLine(txt)] if txt else [])
        return _FakeResult([_FakeLine(self._final_text)] if self._final_text else [])

    def stop(self) -> _FakeResult:
        self.stopped = True
        return _FakeResult([_FakeLine(self._final_text)] if self._final_text else [])

    def close(self) -> None:
        self.closed = True


class _FakeIncrementalTranscriber:
    def __init__(self, stream_factory) -> None:
        self._stream_factory = stream_factory
        self.streams: list[_FakeIncrementalStream] = []

    def create_stream(self, update_interval: float = 0.25) -> _FakeIncrementalStream:
        st = self._stream_factory()
        self.streams.append(st)
        return st

    def close(self) -> None:
        pass


def _make_pkt(seq: int, ts_us: int, val: int) -> AudioPacket:
    arr = np.full(512, val, dtype=np.int16)
    return AudioPacket(
        sequence=seq,
        timestamp_us=ts_us,
        pcm_bytes=arr.tobytes(),
        samples_int16=arr,
        samples_float32=arr.astype(np.float32) / 32768.0,
    )


def test_incremental_moonshine_frame_continuity_partials_and_bounds() -> None:
    async def _run() -> None:
        partials: list[tuple[str, int]] = []
        fake_tr = _FakeIncrementalTranscriber(
            lambda: _FakeIncrementalStream(["Hello", "Hello world"], "Hello world!")
        )
        provider = MoonshineASRProvider(
            max_audio_bytes=1024 * 64,
            transcriber_factory=lambda *_a: fake_tr,
        )
        st = provider.create_streaming_session(
            session_id="s1",
            stream_id="asr_1",
            update_interval=0.02,
            on_partial=lambda txt, seq, _ns: partials.append((txt, seq)),
        )
        st.start()

        # Feed 4 distinct frames of 512 samples -> 2048 samples total, preserving exact order
        for i in range(4):
            f = np.full(512, (i + 1) * 0.1, dtype=np.float32)
            st.push_pcm_float32(f)
            await asyncio.sleep(0.01)

        st.mark_end_of_speech()
        res = await st.finish()

        assert res.text == "Hello world!"
        assert res.frames_ingested == 4
        assert res.post_utterance_finalization_ms >= 0.0
        assert partials == [("Hello", 0), ("Hello world", 1), ("Hello world!", 2)]
        stream_obj = fake_tr.streams[0]
        assert len(stream_obj.received_samples) == 2048
        assert stream_obj.received_samples[0] == pytest.approx(0.1, abs=1e-5)
        assert stream_obj.received_samples[512] == pytest.approx(0.2, abs=1e-5)
        assert stream_obj.received_samples[1536] == pytest.approx(0.4, abs=1e-5)
        assert stream_obj.stopped is True
        assert stream_obj.closed is True

        # Buffer limit enforcement
        tiny = MoonshineStreamingSession(
            session_id="s1",
            stream_id="asr_2",
            get_transcriber=lambda: provider._get_transcriber("en"),
            max_audio_bytes=1024,
        )
        with pytest.raises(ASRValidationError, match="max_audio_bytes"):
            tiny.push_pcm_float32(np.zeros(1024, dtype=np.float32))
        await tiny.cancel()
        await provider.aclose()

    asyncio.run(_run())


def test_incremental_asr_concurrent_sessions_isolation_and_cancellation() -> None:
    async def _run() -> None:
        sm = SessionManager()
        s1 = sm.create_session()
        s2 = sm.create_session()

        tr1 = _FakeIncrementalTranscriber(lambda: _FakeIncrementalStream(["Alpha"], "Alpha final"))
        tr2 = _FakeIncrementalTranscriber(lambda: _FakeIncrementalStream(["Beta"], "Beta final"))
        asr1 = MoonshineASRProvider(transcriber_factory=lambda *_a: tr1)
        asr2 = MoonshineASRProvider(transcriber_factory=lambda *_a: tr2)

        ev1: list[dict[str, object]] = []
        ev2: list[dict[str, object]] = []
        frames1: list[bytes] = []
        frames2: list[bytes] = []

        async def _enq1(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
            if ce.is_set() or not s1.playback.is_turn_valid(item.turn_id):
                return False
            frames1.append(item.raw_bytes)
            return True

        async def _enq2(item: QueuedBinaryAudio, ce: asyncio.Event, _t: float) -> bool:
            if ce.is_set() or not s2.playback.is_turn_valid(item.turn_id):
                return False
            frames2.append(item.raw_bytes)
            return True

        c1 = TextFirstInferenceCoordinator(
            session=s1,
            asr_provider=asr1,
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: ev1.append(e),
            enqueue_binary_audio=_enq1,
            purge_turn_audio=lambda _t: 0,
        )
        c2 = TextFirstInferenceCoordinator(
            session=s2,
            asr_provider=asr2,
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: ev2.append(e),
            enqueue_binary_audio=_enq2,
            purge_turn_audio=lambda _t: 0,
        )
        c1.start()
        c2.start()

        try:
            # 1. Short utterance / discontinuity cancellation produces no stale transcript
            c1.on_speech_start([_make_pkt(0, 100_000, 100)])
            c1.on_speech_frames([_make_pkt(1, 132_000, 100)])
            c1.on_speech_rejected()
            assert c1._active_asr_stream is None

            # 2. Concurrent incremental speech on s1 and s2
            p1 = [_make_pkt(i, 200_000 + i * 32_000, 500) for i in range(4)]
            p2 = [_make_pkt(i, 200_000 + i * 32_000, 700) for i in range(4)]
            c1.on_speech_start(p1[:2])
            c2.on_speech_start(p2[:2])
            c1.on_speech_frames([p1[2]])
            c2.on_speech_frames([p2[2]])
            c1.on_speech_end([p1[3]])
            c2.on_speech_end([p2[3]])

            u1 = CompletedUtterance(s1.session_id, 1, p1, 0, 200_000, 296_000, 0, 3, "hangover", False)
            u2 = CompletedUtterance(s2.session_id, 1, p2, 0, 200_000, 296_000, 0, 3, "hangover", False)
            await asyncio.gather(c1.handle_utterance(u1), c2.handle_utterance(u2))

            for _ in range(100):
                if any(e.get("type") == "tts_completed" for e in ev1) and any(
                    e.get("type") == "tts_completed" for e in ev2
                ):
                    break
                await asyncio.sleep(0.01)

            fin1 = next(e for e in ev1 if e.get("type") == "asr_final")
            fin2 = next(e for e in ev2 if e.get("type") == "asr_final")
            assert fin1["text"] == "Alpha final"
            assert fin2["text"] == "Beta final"
            assert "Alpha" not in fin2["text"]
            assert "Beta" not in fin1["text"]
            done1 = next(e for e in ev1 if e.get("type") == "tts_completed")
            assert done1["stage_timings_ms"]["asr_incremental"] is True
        finally:
            await c1.stop()
            await c2.stop()
            await asr1.aclose()
            await asr2.aclose()

    asyncio.run(_run())


def test_incremental_asr_silence_skips_llm() -> None:
    async def _run() -> None:
        sm = SessionManager()
        sess = sm.create_session()
        tr = _FakeIncrementalTranscriber(lambda: _FakeIncrementalStream([], ""))
        asr = MoonshineASRProvider(transcriber_factory=lambda *_a: tr)
        events: list[dict[str, object]] = []

        async def _enq(_item: QueuedBinaryAudio, _ce: asyncio.Event, _t: float) -> bool:
            return True

        coord = TextFirstInferenceCoordinator(
            session=sess,
            asr_provider=asr,
            text_llm_provider=MockTextLLMProvider(),
            tts_provider=MockTTSProvider(chunk_delay_s=0.0),
            vlm_provider=MockVLMProvider(["Desk"]),
            dispatch_json=lambda e: events.append(e),
            enqueue_binary_audio=_enq,
            purge_turn_audio=lambda _t: 0,
        )
        coord.start()
        try:
            pkts = [_make_pkt(0, 100_000, 0), _make_pkt(1, 132_000, 0)]
            coord.on_speech_start([pkts[0]])
            coord.on_speech_end([pkts[1]])
            utt = CompletedUtterance(sess.session_id, 1, pkts, 0, 100_000, 132_000, 0, 1, "hangover", False)
            await coord.handle_utterance(utt)
            await asyncio.sleep(0.05)
            assert not any(e.get("type") == "vlm_completed" for e in events)
        finally:
            await coord.stop()
            await asr.aclose()

    asyncio.run(_run())
