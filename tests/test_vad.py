"""Unit tests for SileroOnnxVAD state lifecycle and EnergyVAD."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))

from app.audio.vad import (
    EXPECTED_FRAME_SAMPLES,
    EnergyVAD,
    SILERO_V5_CONTEXT_SAMPLES,
    SileroOnnxVAD,
)

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "silero_vad.onnx"


class _FakeSileroV5Session:
    """Minimal mock of an ONNX Runtime InferenceSession for Silero VAD v5."""

    def __init__(self) -> None:
        self.calls: list[dict[str, np.ndarray]] = []

    def get_inputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name="input", shape=[1, None]),
            SimpleNamespace(name="state", shape=[2, 1, 128]),
            SimpleNamespace(name="sr", shape=[]),
        ]

    def get_outputs(self) -> list[SimpleNamespace]:
        return [
            SimpleNamespace(name="output", shape=[1, 1]),
            SimpleNamespace(name="stateN", shape=[2, 1, 128]),
        ]

    def run(self, _output_names, feed_dict: dict[str, np.ndarray]):
        self.calls.append({k: v.copy() for k, v in feed_dict.items()})
        energy = float(np.mean(np.abs(feed_dict["input"])))
        prob = np.array([[min(1.0, energy * 4.0)]], dtype=np.float32)
        next_state = feed_dict["state"] + 1.0
        return prob, next_state


def test_silero_v5_state_propagation_and_reset() -> None:
    fake_session = _FakeSileroV5Session()
    vad = SileroOnnxVAD(model_path="unused.onnx", session=fake_session)

    frame1 = np.full(EXPECTED_FRAME_SAMPLES, 0.2, dtype=np.float32)
    res1 = vad.predict(frame1)
    assert 0.0 <= res1.probability <= 1.0
    assert res1.inference_ns >= 0

    first_call = fake_session.calls[0]
    assert first_call["input"].shape == (1, SILERO_V5_CONTEXT_SAMPLES + EXPECTED_FRAME_SAMPLES)
    assert first_call["state"].shape == (2, 1, 128)
    assert np.all(first_call["state"] == 0.0)

    # Second call should receive updated recurrent state and non-zero context.
    frame2 = np.zeros(EXPECTED_FRAME_SAMPLES, dtype=np.float32)
    vad.predict(frame2)
    second_call = fake_session.calls[1]
    assert np.all(second_call["state"] == 1.0)
    assert np.allclose(second_call["input"][0, :SILERO_V5_CONTEXT_SAMPLES], 0.2)

    # Reset must restore state and context back to zeros.
    vad.reset()
    vad.predict(frame2)
    third_call = fake_session.calls[2]
    assert np.all(third_call["state"] == 0.0)
    assert np.all(third_call["input"] == 0.0)


def test_silero_rejects_wrong_frame_size() -> None:
    vad = SileroOnnxVAD(model_path="unused.onnx", session=_FakeSileroV5Session())
    with pytest.raises(ValueError, match="512 samples"):
        vad.predict(np.zeros(256, dtype=np.float32))


def test_energy_vad_silence_vs_speech() -> None:
    vad = EnergyVAD(scale_rms=0.05)
    silence = np.zeros(EXPECTED_FRAME_SAMPLES, dtype=np.float32)
    speech = np.full(EXPECTED_FRAME_SAMPLES, 0.1, dtype=np.float32)

    assert vad.predict(silence).probability == 0.0
    assert vad.predict(speech).probability == 1.0


def test_silero_rejects_incompatible_model_interface() -> None:
    class _BadSession:
        def get_inputs(self):
            return [SimpleNamespace(name="audio", shape=[1, 512])]

        def get_outputs(self):
            return [SimpleNamespace(name="prob", shape=[1])]

    with pytest.raises(ValueError, match="Unsupported Silero ONNX inputs"):
        SileroOnnxVAD(model_path="unused.onnx", session=_BadSession())


def test_real_silero_onnx_silence_noise_and_reset() -> None:
    env_path = os.getenv("SILERO_VAD_ONNX_PATH")
    model_path = Path(env_path) if env_path else DEFAULT_MODEL_PATH
    if not model_path.exists():
        pytest.skip("Real silero_vad.onnx model not present locally")

    vad = SileroOnnxVAD(model_path)

    # Silence should produce low speech probability (< 0.15)
    silence = np.zeros(EXPECTED_FRAME_SAMPLES, dtype=np.float32)
    probs_silence = [vad.predict(silence).probability for _ in range(10)]
    assert max(probs_silence) < 0.15

    # White noise at 0.03 RMS should not falsely trigger speech (< 0.35)
    rng = np.random.default_rng(42)
    probs_noise = [
        vad.predict(rng.normal(0.0, 0.03, size=EXPECTED_FRAME_SAMPLES).astype(np.float32)).probability
        for _ in range(10)
    ]
    assert max(probs_noise) < 0.35

    # Reset must restore deterministic output on identical silence sequence
    vad.reset()
    first_after_reset = vad.predict(silence).probability
    vad.reset()
    second_after_reset = vad.predict(silence).probability
    assert first_after_reset == pytest.approx(second_after_reset, abs=1e-6)
