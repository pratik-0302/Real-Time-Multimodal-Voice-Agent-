"""Silero VAD (ONNX Runtime) wrapper with per-session recurrent state."""

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Protocol
import numpy as np
import onnxruntime as ort

EXPECTED_SAMPLE_RATE = 16000
EXPECTED_FRAME_SAMPLES = 512
SILERO_V5_CONTEXT_SAMPLES = 64


@dataclass(frozen=True, slots=True)
class VADResult:
    """Result of a single 32 ms VAD inference call."""

    probability: float
    inference_ns: int
    rms: float | None = None


class VADEngine(Protocol):
    """Protocol implemented by per-session VAD processors."""

    def reset(self) -> None: ...

    def predict(self, samples_float32: np.ndarray) -> VADResult: ...


class SileroOnnxVAD:
    """Stateful per-session Silero VAD inference using ONNX Runtime.

    Supports both Silero VAD v5 (inputs: input, state, sr) and v4 (input, h, c, sr).
    Each session must create or reset its own instance so recurrent state is never shared.
    """

    def __init__(
        self,
        model_path: str | Path,
        sample_rate: int = EXPECTED_SAMPLE_RATE,
        session: ort.InferenceSession | None = None,
    ) -> None:
        if sample_rate != EXPECTED_SAMPLE_RATE:
            raise ValueError(
                f"SileroOnnxVAD expects {EXPECTED_SAMPLE_RATE} Hz, got {sample_rate}"
            )
        self._sample_rate = sample_rate
        self._sr_array = np.array(sample_rate, dtype=np.int64)

        if session is not None:
            self._session = session
        else:
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            self._session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )

        inputs = {inp.name: inp for inp in self._session.get_inputs()}
        outputs = self._session.get_outputs() if hasattr(self._session, "get_outputs") else None

        if {"input", "state", "sr"}.issubset(inputs):
            self._is_v5 = True
            self._validate_tensor_rank(inputs["input"].shape, 2, "input")
            self._validate_tensor_shape(inputs["state"].shape, (2, 1, 128), "state")
            self._validate_tensor_rank(inputs["sr"].shape, 0, "sr", allow_empty=True)
            if outputs is not None:
                if len(outputs) < 2:
                    raise ValueError(
                        f"Silero v5 ONNX model must have at least 2 outputs, got {len(outputs)}"
                    )
                self._validate_tensor_shape(outputs[1].shape, (2, 1, 128), "stateN")
        elif {"input", "h", "c", "sr"}.issubset(inputs):
            self._is_v5 = False
            self._validate_tensor_rank(inputs["input"].shape, 2, "input")
            self._validate_tensor_shape(inputs["h"].shape, (2, 1, 64), "h")
            self._validate_tensor_shape(inputs["c"].shape, (2, 1, 64), "c")
            if outputs is not None:
                if len(outputs) < 3:
                    raise ValueError(
                        f"Silero v4 ONNX model must have at least 3 outputs, got {len(outputs)}"
                    )
                self._validate_tensor_shape(outputs[1].shape, (2, 1, 64), "hn")
                self._validate_tensor_shape(outputs[2].shape, (2, 1, 64), "cn")
        else:
            raise ValueError(
                f"Unsupported Silero ONNX inputs {sorted(inputs.keys())}; "
                "expected v5 (input, state, sr) or v4 (input, h, c, sr)"
            )

        self._state: np.ndarray
        self._h: np.ndarray
        self._c: np.ndarray
        self._context: np.ndarray
        self.reset()

    @staticmethod
    def _validate_tensor_rank(
        shape: list[object] | tuple[object, ...] | None,
        expected_rank: int,
        name: str,
        allow_empty: bool = False,
    ) -> None:
        if shape is None:
            return
        if allow_empty and len(shape) == 0:
            return
        if len(shape) != expected_rank:
            raise ValueError(
                f"Expected rank-{expected_rank} tensor for '{name}', got shape {shape}"
            )

    @staticmethod
    def _validate_tensor_shape(
        shape: list[object] | tuple[object, ...] | None,
        expected_shape: tuple[int, ...],
        name: str,
    ) -> None:
        if shape is None:
            return
        if len(shape) != len(expected_shape):
            raise ValueError(
                f"Expected rank-{len(expected_shape)} tensor for '{name}', got shape {shape}"
            )
        for dim, exp in zip(shape, expected_shape):
            if isinstance(dim, int) and dim != exp:
                raise ValueError(
                    f"Expected shape {expected_shape} for '{name}', got {shape}"
                )

    def reset(self) -> None:
        """Reset recurrent hidden state and context window for a new session."""
        if self._is_v5:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
            self._context = np.zeros((1, SILERO_V5_CONTEXT_SAMPLES), dtype=np.float32)
        else:
            self._h = np.zeros((2, 1, 64), dtype=np.float32)
            self._c = np.zeros((2, 1, 64), dtype=np.float32)
            self._context = np.zeros((1, 0), dtype=np.float32)

    def predict(self, samples_float32: np.ndarray) -> VADResult:
        """Run VAD on a 512-sample float32 frame and return probability + inference_ns."""
        if samples_float32.ndim != 1 or samples_float32.shape[0] != EXPECTED_FRAME_SAMPLES:
            raise ValueError(
                f"Expected 1D array of {EXPECTED_FRAME_SAMPLES} samples, "
                f"got shape {samples_float32.shape}"
            )

        frame = samples_float32.astype(np.float32, copy=False)[np.newaxis, :]

        t_start = time.perf_counter_ns()
        if self._is_v5:
            x = np.concatenate((self._context, frame), axis=1)
            out, new_state = self._session.run(
                None,
                {"input": x, "state": self._state, "sr": self._sr_array},
            )
            self._state = new_state
            self._context = x[:, -SILERO_V5_CONTEXT_SAMPLES:]
        else:
            out, new_h, new_c = self._session.run(
                None,
                {"input": frame, "h": self._h, "c": self._c, "sr": self._sr_array},
            )
            self._h = new_h
            self._c = new_c
        t_end = time.perf_counter_ns()

        prob = float(np.asarray(out).reshape(-1)[0])
        return VADResult(
            probability=max(0.0, min(1.0, prob)),
            inference_ns=t_end - t_start,
        )


class EnergyVAD:
    """Lightweight RMS-energy VAD for offline unit/integration testing without ONNX weights."""

    def __init__(self, scale_rms: float = 0.05) -> None:
        self._scale_rms = scale_rms

    def reset(self) -> None:
        return None

    def predict(self, samples_float32: np.ndarray) -> VADResult:
        if samples_float32.ndim != 1 or samples_float32.shape[0] != EXPECTED_FRAME_SAMPLES:
            raise ValueError(
                f"Expected 1D array of {EXPECTED_FRAME_SAMPLES} samples, "
                f"got shape {samples_float32.shape}"
            )
        t_start = time.perf_counter_ns()
        rms = float(np.sqrt(np.mean(np.square(samples_float32, dtype=np.float32))))
        prob = min(1.0, rms / self._scale_rms) if self._scale_rms > 0 else 0.0
        t_end = time.perf_counter_ns()
        return VADResult(probability=prob, inference_ns=t_end - t_start, rms=rms)
