"""Swappable 12.5 Hz neural audio codec adapters (LiquidCodec ONNX, Mimi, Dummy)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CodecSpec:
    name: str
    fps: float
    sample_rate: int
    num_codebooks: int
    codebook_size: int


LIQUID_CODEC_SPEC = CodecSpec(
    name="liquid_codec", fps=12.5, sample_rate=24000, num_codebooks=12, codebook_size=2016
)
MIMI_SPEC = CodecSpec(
    name="mimi", fps=12.5, sample_rate=24000, num_codebooks=8, codebook_size=2048
)


class CodecAdapter(ABC):
    spec: CodecSpec

    @abstractmethod
    def encode(self, wav_24k: np.ndarray) -> np.ndarray:
        """wav_24k: float32 [N] or [B, N] -> int64 [B, T, K]."""

    @abstractmethod
    def decode(self, codes: np.ndarray) -> np.ndarray:
        """codes: int64 [B, T, K] -> float32 [B, 1920 * T]."""


class DummyCodecAdapter(CodecAdapter):
    """Offline mock codec for Phase 1 smoke tests (no external model download)."""

    def __init__(self, spec: CodecSpec = LIQUID_CODEC_SPEC) -> None:
        self.spec = spec

    def encode(self, wav_24k: np.ndarray) -> np.ndarray:
        arr = np.asarray(wav_24k, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        B, N = arr.shape
        frame_len = int(self.spec.sample_rate / self.spec.fps)
        T = max(1, (N + frame_len - 1) // frame_len)
        rng = np.random.default_rng(0)
        return rng.integers(0, self.spec.codebook_size, size=(B, T, self.spec.num_codebooks), dtype=np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        arr = np.asarray(codes)
        B, T, _ = arr.shape
        frame_len = int(self.spec.sample_rate / self.spec.fps)
        return np.zeros((B, T * frame_len), dtype=np.float32)


class LiquidCodecONNXAdapter(CodecAdapter):
    """CPU/CUDA ONNX wrapper around Aalto-Speech-Synthesis/Liquid-Codec-ONNX."""

    spec = LIQUID_CODEC_SPEC

    def __init__(
        self,
        repo_id: str = "Aalto-Speech-Synthesis/Liquid-Codec-ONNX",
        fp16_decoder: bool = True,
        cuda: bool = False,
        local_dir: str | None = None,
    ) -> None:
        import onnxruntime as ort
        from huggingface_hub import snapshot_download

        base = local_dir or snapshot_download(
            repo_id,
            allow_patterns=["encoder.onnx", "decoder_fp16.onnx" if fp16_decoder else "decoder.onnx",
                            "decoder_step_fp16.onnx" if fp16_decoder else "decoder_step.onnx"],
        )
        providers: list[Any] = ["CPUExecutionProvider"]
        if cuda:
            providers.insert(0, ("CUDAExecutionProvider", {"use_tf32": "0"}))
        suf = "_fp16" if fp16_decoder else ""
        self._enc = ort.InferenceSession(f"{base}/encoder.onnx", providers=providers)
        self._dec = ort.InferenceSession(f"{base}/decoder{suf}.onnx", providers=providers)
        self._step = ort.InferenceSession(f"{base}/decoder_step{suf}.onnx", providers=providers)

    def encode(self, wav_24k: np.ndarray) -> np.ndarray:
        arr = np.asarray(wav_24k, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        # Liquid-Codec encoder outputs [B, 12, T]; transpose to prativak standard [B, T, K]
        codes_bkt = self._enc.run(None, {"input_values": np.ascontiguousarray(arr)})[0]
        return np.ascontiguousarray(np.transpose(codes_bkt, (0, 2, 1)), dtype=np.int64)

    def decode(self, codes: np.ndarray) -> np.ndarray:
        arr = np.asarray(codes, dtype=np.int64)
        codes_bkt = np.ascontiguousarray(np.transpose(arr, (0, 2, 1)))
        return self._dec.run(None, {"audio_codes": codes_bkt})[0]

    def init_stream_state(self, batch: int = 1) -> dict[str, np.ndarray]:
        state: dict[str, np.ndarray] = {}
        for item in self._step.get_inputs()[1:]:
            shape = [batch if isinstance(d, str) else d for d in item.shape]
            dtype = np.int64 if item.type == "tensor(int64)" else np.float32
            state[item.name] = np.zeros(shape, dtype=dtype)
        return state

    def decode_step(
        self, chunk_btk: np.ndarray, state: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Decode k frames [B, k, 12] -> (audio [B, 1920*k], final [B, 480], next_state)."""
        codes_bkt = np.ascontiguousarray(np.transpose(chunk_btk, (0, 2, 1)), dtype=np.int64)
        names = list(state.keys())
        audio, final, *next_vals = self._step.run(None, {"audio_codes": codes_bkt, **state})
        return audio, final, dict(zip(names, next_vals))


def build_codec_adapter(cfg: dict[str, Any], dummy: bool = False) -> CodecAdapter:
    name = cfg.get("name", "liquid_codec")
    spec = LIQUID_CODEC_SPEC if name == "liquid_codec" else MIMI_SPEC
    if dummy:
        return DummyCodecAdapter(spec)
    if name == "liquid_codec":
        return LiquidCodecONNXAdapter(repo_id=cfg.get("onnx_repo_id", "Aalto-Speech-Synthesis/Liquid-Codec-ONNX"))
    raise NotImplementedError(f"Codec adapter {name!r} is wired as a placeholder; use liquid_codec or dummy=True.")
