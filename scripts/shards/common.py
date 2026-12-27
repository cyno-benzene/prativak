"""Shared shard writer, Liquid-Codec encoder, VAD, and tick alignment utilities.

Shard schema (uploaded to `lokit2356/prativak-shards`):
  <key>.user.opus   (or .user.flac if ffmpeg/libopus unavailable) — 16 kHz mono user track
  <key>.agent.codes.npy — int16[T, 12] pre-encoded Liquid-Codec tokens @ 12.5 Hz
  <key>.meta.json       — {
      id, lang, source, fps, num_ticks,
      agent_text_ticks: list[str] (length T, Inner Monologue tokens/control tags),
      user_transcript: str,
      user_vad_mask: list[int] (length T),
      agent_vad_mask: list[int] (length T),
      transition_mask: list[int] (length T),
      stage_tags: list[str]
  }
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

FPS = 12.5
SR_USER = 16000
SR_AGENT = 24000
SAMPLES_PER_TICK_16K = 1280  # 80 ms @ 16 kHz
SAMPLES_PER_TICK_24K = 1920  # 80 ms @ 24 kHz
NUM_CODEBOOKS = 12
CODEBOOK_SIZE = 2016


def pad_or_trim(wav: np.ndarray, n_samples: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32).reshape(-1)
    if len(arr) >= n_samples:
        return np.ascontiguousarray(arr[:n_samples])
    out = np.zeros(n_samples, dtype=np.float32)
    out[: len(arr)] = arr
    return out


def resample_audio(wav: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if src_sr == dst_sr:
        return np.ascontiguousarray(arr)
    import soxr

    return np.ascontiguousarray(soxr.resample(arr, src_sr, dst_sr), dtype=np.float32)


def compute_energy_vad(wav: np.ndarray, sr: int, num_ticks: int, threshold_db: float = -38.0) -> list[int]:
    """Simple RMS energy VAD aligned to exact 80 ms (12.5 Hz) ticks."""
    hop = int(sr / FPS)
    arr = pad_or_trim(wav, num_ticks * hop).reshape(num_ticks, hop)
    rms = np.sqrt(np.mean(arr * arr, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    peak_db = float(np.max(db)) if len(db) else -60.0
    # Relative + absolute floor avoids flagging quiet room tone as speech
    eff_thresh = max(threshold_db, peak_db - 28.0)
    return [1 if float(d) >= eff_thresh else 0 for d in db]


def compute_transition_mask(
    agent_vad: list[int],
    user_vad: list[int],
    agent_text_ticks: list[str] | None = None,
    window: int = 3,
) -> list[int]:
    """Flag turn-taking transition ticks (start-speak, yield, backchannel, barge-in)."""
    T = len(agent_vad)
    mask = [0] * T
    special = {"<START_SPEAK>", "<YIELD>", "<BACKCH>"}
    for t in range(T):
        is_onset = (agent_vad[t] == 1 and (t == 0 or agent_vad[t - 1] == 0))
        is_offset = (agent_vad[t] == 0 and t > 0 and agent_vad[t - 1] == 1)
        is_barge = (user_vad[t] == 1 and agent_vad[t] == 1 and (t == 0 or user_vad[t - 1] == 0))
        is_tok = agent_text_ticks is not None and t < len(agent_text_ticks) and agent_text_ticks[t] in special
        if is_onset or is_offset or is_barge or is_tok:
            for k in range(t, min(T, t + window)):
                mask[k] = 1
    return mask


def distribute_words_to_ticks(
    text: str,
    agent_vad: list[int],
    tokenizer: Any | None = None,
    lookahead_ticks: int = 1,
    pad_tok: str = "<PAD>",
    start_tok: str = "<START_SPEAK>",
) -> list[str]:
    """Evenly distribute token pieces across active agent VAD ticks (Inner Monologue).

    Places `<START_SPEAK>` on the tick just before speech onset when room allows.
    This is a fast deterministic alignment baseline before forced alignment.
    """
    T = len(agent_vad)
    ticks = [pad_tok] * T
    active = [t for t, v in enumerate(agent_vad) if v == 1]
    if not active or not text.strip():
        return ticks

    if tokenizer is not None:
        compiled = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        if hasattr(compiled, "encode") and hasattr(compiled, "id_to_token"):
            ids = compiled.encode(text.strip(), add_special_tokens=False).ids
            pieces = [compiled.id_to_token(i) or "" for i in ids]
        else:
            pieces = compiled.tokenize(text.strip())
    else:
        pieces = text.strip().split()

    pieces = [p for p in pieces if p]
    if not pieces:
        return ticks

    # Shift start earlier by lookahead_ticks for Inner Monologue semantics-before-acoustics
    first_active = active[0]
    if first_active >= lookahead_ticks:
        ticks[first_active - lookahead_ticks] = start_tok

    # Spread tokens monotonically across active ticks (leaving extra ticks as <PAD>)
    n_slots = len(active)
    n_tok = len(pieces)
    if n_tok <= n_slots:
        for i, tok in enumerate(pieces):
            slot = int(i * n_slots / max(1, n_tok))
            pos = max(0, active[slot] - lookahead_ticks)
            if ticks[pos] == pad_tok or pos >= first_active:
                ticks[pos] = tok
    else:
        # Rare fast speech: pack into active ticks sequentially from shifted start
        start = max(0, first_active - lookahead_ticks)
        for i, tok in enumerate(pieces[: T - start]):
            ticks[start + i] = tok
    return ticks


def encode_user_audio(wav_16k: np.ndarray, prefer_opus: bool = True) -> tuple[bytes, str]:
    """Encode 16 kHz mono float32 waveform to Opus (via ffmpeg) or lossless FLAC fallback."""
    arr = np.asarray(wav_16k, dtype=np.float32)
    if prefer_opus and shutil.which("ffmpeg"):
        buf_in = io.BytesIO()
        sf.write(buf_in, arr, SR_USER, format="WAV", subtype="PCM_16")
        proc = subprocess.run(
            [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-i", "pipe:0",
                "-ar", str(SR_USER), "-ac", "1",
                "-c:a", "libopus", "-b:a", "24k",
                "-f", "ogg", "pipe:1",
            ],
            input=buf_in.getvalue(),
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return proc.stdout, "user.opus"

    buf_out = io.BytesIO()
    sf.write(buf_out, arr, SR_USER, format="FLAC", subtype="PCM_16")
    return buf_out.getvalue(), "user.flac"


class LiquidCodecEncoder:
    """Thin wrapper around Aalto-Speech-Synthesis/Liquid-Codec-ONNX `encoder.onnx`."""

    def __init__(self, cuda: bool = True, threads: int = 2) -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download

        enc_path = hf_hub_download("Aalto-Speech-Synthesis/Liquid-Codec-ONNX", "encoder.onnx")
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        so.inter_op_num_threads = 1
        providers: list[Any] = ["CPUExecutionProvider"]
        if cuda:
            if hasattr(ort, "preload_dlls"):
                try:
                    ort.preload_dlls()
                except Exception:
                    pass
            if "CUDAExecutionProvider" in ort.get_available_providers():
                providers.insert(0, ("CUDAExecutionProvider", {"use_tf32": "0"}))
        self.sess = ort.InferenceSession(enc_path, sess_options=so, providers=providers)
        print(f"LiquidCodecEncoder active providers: {self.sess.get_providers()}", flush=True)

    def encode_24k(self, wav_24k: np.ndarray, num_ticks: int) -> np.ndarray:
        """Returns int16 array of shape [num_ticks, 12] in [0, 2016)."""
        x = pad_or_trim(wav_24k, num_ticks * SAMPLES_PER_TICK_24K)[None, :]
        # encoder.onnx outputs int64 [1, 12, num_ticks]
        codes_bkt = self.sess.run(None, {"input_values": x})[0]
        codes_tk = np.transpose(codes_bkt[0], (1, 0))[:num_ticks]
        return np.ascontiguousarray(codes_tk, dtype=np.int16)


class WebDatasetShardWriter:
    """Writes sequential `shard-0000.tar`, `shard-0001.tar`, ... with optional HF push."""

    def __init__(
        self,
        out_dir: str | Path,
        prefix: str = "shard",
        samples_per_shard: int = 500,
        max_shard_mb: float = 200.0,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.samples_per_shard = samples_per_shard
        self.max_shard_bytes = int(max_shard_mb * 1024 * 1024)
        self.shard_idx = 0
        self.count_in_shard = 0
        self.bytes_in_shard = 0
        self.total_samples = 0
        self.closed_paths: list[Path] = []
        self._tar: tarfile.TarFile | None = None
        self._cur_path: Path | None = None

    def _open_next(self) -> None:
        self._cur_path = self.out_dir / f"{self.prefix}-{self.shard_idx:04d}.tar"
        self._tar = tarfile.open(self._cur_path, mode="w")
        self.count_in_shard = 0
        self.bytes_in_shard = 0

    def _rotate_if_needed(self) -> None:
        if self._tar is not None and (
            self.count_in_shard >= self.samples_per_shard or self.bytes_in_shard >= self.max_shard_bytes
        ):
            self.close_current()

    def close_current(self) -> None:
        if self._tar is not None and self._cur_path is not None:
            self._tar.close()
            self.closed_paths.append(self._cur_path)
            self.shard_idx += 1
            self._tar = None
            self._cur_path = None

    def _add_bytes(self, name: str, data: bytes) -> None:
        assert self._tar is not None
        info = tarfile.TarInfo(name=name)
        info.size = len(data)
        self._tar.addfile(info, io.BytesIO(data))
        self.bytes_in_shard += len(data)

    def write_sample(
        self,
        key: str,
        user_audio_bytes: bytes,
        user_ext: str,
        agent_codes: np.ndarray,
        meta: dict[str, Any],
    ) -> None:
        self._rotate_if_needed()
        if self._tar is None:
            self._open_next()

        npy_buf = io.BytesIO()
        np.save(npy_buf, np.asarray(agent_codes, dtype=np.int16), allow_pickle=False)
        meta_bytes = json.dumps(meta, ensure_ascii=False).encode("utf-8")

        self._add_bytes(f"{key}.{user_ext}", user_audio_bytes)
        self._add_bytes(f"{key}.agent.codes.npy", npy_buf.getvalue())
        self._add_bytes(f"{key}.meta.json", meta_bytes)
        self.count_in_shard += 1
        self.total_samples += 1

    def close(self) -> list[Path]:
        self.close_current()
        return self.closed_paths


def upload_shards_to_hf(
    local_dir: str | Path,
    repo_id: str = "lokit2356/prativak-shards",
    path_in_repo: str = "v0.1",
) -> None:
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(local_dir),
        path_in_repo=path_in_repo,
        repo_type="dataset",
        allow_patterns=["*.tar", "manifest.json"],
        commit_message=f"Upload prativak shards to {path_in_repo}",
    )
