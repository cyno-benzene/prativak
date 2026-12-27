"""Datasets and shard schema helpers for prativak (synthetic smoke + WebDataset .tar)."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset, IterableDataset

SAMPLES_PER_TICK_16K = 1280  # 80 ms @ 16 kHz = 12.5 Hz


@dataclass
class DuplexSample:
    user_wav: torch.Tensor          # float32 [1280 * T]
    agent_text_in: torch.Tensor     # int64 [T]
    agent_codes_in: torch.Tensor    # int64 [T, K]
    target_text: torch.Tensor       # int64 [T]
    target_codes: torch.Tensor      # int64 [T, K]
    user_vad_target: torch.Tensor   # float32 [T]
    transition_mask: torch.Tensor   # float32 [T]


class SyntheticOverfitDataset(Dataset):
    """Fixed tiny synthetic dataset (e.g. 20 samples) for Phase 1 overfit smoke tests.

    Proves gradients flow end-to-end across AudioInputEncoder -> Projector ->
    DuplexBackbone -> Text Head + DepthFormer + VAD Probe and loss converges -> ~0.
    """

    def __init__(
        self,
        num_samples: int = 20,
        num_ticks: int = 16,
        num_codebooks: int = 12,
        codebook_size: int = 2016,
        vocab_size: int = 4096,
        pad_id: int = 0,
        seed: int = 42,
    ) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.samples: list[DuplexSample] = []
        for i in range(num_samples):
            t_vec = torch.linspace(0, 1, num_ticks * SAMPLES_PER_TICK_16K)
            freq = 180.0 + 40.0 * (i % 5)
            wav = 0.25 * torch.sin(2 * np.pi * freq * t_vec) + 0.02 * torch.randn(
                num_ticks * SAMPLES_PER_TICK_16K, generator=g
            )
            vad = torch.zeros(num_ticks, dtype=torch.float32)
            vad[: num_ticks // 2] = 1.0

            target_text = torch.full((num_ticks,), pad_id, dtype=torch.long)
            # Active speech tokens in the second half (after user finishes)
            n_words = max(2, num_ticks // 3)
            word_ids = torch.randint(10, min(vocab_size, 1000), (n_words,), generator=g)
            start = num_ticks // 2
            target_text[start : start + n_words] = word_ids
            agent_text_in = torch.cat([torch.tensor([pad_id]), target_text[:-1]])

            target_codes = torch.randint(0, codebook_size, (num_ticks, num_codebooks), generator=g)
            agent_codes_in = torch.cat([torch.zeros((1, num_codebooks), dtype=torch.long), target_codes[:-1]], dim=0)

            trans = torch.zeros(num_ticks, dtype=torch.float32)
            trans[start] = 1.0

            self.samples.append(
                DuplexSample(
                    user_wav=wav,
                    agent_text_in=agent_text_in,
                    agent_codes_in=agent_codes_in,
                    target_text=target_text,
                    target_codes=target_codes,
                    user_vad_target=vad,
                    transition_mask=trans,
                )
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        s = self.samples[idx]
        return {
            "user_wav": s.user_wav,
            "agent_text_in": s.agent_text_in,
            "agent_codes_in": s.agent_codes_in,
            "target_text": s.target_text,
            "target_codes": s.target_codes,
            "user_vad_target": s.user_vad_target,
            "transition_mask": s.transition_mask,
        }


def _resolve_shard_urls(urls: str | list[str]) -> list[str]:
    """Expand local paths, globs, or `hf://datasets/<repo>/<path>` into local tar paths."""
    raw_list = [urls] if isinstance(urls, str) else list(urls)
    resolved: list[str] = []
    for entry in raw_list:
        if entry.startswith("hf://datasets/"):
            from huggingface_hub import hf_hub_download

            stripped = entry[len("hf://datasets/") :]
            parts = stripped.split("/")
            repo_id = "/".join(parts[:2])
            filename = "/".join(parts[2:])
            resolved.append(hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset"))
        else:
            resolved.append(entry)
    return resolved


def make_webdataset_stream(urls: str | list[str], tokenizer: Any, pad_id: int, num_codebooks: int) -> IterableDataset:
    """Stream pre-encoded WebDataset `.tar` shards (local or `hf://datasets/...`).

    Expected files per sample key inside each `.tar`:
      - `<key>.agent.codes.npy` : int16[T, K]
      - `<key>.meta.json`       : id, lang, fps, num_ticks, agent_text_ticks, user_vad_mask, transition_mask
      - `<key>.user.opus`       : 16 kHz mono audio (or `.user.flac` / `.user.wav`)
    """
    import webdataset as wds

    resolved_urls = _resolve_shard_urls(urls)

    def _decode_sample(item: dict[str, Any]) -> dict[str, torch.Tensor]:
        meta = json.loads(item["meta.json"].decode("utf-8"))
        codes = np.load(io.BytesIO(item["agent.codes.npy"])).astype(np.int64)
        T = int(meta.get("num_ticks", codes.shape[0]))
        codes = codes[:T, :num_codebooks]

        raw_ticks = meta.get("agent_text_ticks", [])
        tok_ids = []
        compiled = tokenizer.compile() if hasattr(tokenizer, "compile") else tokenizer
        for tok in raw_ticks[:T]:
            if hasattr(compiled, "token_to_id"):
                tid = compiled.token_to_id(tok)
            else:
                tid = compiled.convert_tokens_to_ids(tok)
            tok_ids.append(int(tid if tid is not None else pad_id))
        while len(tok_ids) < T:
            tok_ids.append(pad_id)

        target_text = torch.tensor(tok_ids, dtype=torch.long)
        agent_text_in = torch.cat([torch.tensor([pad_id]), target_text[:-1]])
        target_codes = torch.from_numpy(codes)
        agent_codes_in = torch.cat([torch.zeros((1, num_codebooks), dtype=torch.long), target_codes[:-1]], dim=0)

        vad = torch.tensor(meta.get("user_vad_mask", [0] * T)[:T], dtype=torch.float32)
        trans = torch.tensor(meta.get("transition_mask", [0] * T)[:T], dtype=torch.float32)

        # Optional audio decoding; fall back to silence tensor if opus decoder missing
        wav = torch.zeros(T * SAMPLES_PER_TICK_16K, dtype=torch.float32)
        opus_bytes = item.get("user.opus") or item.get("user.flac") or item.get("user.wav")
        if opus_bytes is not None:
            try:
                import soundfile as sf

                arr, sr = sf.read(io.BytesIO(opus_bytes), dtype="float32")
                if arr.ndim > 1:
                    arr = arr.mean(axis=1)
                n_want = T * SAMPLES_PER_TICK_16K
                if len(arr) >= n_want:
                    wav = torch.from_numpy(arr[:n_want].copy())
                else:
                    wav[: len(arr)] = torch.from_numpy(arr.copy())
            except Exception:
                pass

        return {
            "user_wav": wav,
            "agent_text_in": agent_text_in,
            "agent_codes_in": agent_codes_in,
            "target_text": target_text,
            "target_codes": target_codes,
            "user_vad_target": vad,
            "transition_mask": trans,
        }

    return wds.WebDataset(resolved_urls, shardshuffle=True).map(_decode_sample)
