"""Build Stage 1 (ASR) and Stage 2 (TTS) WebDataset shards for `lokit2356/prativak-shards`.

Sources (all verified on Hugging Face Hub):
  - `google/fleurs` (CC-BY-4.0, ungated, parquet-native): en_us, hi_in, bn_in, ta_in, mr_in, ...
  - `ai4bharat/Svarah` (Indian English, auto-gated ack, parquet-native)
  - `ai4bharat/Kathbath` (CC-BY-4.0, Indic read speech, auto-gated ack)

Usage (Colab / Kaggle):
  PYTHONPATH=. python scripts/shards/build_asr_tts.py \
      --source fleurs --langs en_us hi_in mr_in ta_in bn_in \
      --max-hours-per-lang 2.0 --stage both \
      --out-dir shards/v0.1/fleurs --push
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import soundfile as sf
from tqdm import tqdm

from scripts.shards.common import (
    FPS,
    NUM_CODEBOOKS,
    SAMPLES_PER_TICK_16K,
    SAMPLES_PER_TICK_24K,
    SR_AGENT,
    SR_USER,
    LiquidCodecEncoder,
    WebDatasetShardWriter,
    compute_energy_vad,
    compute_transition_mask,
    distribute_words_to_ticks,
    encode_user_audio,
    pad_or_trim,
    resample_audio,
    upload_shards_to_hf,
)


def _decode_audio_field(audio_info: dict[str, Any]) -> tuple[np.ndarray, int]:
    if audio_info.get("bytes"):
        wav, sr = sf.read(io.BytesIO(audio_info["bytes"]), dtype="float32")
    else:
        wav, sr = sf.read(audio_info["path"], dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return wav, int(sr)


def iter_fleurs(lang: str, split: str = "train") -> Iterator[dict[str, Any]]:
    from datasets import Audio, load_dataset

    url = f"hf://datasets/google/fleurs/parquet-data/{lang}/{split}-00000-of-00001.parquet"
    ds = load_dataset("parquet", data_files=url, split="train", streaming=True)
    ds = ds.cast_column("audio", Audio(decode=False))
    for idx, row in enumerate(ds):
        text = str(row.get("transcription") or row.get("raw_transcription") or "").strip()
        if not text:
            continue
        wav, sr = _decode_audio_field(row["audio"])
        yield {"id": f"fleurs_{lang}_{split}_{idx:06d}", "lang": lang, "source": "google/fleurs", "wav": wav, "sr": sr, "text": text}


def iter_svarah(split: str = "test") -> Iterator[dict[str, Any]]:
    from datasets import Audio, load_dataset

    ds = load_dataset("ai4bharat/Svarah", split=split, streaming=True)
    ds = ds.cast_column("audio_filepath", Audio(decode=False))
    for idx, row in enumerate(ds):
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        wav, sr = _decode_audio_field(row["audio_filepath"])
        yield {"id": f"svarah_{idx:06d}", "lang": "en-IN", "source": "ai4bharat/Svarah", "wav": wav, "sr": sr, "text": text}


def iter_kathbath(lang: str, split: str = "train") -> Iterator[dict[str, Any]]:
    from datasets import Audio, load_dataset

    ds = load_dataset("ai4bharat/Kathbath", lang, split=split, streaming=True)
    col = "audio_filepath" if "audio_filepath" in ds.features else "audio"
    ds = ds.cast_column(col, Audio(decode=False))
    for idx, row in enumerate(ds):
        text = str(row.get("text") or "").strip()
        if not text:
            continue
        wav, sr = _decode_audio_field(row[col])
        yield {"id": f"kathbath_{lang}_{idx:06d}", "lang": lang, "source": "ai4bharat/Kathbath", "wav": wav, "sr": sr, "text": text}


def load_qwen35_tokenizer(model_id: str = "Qwen/Qwen3.5-0.8B-Base") -> Any | None:
    try:
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(hf_hub_download(model_id, "tokenizer.json"))
        return tok.compile() if hasattr(tok, "compile") else tok
    except Exception as exc:
        print(f"Warning: tokenizer unavailable ({exc}); using whitespace split.", flush=True)
        return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--source", choices=["fleurs", "svarah", "kathbath"], default="fleurs")
    parser.add_argument("--langs", nargs="+", default=["en_us", "hi_in", "mr_in", "ta_in", "bn_in"])
    parser.add_argument("--split", default="train")
    parser.add_argument("--stage", choices=["stage1-asr", "stage2-tts", "both"], default="both")
    parser.add_argument("--max-hours-per-lang", type=float, default=1.0)
    parser.add_argument("--max-sec", type=float, default=16.0)
    parser.add_argument("--samples-per-shard", type=int, default=400)
    parser.add_argument("--out-dir", default="shards/v0.1/fleurs")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--hf-repo", default="lokit2356/prativak-shards")
    parser.add_argument("--hf-path", default="v0.1/stage12-fleurs")
    parser.add_argument("--skip-codec", action="store_true", help="Write zero codes (for Stage 1 ASR-only dry runs)")
    args = parser.parse_args()

    tokenizer = load_qwen35_tokenizer()
    codec = None if (args.skip_codec or args.stage == "stage1-asr") else LiquidCodecEncoder(cuda=not args.no_cuda)

    out_dir = Path(args.out_dir)
    writer = WebDatasetShardWriter(out_dir, prefix="shard", samples_per_shard=args.samples_per_shard)
    manifest: dict[str, Any] = {"source": args.source, "stage": args.stage, "langs": {}, "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}

    langs = ["en-IN"] if args.source == "svarah" else args.langs
    max_s = args.max_hours_per_lang * 3600.0
    t0 = time.perf_counter()

    for lang in langs:
        print(f"\n=== Building {args.source} / {lang} (target {args.max_hours_per_lang:.2f} hrs) ===", flush=True)
        if args.source == "fleurs":
            stream = iter_fleurs(lang, args.split)
        elif args.source == "svarah":
            stream = iter_svarah(args.split if args.split != "train" else "test")
        else:
            stream = iter_kathbath(lang, args.split)

        dur_s = 0.0
        n_written = 0
        pbar = tqdm(total=round(max_s, 1), unit="s", desc=lang)

        for item in stream:
            wav_raw, sr = item["wav"], item["sr"]
            dur = len(wav_raw) / max(sr, 1)
            if dur < 0.8 or dur > args.max_sec:
                continue
            num_ticks = max(1, int(np.ceil(dur * FPS)))

            wav_16k = pad_or_trim(resample_audio(wav_raw, sr, SR_USER), num_ticks * SAMPLES_PER_TICK_16K)
            vad = compute_energy_vad(wav_16k, SR_USER, num_ticks)
            text_ticks = distribute_words_to_ticks(item["text"], vad, tokenizer=tokenizer, lookahead_ticks=1)

            if args.stage in ("stage1-asr", "both"):
                u_bytes, u_ext = encode_user_audio(wav_16k)
                zero_codes = np.zeros((num_ticks, NUM_CODEBOOKS), dtype=np.int16)
                meta_asr = {
                    "id": f"{item['id']}_asr",
                    "lang": lang,
                    "source": item["source"],
                    "fps": FPS,
                    "num_ticks": num_ticks,
                    "user_transcript": item["text"],
                    "agent_text_ticks": text_ticks,
                    "user_vad_mask": vad,
                    "agent_vad_mask": [0] * num_ticks,
                    "transition_mask": compute_transition_mask([0] * num_ticks, vad, text_ticks),
                    "stage_tags": ["stage1-asr"],
                }
                writer.write_sample(meta_asr["id"], u_bytes, u_ext, zero_codes, meta_asr)
                n_written += 1

            if args.stage in ("stage2-tts", "both") and codec is not None:
                wav_24k = resample_audio(wav_raw, sr, SR_AGENT)
                codes = codec.encode_24k(wav_24k, num_ticks)
                sil_bytes, sil_ext = encode_user_audio(np.zeros(num_ticks * SAMPLES_PER_TICK_16K, dtype=np.float32))
                meta_tts = {
                    "id": f"{item['id']}_tts",
                    "lang": lang,
                    "source": item["source"],
                    "fps": FPS,
                    "num_ticks": num_ticks,
                    "user_transcript": "",
                    "agent_text_ticks": text_ticks,
                    "user_vad_mask": [0] * num_ticks,
                    "agent_vad_mask": vad,
                    "transition_mask": compute_transition_mask(vad, [0] * num_ticks, text_ticks),
                    "stage_tags": ["stage2-tts"],
                }
                writer.write_sample(meta_tts["id"], sil_bytes, sil_ext, codes, meta_tts)
                n_written += 1

            dur_s += dur
            pbar.update(round(dur, 2))
            if dur_s >= max_s:
                break

        pbar.close()
        manifest["langs"][lang] = {"hours": round(dur_s / 3600.0, 4), "samples_written": n_written}
        print(f"  done: {dur_s/3600.0:.3f} hrs, {n_written} records", flush=True)

    shards = writer.close()
    manifest["num_shards"] = len(shards)
    manifest["total_samples"] = writer.total_samples
    manifest["elapsed_s"] = round(time.perf_counter() - t0, 1)
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nWrote {len(shards)} shard(s), {writer.total_samples} samples to {out_dir}")

    if args.push:
        print(f"Uploading to hf://datasets/{args.hf_repo}/{args.hf_path} ...", flush=True)
        upload_shards_to_hf(out_dir, repo_id=args.hf_repo, path_in_repo=args.hf_path)
        print("Upload complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
