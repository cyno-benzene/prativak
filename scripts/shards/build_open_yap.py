"""Build Stage 3 real full-duplex shards from `TheAgenticDataCompany/open-yap-1k`.

Uses the ungated CC-BY-4.0 sample shards (`shard-00000.tar`, `shard-00001.tar`, 8.92 hrs,
16 natural dual-channel 48 kHz English conversations). Slices each stereo conversation
into fixed windows (default 20 s = 250 ticks @ 12.5 Hz) and emits BOTH speaker assignments
(ch0->user/ch1->agent AND ch1->user/ch0->agent) to double real turn-taking examples.

Teaches real overlaps, laughter, pauses, backchannel timing, and barge-in dynamics.
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from scripts.shards.common import (
    FPS,
    SAMPLES_PER_TICK_16K,
    SR_AGENT,
    SR_USER,
    LiquidCodecEncoder,
    WebDatasetShardWriter,
    compute_energy_vad,
    compute_transition_mask,
    encode_user_audio,
    resample_audio,
    upload_shards_to_hf,
)


def _load_stereo_from_bytes(raw: bytes) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=True)
    return wav, int(sr)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser()
    parser.add_argument("--tar-files", nargs="+", default=["shard-00000.tar", "shard-00001.tar"])
    parser.add_argument("--repo-id", default="TheAgenticDataCompany/open-yap-1k")
    parser.add_argument("--window-sec", type=float, default=20.0)
    parser.add_argument("--stride-sec", type=float, default=20.0)
    parser.add_argument("--max-windows", type=int, default=0, help="0 = no cap")
    parser.add_argument("--swap-channels", action="store_true", default=True)
    parser.add_argument("--out-dir", default="shards/v0.1/open-yap-duplex")
    parser.add_argument("--no-cuda", action="store_true")
    parser.add_argument("--push", action="store_true")
    parser.add_argument("--hf-repo", default="lokit2356/prativak-shards")
    parser.add_argument("--hf-path", default="v0.1/stage3-open-yap")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download

    codec = LiquidCodecEncoder(cuda=not args.no_cuda)
    out_dir = Path(args.out_dir)
    writer = WebDatasetShardWriter(out_dir, prefix="shard", samples_per_shard=300)

    num_ticks = int(round(args.window_sec * FPS))
    stride_ticks = max(1, int(round(args.stride_sec * FPS)))
    t0 = time.perf_counter()
    n_conv = 0
    n_win = 0

    for tf_name in args.tar_files:
        print(f"Fetching {args.repo_id} / {tf_name} ...", flush=True)
        local_tar = hf_hub_download(repo_id=args.repo_id, filename=tf_name, repo_type="dataset")
        with tarfile.open(local_tar, mode="r:*") as tf:
            for member in tf.getmembers():
                if not member.isfile():
                    continue
                low = member.name.lower()
                if not any(low.endswith(ext) for ext in (".wav", ".flac", ".opus", ".ogg", ".mp3")):
                    continue
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                try:
                    stereo, sr = _load_stereo_from_bytes(fobj.read())
                except Exception as exc:
                    print(f"  skip {member.name}: {exc}", flush=True)
                    continue
                if stereo.shape[1] < 2:
                    print(f"  skip mono {member.name}", flush=True)
                    continue

                n_conv += 1
                ch0_16 = resample_audio(stereo[:, 0], sr, SR_USER)
                ch1_16 = resample_audio(stereo[:, 1], sr, SR_USER)
                ch0_24 = resample_audio(stereo[:, 0], sr, SR_AGENT)
                ch1_24 = resample_audio(stereo[:, 1], sr, SR_AGENT)
                total_ticks = min(len(ch0_16), len(ch1_16)) // SAMPLES_PER_TICK_16K

                pairs = [(ch0_16, ch1_24, "a2b")]
                if args.swap_channels:
                    pairs.append((ch1_16, ch0_24, "b2a"))

                for start_t in range(0, max(0, total_ticks - num_ticks + 1), stride_ticks):
                    end_t = start_t + num_ticks
                    for u16_full, a24_full, tag in pairs:
                        u16 = u16_full[start_t * SAMPLES_PER_TICK_16K : end_t * SAMPLES_PER_TICK_16K]
                        a24 = a24_full[start_t * 1920 : end_t * 1920]
                        u_vad = compute_energy_vad(u16, SR_USER, num_ticks)
                        a_vad = compute_energy_vad(a24, SR_AGENT, num_ticks)
                        # Skip pure-silence windows
                        if sum(u_vad) < 5 and sum(a_vad) < 5:
                            continue
                        u_bytes, u_ext = encode_user_audio(u16)
                        codes = codec.encode_24k(a24, num_ticks)
                        ticks = ["<PAD>"] * num_ticks
                        trans = compute_transition_mask(a_vad, u_vad)
                        key = f"oyap_c{n_conv:03d}_{start_t:05d}_{tag}"
                        meta = {
                            "id": key,
                            "lang": "en",
                            "source": "TheAgenticDataCompany/open-yap-1k",
                            "fps": FPS,
                            "num_ticks": num_ticks,
                            "user_transcript": "",
                            "agent_text_ticks": ticks,
                            "user_vad_mask": u_vad,
                            "agent_vad_mask": a_vad,
                            "transition_mask": trans,
                            "overlap_ticks": int(sum(1 for u, a in zip(u_vad, a_vad) if u == 1 and a == 1)),
                            "stage_tags": ["stage3-duplex", "real-duplex-timing"],
                        }
                        writer.write_sample(key, u_bytes, u_ext, codes, meta)
                        n_win += 1
                        if args.max_windows and n_win >= args.max_windows:
                            break
                    if args.max_windows and n_win >= args.max_windows:
                        break
                if args.max_windows and n_win >= args.max_windows:
                    break

    shards = writer.close()
    manifest: dict[str, Any] = {
        "source": args.repo_id,
        "conversations": n_conv,
        "windows": n_win,
        "window_sec": args.window_sec,
        "hours": round(n_win * args.window_sec / 3600.0, 3),
        "num_shards": len(shards),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(shards)} shard(s), {n_win} windows ({manifest['hours']} hrs) -> {out_dir}")

    if args.push:
        upload_shards_to_hf(out_dir, repo_id=args.hf_repo, path_in_repo=args.hf_path)
        print("Upload complete!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
