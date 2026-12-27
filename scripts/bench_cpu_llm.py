"""Phase 0: Single-Tick CPU Throughput & Peak RAM Ceiling Benchmark (`prativak`).

Benchmarks candidate quantized GGUF backbones (Qwen3-0.6B, Qwen3-1.7B, LFM3-1.7B)
against the 12.5 Hz (80 ms/tick) real-time budget using either:
  - `llama-bench` CLI (preferred: zero Python overhead, matches native deployment)
  - `llama_cpp` (`llama-cpp-python`) fallback

Outputs JSON + markdown summary to `eval/phase0_cpu_llm.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

CANDIDATES = [
    ("Qwen/Qwen3-0.6B-GGUF", "Qwen3-0.6B-Q8_0.gguf"),
    ("LiquidAI/LFM3-1.7B-GGUF", None),
    ("Qwen/Qwen3-1.7B-GGUF", None),
]

TICK_BUDGET_MS = 80.0
HEADROOM_TARGET_MS = 45.0  # leaves ~35 ms for AudioInputEncoder + DepthFormer + CodecDecoder


def get_rss_mb() -> float | None:
    try:
        import psutil  # type: ignore
        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return None


def bench_with_llama_bench(bin_path: str, gguf_path: str, threads: int, n_ctx: int, n_gen: int) -> dict[str, Any]:
    cmd = [
        bin_path,
        "-m", gguf_path,
        "-t", str(threads),
        "-p", "512",
        "-n", str(n_gen),
        "-d", str(n_ctx),
        "-r", "3",
        "-o", "json",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        return {"error": proc.stderr.strip() or proc.stdout.strip()}
    try:
        rows = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return {"error": f"Unparseable JSON from llama-bench: {proc.stdout[:400]}"}
    out: dict[str, Any] = {"backend": "llama-bench", "threads": threads, "n_ctx_depth": n_ctx}
    for row in rows:
        if row.get("n_gen", 0) > 0:
            tps = float(row["avg_ts"])
            out["tg_tok_per_s"] = round(tps, 2)
            out["tg_ms_per_tok"] = round(1000.0 / max(tps, 1e-6), 2)
            out["tg_std_ts"] = round(float(row.get("stddev_ts", 0.0)), 2)
        elif row.get("n_prompt", 0) > 0:
            out["pp_tok_per_s"] = round(float(row["avg_ts"]), 2)
    return out


def bench_with_llama_cpp_python(gguf_path: str, threads: int, n_ctx: int, n_gen: int) -> dict[str, Any]:
    from llama_cpp import Llama  # type: ignore

    rss_before = get_rss_mb()
    t0 = time.perf_counter()
    llm = Llama(model_path=gguf_path, n_ctx=n_ctx, n_threads=threads, n_gpu_layers=0, verbose=False)
    load_s = time.perf_counter() - t0
    # Warm up
    _ = llm("Hello", max_tokens=8, temperature=0.0)
    # Timed decode
    t1 = time.perf_counter()
    res = llm(
        "Explain briefly in simple conversational English how a train timetable works.",
        max_tokens=n_gen,
        temperature=0.0,
    )
    dt = time.perf_counter() - t1
    gen_toks = res["usage"]["completion_tokens"]
    tps = gen_toks / max(dt, 1e-6)
    rss_after = get_rss_mb()
    return {
        "backend": "llama-cpp-python",
        "threads": threads,
        "n_ctx": n_ctx,
        "load_s": round(load_s, 2),
        "gen_tokens": gen_toks,
        "tg_tok_per_s": round(tps, 2),
        "tg_ms_per_tok": round(1000.0 / max(tps, 1e-6), 2),
        "rss_before_mb": round(rss_before, 1) if rss_before is not None else None,
        "rss_after_mb": round(rss_after, 1) if rss_after is not None else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-file", action="append", default=[], help="REPO_ID::FILENAME")
    parser.add_argument("--llama-bench", default=shutil.which("llama-bench"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--n-ctx", type=int, default=1024)
    parser.add_argument("--n-gen", type=int, default=64)
    parser.add_argument("--out", default="eval/phase0_cpu_llm.json")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    targets: list[tuple[str, str]] = []
    for item in args.repo_file:
        repo, fname = item.split("::", 1)
        targets.append((repo, fname))

    if not targets:
        print("Pass --repo-file REPO_ID::FILENAME (exact GGUF filename verified on HF Hub).")
        return 2

    results: list[dict[str, Any]] = []
    for repo, fname in targets:
        print(f"\nDownloading/locating {repo} / {fname} ...", flush=True)
        path = hf_hub_download(repo_id=repo, filename=fname)
        size_mb = os.path.getsize(path) / (1024 * 1024)
        print(f"  path={path} ({size_mb:.1f} MB)", flush=True)
        if args.llama_bench:
            metrics = bench_with_llama_bench(args.llama_bench, path, args.threads, args.n_ctx, args.n_gen)
        else:
            metrics = bench_with_llama_cpp_python(path, args.threads, args.n_ctx, args.n_gen)
        entry = {"repo": repo, "file": fname, "size_mb": round(size_mb, 1), **metrics}
        if "tg_ms_per_tok" in entry:
            entry["fits_80ms_raw"] = entry["tg_ms_per_tok"] < TICK_BUDGET_MS
            entry["fits_45ms_target"] = entry["tg_ms_per_tok"] <= HEADROOM_TARGET_MS
        results.append(entry)
        print(f"  {json.dumps(entry)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
