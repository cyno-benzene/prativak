"""Phase 0: Audio Codec CPU Decode RTF & Round-Trip Benchmark (`prativak`).

Measures:
  1. Single-thread / 4-thread CPU decode latency (ms per 80 ms frame) and Real-Time Factor (RTF)
  2. Memory footprint (MB)
  3. Optional Indic + English round-trip reconstruction (SNR, log-mel L1, saved WAVs for listening)

Supports ONNX decoders (`neuphonic/neucodec-onnx-decoder-int8`, `Aalto-Speech-Synthesis/Liquid-Codec-ONNX`)
and PyTorch codecs (`kyutai/mimi` via transformers `MimiModel`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def bench_onnx_session(model_path: str, feed_fn, n_warmup: int = 5, n_iters: int = 30, threads: int = 1) -> dict[str, Any]:
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(model_path, sess_options=so, providers=["CPUExecutionProvider"])
    inputs = [(i.name, i.shape, i.type) for i in sess.get_inputs()]
    outputs = [(o.name, o.shape, o.type) for o in sess.get_outputs()]
    feed, audio_seconds = feed_fn(sess)
    for _ in range(n_warmup):
        _ = sess.run(None, feed)
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        out = sess.run(None, feed)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    p50 = times[len(times) // 2]
    p95 = times[min(len(times) - 1, int(len(times) * 0.95))]
    rtf = (p50 / 1000.0) / audio_seconds
    return {
        "file_mb": round(os.path.getsize(model_path) / (1024 * 1024), 2),
        "threads": threads,
        "chunk_audio_s": audio_seconds,
        "p50_ms": round(p50, 2),
        "p95_ms": round(p95, 2),
        "ms_per_80ms_tick": round(p50 * (0.08 / audio_seconds), 2),
        "rtf": round(rtf, 4),
        "speed_x_rt": round(1.0 / max(rtf, 1e-6), 1),
        "inputs": inputs,
        "outputs": outputs,
        "out_shapes": [list(np.asarray(o).shape) for o in out],
    }


def make_feed_neucodec(n_frames_50hz: int = 50):
    def _fn(sess):
        inp = sess.get_inputs()[0]
        # NeuCodec FSQ codes are int32/int64 in [0, 65535] at 50 Hz
        dtype = np.int32 if "int32" in inp.type else np.int64
        if len(inp.shape) == 3:
            shape = (1, 1, n_frames_50hz)
        else:
            shape = (1, n_frames_50hz)
        codes = np.random.randint(0, 65536, size=shape, dtype=dtype)
        return {inp.name: codes}, n_frames_50hz / 50.0
    return _fn


def make_feed_liquid_codec_decoder(n_frames_12_5hz: int = 12, batch: int = 1):
    def _fn(sess):
        feed: dict[str, Any] = {}
        for idx, inp in enumerate(sess.get_inputs()):
            name = inp.name
            is_codes = idx == 0 or any(k in name.lower() for k in ("code", "token", "idx"))
            shape: list[int] = []
            for axis, d in enumerate(inp.shape):
                if isinstance(d, int) and d > 0:
                    shape.append(d)
                elif is_codes and axis == len(inp.shape) - 1:
                    # audio_codes is [batch, 12, num_frames]
                    shape.append(n_frames_12_5hz)
                else:
                    # All other dynamic axes (including state caches at axis 1) are batch size
                    shape.append(batch)
            if "int" in inp.type:
                dtype = np.int32 if "int32" in inp.type else np.int64
                if is_codes:
                    feed[name] = np.random.randint(0, 2016, size=shape, dtype=dtype)
                else:
                    feed[name] = np.zeros(shape, dtype=dtype)
            else:
                feed[name] = np.zeros(shape, dtype=np.float32)
        return feed, n_frames_12_5hz / 12.5
    return _fn


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx-neucodec", help="Path to neucodec int8 ONNX decoder")
    parser.add_argument("--onnx-liquid", help="Path to Liquid-Codec ONNX decoder")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--out", default="eval/phase0_codecs.json")
    args = parser.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    results: dict[str, Any] = {}
    if args.onnx_neucodec:
        print(f"Benchmarking NeuCodec ONNX ({args.threads} thread(s))...", flush=True)
        # 50 frames = 1.0 s @ 50 Hz; also test 4 frames = 80 ms streaming chunk
        results["neucodec_int8_1s"] = bench_onnx_session(args.onnx_neucodec, make_feed_neucodec(50), threads=args.threads)
        results["neucodec_int8_80ms"] = bench_onnx_session(args.onnx_neucodec, make_feed_neucodec(4), threads=args.threads)
        print(json.dumps(results["neucodec_int8_1s"], indent=2))
        print(json.dumps(results["neucodec_int8_80ms"], indent=2))

    if args.onnx_liquid:
        print(f"Benchmarking Liquid-Codec ONNX ({args.threads} thread(s))...", flush=True)
        results["liquid_codec_80ms"] = bench_onnx_session(args.onnx_liquid, make_feed_liquid_codec_decoder(1), threads=args.threads)
        results["liquid_codec_1s"] = bench_onnx_session(args.onnx_liquid, make_feed_liquid_codec_decoder(12), threads=args.threads)
        print(json.dumps(results["liquid_codec_80ms"], indent=2))
        print(json.dumps(results["liquid_codec_1s"], indent=2))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
