"""Inspect GGUF v3 metadata & tensor byte breakdown (pure Python stdlib, no deps).

Reports exact parameter/byte split (embeddings vs body vs lm_head), architecture hyperparams,
and KV cache size for a 4,096-token sliding-window conversation (5.5 min @ 12.5 Hz).
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

# GGUF metadata value types
TYPE_READERS: dict[int, str] = {
    0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
    6: "f", 7: "?", 10: "Q", 11: "q", 12: "d",
}

# Approximate bytes per element for common GGML tensor types (block_size, type_size_bytes)
GGML_TYPE_INFO: dict[int, tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    30: ("BF16", 1, 2),
}


def read_str(f) -> str:
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", errors="replace")


def read_val(f, vtype: int) -> Any:
    if vtype == 8:
        return read_str(f)
    if vtype == 9:
        etype, count = struct.unpack("<IQ", f.read(12))
        if count > 2000:
            # Skip huge token/merge arrays quickly
            if etype == 8:
                for _ in range(count):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
            else:
                f.seek(struct.calcsize(TYPE_READERS[etype]) * count, 1)
            return f"<array[{count}]>"
        return [read_val(f, etype) for _ in range(count)]
    fmt = TYPE_READERS[vtype]
    return struct.unpack(f"<{fmt}", f.read(struct.calcsize(fmt)))[0]


def inspect_gguf(path: Path) -> dict[str, Any]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {path} (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            k = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            meta[k] = read_val(f, vtype)

        emb_bytes = 0
        out_bytes = 0
        body_bytes = 0
        type_counts: dict[str, int] = {}
        for _ in range(n_tensors):
            name = read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{n_dims}Q", f.read(8 * n_dims))
            ttype, _offset = struct.unpack("<IQ", f.read(12))
            n_elem = 1
            for d in dims:
                n_elem *= d
            tname, bsz, tsz = GGML_TYPE_INFO.get(ttype, (f"T{ttype}", 1, 0))
            n_bytes = (n_elem // bsz) * tsz if bsz else 0
            type_counts[tname] = type_counts.get(tname, 0) + 1
            if "token_embd" in name:
                emb_bytes += n_bytes
            elif name == "output.weight":
                out_bytes += n_bytes
            else:
                body_bytes += n_bytes

    arch = meta.get("general.architecture", "?")
    def mget(suffix: str, default=None):
        return meta.get(f"{arch}.{suffix}", default)

    n_layer = mget("block_count", 0)
    d_model = mget("embedding_length", 0)
    n_head = mget("attention.head_count", 0)
    n_kv_raw = mget("attention.head_count_kv", n_head)
    head_dim = mget("attention.key_length", d_model // n_head if n_head else 0)
    val_dim = mget("attention.value_length", head_dim)
    swa = mget("attention.sliding_window", None)
    swa_pattern = mget("attention.sliding_window_pattern", None)
    full_attn_interval = mget("full_attention_interval", None)

    # Estimate KV cache @ 4096 tokens in FP16 (2 B/elem) and Q8_0 (1.0625 B/elem)
    kv_ctx = 4096
    kv_elems = 0
    for i in range(n_layer):
        # Hybrid linear-attention architectures (e.g. Qwen3.5 Gated DeltaNet) only keep KV cache on full-attn layers
        if full_attn_interval and isinstance(full_attn_interval, int) and full_attn_interval > 1:
            if (i + 1) % full_attn_interval != 0:
                continue
        if isinstance(n_kv_raw, list):
            n_kv_i = int(n_kv_raw[i]) if i < len(n_kv_raw) else 0
        else:
            n_kv_i = int(n_kv_raw or 0)
        if n_kv_i == 0:
            continue
        ctx_i = kv_ctx
        if swa and isinstance(swa, int) and swa > 0:
            if isinstance(swa_pattern, list) and i < len(swa_pattern):
                if swa_pattern[i]:
                    ctx_i = min(kv_ctx, swa)
            elif arch == "gemma3":
                # Gemma 3 uses 5 local : 1 global (every 6th layer is global)
                if (i + 1) % 6 != 0:
                    ctx_i = min(kv_ctx, swa)
        kv_elems += n_kv_i * (head_dim + val_dim) * ctx_i

    # Active bytes read per decode step: body + output head (if untied, else token_embd)
    lm_head_bytes = out_bytes if out_bytes > 0 else emb_bytes
    tied = out_bytes == 0
    active_read_mb = (body_bytes + lm_head_bytes) / (1024 * 1024)
    body_only_mb = body_bytes / (1024 * 1024)

    return {
        "file": path.name,
        "file_mb": round(path.stat().st_size / (1024 * 1024), 1),
        "gguf_version": version,
        "arch": arch,
        "n_layer": n_layer,
        "d_model": d_model,
        "n_head": n_head,
        "n_kv": n_kv_raw,
        "head_dim": head_dim,
        "sliding_window": swa,
        "tied_embeddings": tied,
        "emb_mb": round(emb_bytes / (1024 * 1024), 1),
        "output_head_mb": round(out_bytes / (1024 * 1024), 1),
        "body_mb": round(body_only_mb, 1),
        "active_read_per_tok_mb": round(active_read_mb, 1),
        "kv_cache_4k_fp16_mb": round(kv_elems * 2 / (1024 * 1024), 1),
        "kv_cache_4k_q8_mb": round(kv_elems * 1.0625 / (1024 * 1024), 1),
        "est_ms_at_25gbps_with_head": round(active_read_mb / 25.6, 1),
        "est_ms_at_25gbps_no_head": round(body_only_mb / 25.6, 1),
        "est_ms_at_35gbps_with_head": round(active_read_mb / 35.84, 1),
        "est_ms_at_60gbps_with_head": round(active_read_mb / 61.44, 1),
        "tensor_types": type_counts,
    }


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        paths = sorted(Path(".cache/gguf").glob("*.gguf"))
    results = []
    for p in paths:
        info = inspect_gguf(p)
        results.append(info)
        print(json.dumps(info, indent=2))
    out = Path("eval/phase0_gguf_analysis.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
