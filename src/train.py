"""Unified resumable 4-stage trainer for prativak.

Supports:
  - `--precision bf16` (L4/A100/RTX 40+)
  - `--precision fp16` + GradScaler + grad clip 1.0 (GTX 1650 / Kaggle T4)
  - `--precision fp32` (CPU smoke tests)
  - `--smoke-test` (tiny 20-sample overfit proof + optional save/resume check)
  - `--resume-from <local_dir | hf://lokit2356/atomic/v0.1/...>`
  - `--push-every-steps N` to sync compact trainable checkpoints to HF Hub
"""

from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader

from src.data import SyntheticOverfitDataset, make_webdataset_stream
from src.hf_checkpoint import load_checkpoint, push_checkpoint_to_hf, save_checkpoint
from src.model import PrativakModel
from src.tokens import register_control_tokens


def stage_loss_mask(stage: str) -> dict[str, bool]:
    if stage == "stage1-asr":
        return {"text": True, "audio": False, "vad": True}
    if stage == "stage2-tts":
        return {"text": True, "audio": True, "vad": False}
    return {"text": True, "audio": True, "vad": True}


def lr_at_step(step: int, base_lr: float, warmup: int, max_steps: int) -> float:
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, max_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return base_lr * 0.1 + 0.9 * base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_smoke_config(base_cfg: dict[str, Any]) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg["backbone"] = {
        "model_id": "tiny",
        "d_model": 256,
        "vocab_size": 1024,
        "num_layers": 2,
        "n_head": 4,
    }
    cfg["audio_encoder"]["conv_channels"] = [64, 128, 128]
    cfg["audio_encoder"]["d_enc"] = 128
    cfg["audio_encoder"]["num_layers"] = 2
    cfg["audio_encoder"]["num_heads"] = 4
    cfg["projector"]["d_enc"] = 128
    cfg["projector"]["d_model"] = 256
    cfg["depthformer"]["d_depth"] = 128
    cfg["depthformer"]["num_layers"] = 2
    cfg["depthformer"]["num_heads"] = 4
    cfg["codec"]["num_codebooks"] = 4
    cfg["codec"]["codebook_size"] = 128
    return cfg


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    parser = argparse.ArgumentParser(description="Train prativak full-duplex model")
    parser.add_argument("--config", default="configs/v0.1_qwen35_0.8b.yaml")
    parser.add_argument("--stage", default=None, help="Override training.stage")
    parser.add_argument("--precision", choices=["fp16", "bf16", "fp32"], default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--smoke-test", action="store_true", help="20-sample tiny overfit smoke test")
    parser.add_argument("--data-urls", nargs="+", default=None, help="Local or hf://datasets/... .tar shard paths")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--push-every-steps", type=int, default=0)
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.smoke_test:
        cfg = build_smoke_config(cfg)

    tcfg = cfg["training"]
    stage = args.stage or tcfg["stage"]
    precision = args.precision or ("fp32" if args.device == "cpu" else tcfg["precision"])
    max_steps = args.max_steps or (60 if args.smoke_test else int(tcfg["max_steps"]))
    base_lr = args.lr or (3e-3 if args.smoke_test else float(tcfg["lr"]))
    grad_accum = args.grad_accum or (1 if args.smoke_test else int(tcfg["grad_accum_steps"]))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    warmup = 5 if args.smoke_test else int(tcfg.get("warmup_steps", 50))
    out_dir = Path(args.output_dir or tcfg["output_dir"]) / stage
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    amp_enabled = device.type == "cuda" and precision in ("fp16", "bf16")
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    use_scaler = device.type == "cuda" and precision == "fp16"

    print(
        f"prativak train | stage={stage} | device={device} | precision={precision} "
        f"| backbone={cfg['backbone']['model_id']} | max_steps={max_steps}",
        flush=True,
    )

    vocab_override = None
    tokenizer = None
    pad_id = 0
    if args.data_urls and not args.smoke_test:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(cfg["backbone"]["model_id"])
        ctrl, vocab_override = register_control_tokens(tokenizer)
        pad_id = ctrl.pad
        print(f"Registered control tokens (pad_id={pad_id}, vocab={vocab_override})", flush=True)

    model = PrativakModel(cfg, vocab_size_override=vocab_override).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Params: trainable={n_train:,} / total={n_total:,}", flush=True)

    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=base_lr,
        weight_decay=float(tcfg.get("weight_decay", 0.01)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_step = 0
    if args.resume_from:
        state = load_checkpoint(args.resume_from, model, optimizer, scaler, map_location=str(device))
        start_step = int(state["step"])
        print(f"Resumed from {args.resume_from} at step={start_step} (loaded {state['num_loaded_tensors']} tensors)", flush=True)

    if args.data_urls and not args.smoke_test:
        ds = make_webdataset_stream(
            args.data_urls,
            tokenizer=tokenizer,
            pad_id=pad_id,
            num_codebooks=int(cfg["codec"]["num_codebooks"]),
        )
        # Variable-length utterances: batch_size=1 + grad_accum_steps
        loader = DataLoader(ds, batch_size=1)
        print(f"Streaming WebDataset shards: {args.data_urls}", flush=True)
    else:
        ds = SyntheticOverfitDataset(
            num_samples=20 if args.smoke_test else 64,
            num_ticks=12 if args.smoke_test else 25,
            num_codebooks=int(cfg["codec"]["num_codebooks"]),
            codebook_size=int(cfg["codec"]["codebook_size"]),
            vocab_size=int(cfg["backbone"]["vocab_size"]),
        )
        loader = DataLoader(ds, batch_size=int(tcfg.get("batch_size", 1)), shuffle=True, drop_last=False)
    data_iter = iter(loader)
    mask = stage_loss_mask(stage)

    model.train()
    last_metrics: dict[str, float] = {}
    t0 = time.perf_counter()

    for step in range(start_step, max_steps):
        cur_lr = lr_at_step(step, base_lr, warmup, max_steps)
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(**batch, stage_mask=mask)
                loss = out["loss"] / grad_accum
            if scaler is not None and use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            step_loss += float(loss.detach())

        if scaler is not None and use_scaler:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        last_metrics = {
            "loss": round(step_loss, 4),
            "loss_text": round(float(out["loss_text"]), 4),
            "loss_sem": round(float(out["loss_sem"]), 4),
            "loss_ac": round(float(out["loss_ac"]), 4),
            "loss_vad": round(float(out["loss_vad"]), 4),
            "lr": round(cur_lr, 6),
        }
        if (step + 1) % max(1, (10 if args.smoke_test else int(tcfg.get("log_every_steps", 10)))) == 0 or step == start_step:
            dt = time.perf_counter() - t0
            print(f"step={step+1:05d}/{max_steps}  {last_metrics}  elapsed={dt:.1f}s", flush=True)

        save_every = int(tcfg.get("save_every_steps", 500))
        if not args.smoke_test and (step + 1) % save_every == 0:
            saved = save_checkpoint(out_dir, model, optimizer, scaler, step + 1, cfg, last_metrics, int(tcfg.get("keep_last_n_checkpoints", 2)))
            print(f"Saved checkpoint: {saved}", flush=True)
            if args.push_every_steps and (step + 1) % args.push_every_steps == 0:
                prefix = f"{cfg['repos']['checkpoint_prefix']}/{stage}"
                push_checkpoint_to_hf(saved, cfg["repos"]["hf_model_repo"], f"{prefix}/{saved.name}")
                push_checkpoint_to_hf(out_dir / "latest", cfg["repos"]["hf_model_repo"], f"{prefix}/latest")

    saved = save_checkpoint(out_dir, model, optimizer, scaler, max_steps, cfg, last_metrics, int(tcfg.get("keep_last_n_checkpoints", 2)))
    print(f"Final checkpoint saved: {saved}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
