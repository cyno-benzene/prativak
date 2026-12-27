"""Standardized local + Hugging Face Hub checkpoint save/resume helpers.

Path convention on `lokit2356/atomic`:
  <prefix>/<stage>/latest/         (config.yaml, trainer_state.json, trainable_weights.pt)
  <prefix>/<stage>/step-NNNNNN/    (snapshot)

Stores ONLY trainable weights (LoRA adapters + audio encoder/projector/DepthFormer/VAD),
keeping checkpoints small and fast to sync across Kaggle/Colab/RunPod nodes.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml


def save_checkpoint(
    out_dir: Path,
    model: Any,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    step: int,
    cfg: dict[str, Any],
    metrics: dict[str, float] | None = None,
    keep_last_n: int = 2,
) -> Path:
    step_dir = out_dir / f"step-{step:06d}"
    step_dir.mkdir(parents=True, exist_ok=True)

    trainable = model.trainable_state_dict()
    torch.save(trainable, step_dir / "trainable_weights.pt")
    torch.save(optimizer.state_dict(), step_dir / "optimizer.pt")
    if scaler is not None:
        torch.save(scaler.state_dict(), step_dir / "scaler.pt")

    state = {
        "step": step,
        "metrics": metrics or {},
        "num_trainable_tensors": len(trainable),
        "rng_state": torch.random.get_rng_state().tolist()[:16],
    }
    (step_dir / "trainer_state.json").write_text(json.dumps(state, indent=2), encoding="utf-8")
    (step_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # Mirror to latest/
    latest_dir = out_dir / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    shutil.copytree(step_dir, latest_dir)

    # Prune old step-* dirs
    step_dirs = sorted(p for p in out_dir.glob("step-*") if p.is_dir())
    for old in step_dirs[: max(0, len(step_dirs) - keep_last_n)]:
        shutil.rmtree(old, ignore_errors=True)

    return step_dir


def resolve_checkpoint_dir(resume_from: str) -> Path:
    """Resolve local path OR `hf://<repo_id>/<path_in_repo>` checkpoint directory."""
    if resume_from.startswith("hf://"):
        from huggingface_hub import snapshot_download

        stripped = resume_from[len("hf://") :]
        parts = stripped.split("/")
        repo_id = "/".join(parts[:2])
        subpath = "/".join(parts[2:])
        local = Path(snapshot_download(repo_id=repo_id, allow_patterns=[f"{subpath}/*"]))
        return local / subpath
    return Path(resume_from)


def load_checkpoint(
    resume_from: str,
    model: Any,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    map_location: str = "cpu",
) -> dict[str, Any]:
    ckpt_dir = resolve_checkpoint_dir(resume_from)
    weights = torch.load(ckpt_dir / "trainable_weights.pt", map_location=map_location, weights_only=True)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    if optimizer is not None and (ckpt_dir / "optimizer.pt").is_file():
        optimizer.load_state_dict(torch.load(ckpt_dir / "optimizer.pt", map_location=map_location, weights_only=False))
    if scaler is not None and (ckpt_dir / "scaler.pt").is_file():
        scaler.load_state_dict(torch.load(ckpt_dir / "scaler.pt", map_location=map_location, weights_only=False))
    state = json.loads((ckpt_dir / "trainer_state.json").read_text(encoding="utf-8"))
    state["unexpected_keys"] = list(unexpected)
    state["num_loaded_tensors"] = len(weights)
    return state


def push_checkpoint_to_hf(local_step_dir: Path, repo_id: str, path_in_repo: str) -> None:
    """Upload a checkpoint folder to HF Model Hub (never pushes raw base weights)."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.upload_folder(
        repo_id=repo_id,
        folder_path=str(local_step_dir),
        path_in_repo=path_in_repo,
        repo_type="model",
        commit_message=f"Upload checkpoint {path_in_repo}",
    )
