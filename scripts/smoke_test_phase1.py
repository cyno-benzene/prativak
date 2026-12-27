"""Phase 1 architecture invariants & overfit smoke test (offline, no downloads)."""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

import torch
import yaml

from src.hf_checkpoint import load_checkpoint, save_checkpoint
from src.model import PrativakModel
from src.train import build_smoke_config


def main() -> int:
    torch.manual_seed(0)
    base_cfg = yaml.safe_load(Path("configs/v0.1_qwen35_0.8b.yaml").read_text(encoding="utf-8"))
    cfg = build_smoke_config(base_cfg)

    for mode in ("parallel", "ar"):
        c = {**cfg, "depthformer": {**cfg["depthformer"], "mode": mode}}
        model = PrativakModel(c)
        model.eval()

        # 1. Causality test: perturb future PCM (ticks 6..11) and verify ticks 0..5 stay identical
        T = 12
        wav1 = torch.randn(1, T * 1280)
        wav2 = wav1.clone()
        wav2[:, 6 * 1280 :] = torch.randn_like(wav2[:, 6 * 1280 :])
        with torch.no_grad():
            f1 = model.audio_encoder(wav1)
            f2 = model.audio_encoder(wav2)
        assert f1.shape == (1, T, cfg["audio_encoder"]["d_enc"]), f"Bad encoder shape: {f1.shape}"
        max_leak = (f1[:, :6] - f2[:, :6]).abs().max().item()
        assert max_leak < 1e-4, f"CAUSALITY LEAK detected: {max_leak}"
        print(f"[{mode}] encoder shape={tuple(f1.shape)}  causality_max_leak={max_leak:.2e} OK")

        # 2. Forward + loss check
        B = 1
        agent_text_in = torch.zeros(B, T, dtype=torch.long)
        agent_codes_in = torch.zeros(B, T, c["codec"]["num_codebooks"], dtype=torch.long)
        target_text = torch.randint(1, 200, (B, T))
        target_codes = torch.randint(0, c["codec"]["codebook_size"], (B, T, c["codec"]["num_codebooks"]))
        vad = torch.randint(0, 2, (B, T)).float()
        trans = torch.zeros(B, T)
        trans[:, 4] = 1.0

        out = model(
            user_wav=wav1,
            agent_text_in=agent_text_in,
            agent_codes_in=agent_codes_in,
            target_text=target_text,
            target_codes=target_codes,
            user_vad_target=vad,
            transition_mask=trans,
        )
        assert out["code_logits"].shape == (B, T, c["codec"]["num_codebooks"], c["codec"]["codebook_size"])
        assert torch.isfinite(out["loss"])
        print(f"[{mode}] forward loss={out['loss'].item():.4f} OK")

        # 3. Save & resume round-trip check
        tmp = Path(tempfile.mkdtemp(prefix="prativak_ckpt_"))
        try:
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
            save_checkpoint(tmp, model, opt, None, step=7, cfg=c, metrics={"loss": float(out["loss"].detach())})
            state = load_checkpoint(str(tmp / "latest"), model, opt, None)
            assert state["step"] == 7, f"Resume step mismatch: {state['step']}"
            print(f"[{mode}] save/resume round-trip OK ({state['num_loaded_tensors']} tensors)")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print("\nALL PHASE 1 CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
