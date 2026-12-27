"""SwiGLU AudioProjector bridging continuous AudioInputEncoder -> DuplexBackbone."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio_encoder import RMSNorm


class AudioProjector(nn.Module):
    """2-layer SwiGLU + RMSNorm projector: [B, T, d_enc] -> [B, T, d_model]."""

    def __init__(
        self,
        d_enc: int = 512,
        d_model: int = 1024,
        expansion: float = 2.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        d_hidden = int(d_model * expansion)
        self.in_norm = RMSNorm(d_enc)
        self.w_gate = nn.Linear(d_enc, d_hidden, bias=False)
        self.w_up = nn.Linear(d_enc, d_hidden, bias=False)
        self.w_down = nn.Linear(d_hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)
        self.out_norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_norm(x)
        h = F.silu(self.w_gate(h)) * self.w_up(h)
        h = self.drop(self.w_down(h))
        return self.out_norm(h)
