"""Causal continuous AudioInputEncoder matching exact 12.5 Hz (80 ms) ticks.

Design highlights:
  - Pure-PyTorch causal log-mel frontend (16 kHz, 80 bins, 25 ms win, 10 ms hop).
    Left-pads by (win_length - hop_length) so mel frames never peek into the future.
  - 3x stride-2 causal depthwise-separable Conv1d downsampler (10 ms -> 80 ms exact!).
  - Stack of causal Conformer blocks (conv_kernel=5, causal left-window SWA, right=0,
    residual_weight=0.5 — informed by Gemma 4 E2B's streaming audio_config).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(
    sample_rate: int = 16000,
    n_fft: int = 512,
    n_mels: int = 80,
    f_min: float = 0.0,
    f_max: float | None = None,
) -> torch.Tensor:
    """Create triangular Slaney/HTK-style mel filterbank of shape [n_mels, n_fft//2 + 1]."""
    f_max = f_max if f_max is not None else sample_rate / 2.0
    m_min = _hz_to_mel(torch.tensor(f_min))
    m_max = _hz_to_mel(torch.tensor(f_max))
    m_pts = torch.linspace(m_min, m_max, n_mels + 2)
    hz_pts = _mel_to_hz(m_pts)
    fft_freqs = torch.linspace(0.0, sample_rate / 2.0, n_fft // 2 + 1)
    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        f_left, f_center, f_right = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        up = (fft_freqs - f_left) / (f_center - f_left + 1e-8)
        down = (f_right - fft_freqs) / (f_right - f_center + 1e-8)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0.0)
    return fb


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).to(x.dtype) * self.weight


class CausalLogMelFrontend(nn.Module):
    """Strictly causal 80-bin log-mel spectrogram extractor (10 ms hop @ 16 kHz)."""

    def __init__(
        self,
        sample_rate: int = 16000,
        n_mels: int = 80,
        win_length: int = 400,
        hop_length: int = 160,
        n_fft: int = 512,
    ) -> None:
        super().__init__()
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.left_pad = win_length - hop_length  # 240 samples -> exact T_mel = N // hop
        self.register_buffer("window", torch.hann_window(win_length), persistent=False)
        self.register_buffer(
            "mel_fb", build_mel_filterbank(sample_rate, n_fft, n_mels), persistent=False
        )

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, N] float -> mel: [B, N // hop_length, n_mels]."""
        if wav.dim() == 3:
            wav = wav.squeeze(1)
        x = F.pad(wav.float(), (self.left_pad, 0))
        frames = x.unfold(dimension=-1, size=self.win_length, step=self.hop_length)  # [B, T, win]
        windowed = frames * self.window.to(frames.dtype)
        spec = torch.fft.rfft(windowed, n=self.n_fft, dim=-1)
        power = spec.real.pow(2) + spec.imag.pow(2)  # [B, T, n_fft//2+1]
        mel = torch.matmul(power, self.mel_fb.to(power.dtype).t())
        return torch.log(mel.clamp_min(1e-6))


class CausalDepthwiseSubsample(nn.Module):
    """3x stride-2 causal depthwise-separable Conv1d: 10 ms (100 Hz) -> 80 ms (12.5 Hz)."""

    def __init__(self, in_ch: int = 80, channels: tuple[int, ...] = (128, 256, 512)) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        c_in = in_ch
        for c_out in channels:
            layers.append(_CausalDSConvStride2(c_in, c_out, kernel_size=3))
            c_in = c_out
        self.stages = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T_mel, in_ch] -> [B, T_mel // 8, channels[-1]]
        h = x.transpose(1, 2)  # [B, C, T]
        for stage in self.stages:
            h = stage(h)
        return h.transpose(1, 2)


class _CausalDSConvStride2(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 3) -> None:
        super().__init__()
        self.left_pad = kernel_size - 1
        self.dw = nn.Conv1d(c_in, c_in, kernel_size=kernel_size, stride=2, groups=c_in, bias=False)
        self.pw = nn.Conv1d(c_in, c_out, kernel_size=1, bias=False)
        self.norm = RMSNorm(c_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.pad(x, (self.left_pad, 0))
        h = self.pw(self.dw(h))
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        return F.silu(h)


class CausalConformerBlock(nn.Module):
    """Streaming-friendly causal Conformer block (Gemma 4-inspired residual_weight=0.5)."""

    def __init__(
        self,
        d_enc: int = 512,
        num_heads: int = 8,
        conv_kernel_size: int = 5,
        attention_context_left: int = 24,
        residual_weight: float = 0.5,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        assert d_enc % num_heads == 0
        self.d_enc = d_enc
        self.num_heads = num_heads
        self.head_dim = d_enc // num_heads
        self.context_left = attention_context_left
        self.residual_weight = residual_weight
        self.conv_left_pad = conv_kernel_size - 1

        # Half-step FFN 1
        self.ff1_norm = RMSNorm(d_enc)
        self.ff1 = nn.Sequential(
            nn.Linear(d_enc, d_enc * 4, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_enc * 4, d_enc, bias=False),
            nn.Dropout(dropout),
        )

        # Causal Sliding-Window Self-Attention
        self.attn_norm = RMSNorm(d_enc)
        self.qkv = nn.Linear(d_enc, d_enc * 3, bias=False)
        self.out_proj = nn.Linear(d_enc, d_enc, bias=False)
        self.attn_drop = dropout

        # Causal Depthwise Conv Module (GLU)
        self.conv_norm = RMSNorm(d_enc)
        self.pw_in = nn.Conv1d(d_enc, d_enc * 2, kernel_size=1, bias=False)
        self.dw = nn.Conv1d(d_enc, d_enc, kernel_size=conv_kernel_size, groups=d_enc, bias=False)
        self.conv_ln = RMSNorm(d_enc)
        self.pw_out = nn.Conv1d(d_enc, d_enc, kernel_size=1, bias=False)
        self.conv_drop = nn.Dropout(dropout)

        # Half-step FFN 2
        self.ff2_norm = RMSNorm(d_enc)
        self.ff2 = nn.Sequential(
            nn.Linear(d_enc, d_enc * 4, bias=False),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_enc * 4, d_enc, bias=False),
            nn.Dropout(dropout),
        )
        self.final_norm = RMSNorm(d_enc)

    def _causal_swa_mask(self, T: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        idx = torch.arange(T, device=device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        allowed = (diff >= 0) & (diff <= self.context_left)
        mask = torch.zeros((T, T), device=device, dtype=dtype)
        return mask.masked_fill(~allowed, float("-inf"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, d_enc]
        B, T, _ = x.shape
        x = x + self.residual_weight * self.ff1(self.ff1_norm(x))

        h = self.attn_norm(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        attn_mask = self._causal_swa_mask(T, x.device, q.dtype)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=self.attn_drop if self.training else 0.0
        )
        a = a.transpose(1, 2).contiguous().view(B, T, self.d_enc)
        x = x + self.out_proj(a)

        c = self.conv_norm(x).transpose(1, 2)
        c = F.glu(self.pw_in(c), dim=1)
        c = self.dw(F.pad(c, (self.conv_left_pad, 0)))
        c = F.silu(self.conv_ln(c.transpose(1, 2)).transpose(1, 2))
        c = self.conv_drop(self.pw_out(c).transpose(1, 2))
        x = x + c

        x = x + self.residual_weight * self.ff2(self.ff2_norm(x))
        return self.final_norm(x)


@dataclass
class AudioEncoderConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    win_length: int = 400
    hop_length: int = 160
    conv_channels: tuple[int, ...] = (128, 256, 512)
    d_enc: int = 512
    num_layers: int = 6
    num_heads: int = 8
    conv_kernel_size: int = 5
    attention_context_left: int = 24
    attention_context_right: int = 0
    residual_weight: float = 0.5
    dropout: float = 0.05


class AudioInputEncoder(nn.Module):
    """Continuous causal speech encoder: 16 kHz PCM -> 12.5 Hz vectors [B, T, d_enc]."""

    def __init__(self, cfg: AudioEncoderConfig) -> None:
        super().__init__()
        if cfg.attention_context_right != 0:
            raise ValueError("AudioInputEncoder must remain strictly causal (attention_context_right == 0).")
        self.cfg = cfg
        self.frontend = CausalLogMelFrontend(
            sample_rate=cfg.sample_rate,
            n_mels=cfg.n_mels,
            win_length=cfg.win_length,
            hop_length=cfg.hop_length,
        )
        self.subsample = CausalDepthwiseSubsample(cfg.n_mels, cfg.conv_channels)
        self.in_proj = (
            nn.Identity()
            if cfg.conv_channels[-1] == cfg.d_enc
            else nn.Linear(cfg.conv_channels[-1], cfg.d_enc, bias=False)
        )
        self.blocks = nn.ModuleList(
            [
                CausalConformerBlock(
                    d_enc=cfg.d_enc,
                    num_heads=cfg.num_heads,
                    conv_kernel_size=cfg.conv_kernel_size,
                    attention_context_left=cfg.attention_context_left,
                    residual_weight=cfg.residual_weight,
                    dropout=cfg.dropout,
                )
                for _ in range(cfg.num_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.d_enc)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: [B, N] where N = 1280 * T (16 kHz) -> [B, T, d_enc] @ 12.5 Hz."""
        mel = self.frontend(wav)
        return self.forward_mel(mel)

    def forward_mel(self, mel: torch.Tensor) -> torch.Tensor:
        """mel: [B, 8*T, n_mels] -> [B, T, d_enc]."""
        h = self.in_proj(self.subsample(mel))
        for blk in self.blocks:
            h = blk(h)
        return self.out_norm(h)
