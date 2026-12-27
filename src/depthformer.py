"""DepthFormer — compact multi-codebook acoustic head for 12.5 Hz neural codecs.

Supports two modes controlled by YAML:
  - "parallel" (default, LFM3-Omni style): predicts semantic codebook k=0 first, then
    refines codebooks k=1..K-1 in ONE parallel forward pass (fast on CPU!).
  - "ar" (Moshi fallback): small causal autoregressive transformer over k=0..K-1.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio_encoder import RMSNorm


class _DepthBlock(nn.Module):
    def __init__(self, d_depth: int, num_heads: int, ffn_mult: float, dropout: float) -> None:
        super().__init__()
        self.d_depth = d_depth
        self.num_heads = num_heads
        self.head_dim = d_depth // num_heads
        d_ff = int(d_depth * ffn_mult)

        self.norm1 = RMSNorm(d_depth)
        self.qkv = nn.Linear(d_depth, d_depth * 3, bias=False)
        self.o_proj = nn.Linear(d_depth, d_depth, bias=False)
        self.attn_drop = dropout

        self.norm2 = RMSNorm(d_depth)
        self.w_gate = nn.Linear(d_depth, d_ff, bias=False)
        self.w_up = nn.Linear(d_depth, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_depth, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, is_causal: bool = False) -> torch.Tensor:
        B, S, _ = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.num_heads, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=is_causal, dropout_p=self.attn_drop if self.training else 0.0
        )
        a = a.transpose(1, 2).contiguous().view(B, S, self.d_depth)
        x = x + self.drop(self.o_proj(a))

        f = self.norm2(x)
        f = self.w_down(F.silu(self.w_gate(f)) * self.w_up(f))
        return x + self.drop(f)


@dataclass
class DepthFormerConfig:
    mode: str = "parallel"
    d_model: int = 1024
    d_depth: int = 512
    num_layers: int = 3
    num_heads: int = 8
    ffn_mult: float = 2.667
    num_codebooks: int = 12
    codebook_size: int = 2016
    dropout: float = 0.05


class DepthFormer(nn.Module):
    """Predicts K codec tokens per 80 ms tick conditioned on (h_t, text_tok_emb_t)."""

    def __init__(self, cfg: DepthFormerConfig) -> None:
        super().__init__()
        if cfg.mode not in ("parallel", "ar"):
            raise ValueError(f"Unsupported DepthFormer mode: {cfg.mode!r}")
        self.cfg = cfg
        self.cond_proj = nn.Linear(cfg.d_model * 2, cfg.d_depth, bias=False)
        self.cond_norm = RMSNorm(cfg.d_depth)

        # Per-codebook embeddings (also used to summarize prev_agent_audio_{t-1} for main LM)
        self.code_embs = nn.ModuleList(
            [nn.Embedding(cfg.codebook_size, cfg.d_depth) for _ in range(cfg.num_codebooks)]
        )
        self.summary_proj = nn.Linear(cfg.d_depth, cfg.d_model, bias=False)

        # Learned queries for parallel acoustic refinement (codebooks 1..K-1)
        self.ac_queries = nn.Parameter(torch.randn(1, cfg.num_codebooks - 1, cfg.d_depth) * 0.02)

        self.blocks = nn.ModuleList(
            [
                _DepthBlock(cfg.d_depth, cfg.num_heads, cfg.ffn_mult, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )
        self.out_norm = RMSNorm(cfg.d_depth)
        self.heads = nn.ModuleList(
            [nn.Linear(cfg.d_depth, cfg.codebook_size, bias=False) for _ in range(cfg.num_codebooks)]
        )

    def summarize_codes(self, codes: torch.Tensor) -> torch.Tensor:
        """Sum embeddings across K codebooks -> single [B, T, d_model] vector per tick."""
        total = torch.zeros(
            codes.shape[0], codes.shape[1], self.cfg.d_depth,
            device=codes.device, dtype=self.summary_proj.weight.dtype,
        )
        for k, emb in enumerate(self.code_embs):
            total = total + emb(codes[..., k]).to(total.dtype)
        return self.summary_proj(total)

    def forward(
        self,
        hidden_states: torch.Tensor,
        text_emb: torch.Tensor,
        target_codes: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Returns logits of shape [B, T, K, codebook_size].

        During training pass `target_codes` [B, T, K] for teacher forcing.
        During inference (`target_codes=None`), samples greedily for k=0 (parallel) or all k (ar).
        """
        B, T, _ = hidden_states.shape
        K = self.cfg.num_codebooks
        cond = self.cond_norm(self.cond_proj(torch.cat([hidden_states, text_emb], dim=-1)))
        cond = cond.reshape(B * T, 1, self.cfg.d_depth)

        if self.cfg.mode == "parallel":
            # Step 1: semantic anchor k=0 from cond
            logits_0 = self.heads[0](self.out_norm(cond)).squeeze(1)  # [B*T, V]
            if target_codes is not None:
                c0 = target_codes[..., 0].reshape(B * T)
            else:
                c0 = logits_0.argmax(dim=-1)
            c0_emb = self.code_embs[0](c0).unsqueeze(1).to(cond.dtype)  # [B*T, 1, d_depth]

            # Step 2: refine k=1..K-1 in parallel
            queries = self.ac_queries.expand(B * T, -1, -1).to(cond.dtype)
            seq = torch.cat([cond + c0_emb, queries], dim=1)  # [B*T, K, d_depth]
            for blk in self.blocks:
                seq = blk(seq, is_causal=False)
            seq = self.out_norm(seq)
            ac_logits = [self.heads[k](seq[:, k, :]) for k in range(1, K)]
            logits = torch.stack([logits_0] + ac_logits, dim=1)  # [B*T, K, V]
            return logits.view(B, T, K, self.cfg.codebook_size)

        # AR fallback mode (Moshi-style causal sequence across K)
        if target_codes is not None:
            prev_embs = [
                self.code_embs[k](target_codes[..., k].reshape(B * T)).unsqueeze(1).to(cond.dtype)
                for k in range(K - 1)
            ]
            seq = torch.cat([cond] + prev_embs, dim=1)  # [B*T, K, d_depth]
            for blk in self.blocks:
                seq = blk(seq, is_causal=True)
            seq = self.out_norm(seq)
            logits = torch.stack([self.heads[k](seq[:, k, :]) for k in range(K)], dim=1)
            return logits.view(B, T, K, self.cfg.codebook_size)

        # Greedy AR decoding
        seq = cond
        all_logits = []
        for k in range(K):
            h = seq
            for blk in self.blocks:
                h = blk(h, is_causal=True)
            lg = self.heads[k](self.out_norm(h[:, -1, :]))
            all_logits.append(lg)
            if k < K - 1:
                ck = lg.argmax(dim=-1)
                seq = torch.cat([seq, self.code_embs[k](ck).unsqueeze(1).to(seq.dtype)], dim=1)
        return torch.stack(all_logits, dim=1).view(B, T, K, self.cfg.codebook_size)
