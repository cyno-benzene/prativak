"""Core prativak full-duplex streaming model (single-token-per-tick fusion)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.audio_encoder import AudioEncoderConfig, AudioInputEncoder, RMSNorm
from src.depthformer import DepthFormer, DepthFormerConfig
from src.projector import AudioProjector


class _TinyBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int = 8) -> None:
        super().__init__()
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.n1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.o = nn.Linear(d_model, d_model, bias=False)
        self.n2 = RMSNorm(d_model)
        self.wg = nn.Linear(d_model, d_model * 2, bias=False)
        self.wu = nn.Linear(d_model, d_model * 2, bias=False)
        self.wd = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.n1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(a.transpose(1, 2).contiguous().view(B, T, D))
        f = self.n2(x)
        return x + self.wd(F.silu(self.wg(f)) * self.wu(f))


class TinyBackbone(nn.Module):
    """Lightweight causal LM stub for offline Phase 1 unit & overfit tests."""

    def __init__(self, vocab_size: int = 4096, d_model: int = 256, num_layers: int = 4, n_head: int = 8) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([_TinyBlock(d_model, n_head) for _ in range(num_layers)])
        self.norm = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embed

    def forward_embeds(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = inputs_embeds
        for layer in self.layers:
            h = layer(h)
        return self.norm(h)

    def compute_text_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


class HFBackboneWrapper(nn.Module):
    """Wraps a pretrained HF causal/multimodal text LM (e.g. Qwen3.5-0.8B-Base).

    For multimodal checkpoints (`Qwen3_5ForConditionalGeneration`), drops the vision
    tower after loading to minimize VRAM on 4 GB GTX 1650 / 16 GB T4 GPUs.
    """

    def __init__(self, cfg: dict[str, Any], new_vocab_size: int | None = None, torch_dtype: torch.dtype = torch.float16) -> None:
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

        model_id = cfg["model_id"]
        try:
            full = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch_dtype, trust_remote_code=False)
        except Exception:
            full = AutoModelForImageTextToText.from_pretrained(model_id, torch_dtype=torch_dtype, trust_remote_code=False)

        # Strip vision tower if present (Qwen3.5 VLM wrapper)
        if hasattr(full, "model") and hasattr(full.model, "visual"):
            del full.model.visual
        if hasattr(full, "visual"):
            del full.visual
        if hasattr(full, "model") and hasattr(full.model, "language_model"):
            self.text_model = full.model.language_model
            self.lm_head = full.lm_head
            self._container = None
        else:
            self._container = full
            self.text_model = full.model if hasattr(full, "model") else full
            self.lm_head = full.lm_head

        if new_vocab_size is not None:
            cur = self.get_input_embeddings().num_embeddings
            if new_vocab_size > cur:
                self._resize_embeddings(new_vocab_size)

        self.d_model = int(cfg["d_model"])
        self.vocab_size = int(self.get_input_embeddings().num_embeddings)

        if cfg.get("use_lora", False):
            from peft import LoraConfig, get_peft_model

            lora_cfg = LoraConfig(
                r=int(cfg.get("lora_r", 32)),
                lora_alpha=int(cfg.get("lora_alpha", 64)),
                lora_dropout=float(cfg.get("lora_dropout", 0.05)),
                target_modules=list(cfg.get("lora_target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])),
                bias="none",
            )
            self.text_model = get_peft_model(self.text_model, lora_cfg)

    def _resize_embeddings(self, new_size: int) -> None:
        old_emb = self.get_input_embeddings()
        old_n, dim = old_emb.weight.shape
        new_emb = nn.Embedding(new_size, dim, dtype=old_emb.weight.dtype, device=old_emb.weight.device)
        with torch.no_grad():
            new_emb.weight[:old_n].copy_(old_emb.weight)
            mean_vec = old_emb.weight.mean(dim=0, keepdim=True)
            new_emb.weight[old_n:].copy_(mean_vec.expand(new_size - old_n, -1))
        if hasattr(self.text_model, "embed_tokens"):
            self.text_model.embed_tokens = new_emb
        if self.lm_head.weight.data_ptr() == old_emb.weight.data_ptr():
            self.lm_head = nn.Linear(dim, new_size, bias=False, dtype=old_emb.weight.dtype, device=old_emb.weight.device)
            self.lm_head.weight = new_emb.weight
        else:
            old_out = self.lm_head
            new_out = nn.Linear(dim, new_size, bias=old_out.bias is not None, dtype=old_out.weight.dtype, device=old_out.weight.device)
            with torch.no_grad():
                new_out.weight[:old_n].copy_(old_out.weight)
                new_out.weight[old_n:].copy_(old_out.weight.mean(dim=0, keepdim=True).expand(new_size - old_n, -1))
            self.lm_head = new_out

    def get_input_embeddings(self) -> nn.Embedding:
        if hasattr(self.text_model, "get_input_embeddings"):
            emb = self.text_model.get_input_embeddings()
            if emb is not None:
                return emb
        return self.text_model.embed_tokens

    def forward_embeds(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
        out = self.text_model(inputs_embeds=inputs_embeds, attention_mask=attention_mask, use_cache=False)
        return out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]

    def compute_text_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)


@dataclass
class LossWeights:
    lambda_text: float = 1.0
    lambda_sem: float = 2.0
    lambda_ac: float = 0.75
    lambda_aux_vad: float = 0.2
    transition_weight: float = 3.0


class PrativakModel(nn.Module):
    """Unified 4-stage full-duplex streaming architecture (12.5 Hz / 80 ms tick)."""

    def __init__(self, cfg: dict[str, Any], backbone: nn.Module | None = None, vocab_size_override: int | None = None) -> None:
        super().__init__()
        self.cfg = cfg
        ae_raw = cfg["audio_encoder"]
        ae_cfg = AudioEncoderConfig(
            sample_rate=int(ae_raw["sample_rate"]),
            n_mels=int(ae_raw["n_mels"]),
            win_length=int(ae_raw["win_length"]),
            hop_length=int(ae_raw["hop_length"]),
            conv_channels=tuple(int(c) for c in ae_raw["conv_channels"]),
            d_enc=int(ae_raw["d_enc"]),
            num_layers=int(ae_raw["num_layers"]),
            num_heads=int(ae_raw["num_heads"]),
            conv_kernel_size=int(ae_raw["conv_kernel_size"]),
            attention_context_left=int(ae_raw["attention_context_left"]),
            attention_context_right=int(ae_raw["attention_context_right"]),
            residual_weight=float(ae_raw["residual_weight"]),
            dropout=float(ae_raw.get("dropout", 0.05)),
        )
        self.audio_encoder = AudioInputEncoder(ae_cfg)

        proj_raw = cfg["projector"]
        self.audio_projector = AudioProjector(
            d_enc=int(proj_raw["d_enc"]),
            d_model=int(proj_raw["d_model"]),
            expansion=float(proj_raw.get("expansion", 2.0)),
            dropout=float(proj_raw.get("dropout", 0.05)),
        )

        if backbone is not None:
            self.backbone = backbone
        else:
            bcfg = cfg["backbone"]
            if bcfg["model_id"] == "tiny":
                self.backbone = TinyBackbone(
                    vocab_size=int(vocab_size_override or bcfg["vocab_size"]),
                    d_model=int(bcfg["d_model"]),
                    num_layers=int(bcfg.get("num_layers", 4)),
                    n_head=int(bcfg.get("n_head", 8)),
                )
            else:
                self.backbone = HFBackboneWrapper(bcfg, new_vocab_size=vocab_size_override)

        d_model = int(cfg["backbone"]["d_model"])
        df_raw = cfg["depthformer"]
        c_raw = cfg["codec"]
        self.depthformer = DepthFormer(
            DepthFormerConfig(
                mode=str(df_raw.get("mode", "parallel")),
                d_model=d_model,
                d_depth=int(df_raw["d_depth"]),
                num_layers=int(df_raw["num_layers"]),
                num_heads=int(df_raw["num_heads"]),
                ffn_mult=float(df_raw.get("ffn_mult", 2.667)),
                num_codebooks=int(c_raw["num_codebooks"]),
                codebook_size=int(c_raw["codebook_size"]),
                dropout=float(df_raw.get("dropout", 0.05)),
            )
        )
        self.vad_probe = nn.Linear(d_model, 1)

        lw_raw = cfg.get("loss", {})
        self.loss_weights = LossWeights(
            lambda_text=float(lw_raw.get("lambda_text", 1.0)),
            lambda_sem=float(lw_raw.get("lambda_sem", 2.0)),
            lambda_ac=float(lw_raw.get("lambda_ac", 0.75)),
            lambda_aux_vad=float(lw_raw.get("lambda_aux_vad", 0.2)),
            transition_weight=float(lw_raw.get("transition_weight", 3.0)),
        )

    def forward(
        self,
        user_wav: torch.Tensor | None,
        agent_text_in: torch.Tensor,
        agent_codes_in: torch.Tensor,
        target_text: torch.Tensor | None = None,
        target_codes: torch.Tensor | None = None,
        user_vad_target: torch.Tensor | None = None,
        transition_mask: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        stage_mask: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Single-token-per-tick fused forward pass.

        Shapes:
          user_wav:       [B, 1280 * T] or None (for text-only replay / Stage 2 TTS)
          agent_text_in:  [B, T] previous-tick agent text token IDs
          agent_codes_in: [B, T, K] previous-tick agent codec tokens
          target_text:    [B, T] Inner Monologue target text IDs (-100 ignored)
          target_codes:   [B, T, K] target codec tokens
        """
        text_emb_layer = self.backbone.get_input_embeddings()
        prev_text_emb = text_emb_layer(agent_text_in)  # [B, T, d_model]
        prev_audio_emb = self.depthformer.summarize_codes(agent_codes_in).to(prev_text_emb.dtype)

        fused = prev_text_emb + prev_audio_emb
        if user_wav is not None:
            user_feat = self.audio_encoder(user_wav)
            user_emb = self.audio_projector(user_feat).to(fused.dtype)
            # Guard against 1-frame rounding mismatches at audio boundaries
            if user_emb.shape[1] != fused.shape[1]:
                min_t = min(user_emb.shape[1], fused.shape[1])
                user_emb = user_emb[:, :min_t]
                fused = fused[:, :min_t]
                prev_text_emb = prev_text_emb[:, :min_t]
                if target_text is not None:
                    target_text = target_text[:, :min_t]
                if target_codes is not None:
                    target_codes = target_codes[:, :min_t]
                if user_vad_target is not None:
                    user_vad_target = user_vad_target[:, :min_t]
                if transition_mask is not None:
                    transition_mask = transition_mask[:, :min_t]
            fused = fused + user_emb

        hidden = self.backbone.forward_embeds(fused, attention_mask=attention_mask)
        text_logits = self.backbone.compute_text_logits(hidden)
        vad_logits = self.vad_probe(hidden).squeeze(-1)

        # Teacher-force DepthFormer with target text token embedding (or prev_text_emb if masked)
        if target_text is not None:
            safe_tid = target_text.clamp_min(0)
            df_text_emb = text_emb_layer(safe_tid).to(hidden.dtype)
        else:
            df_text_emb = prev_text_emb.to(hidden.dtype)
        code_logits = self.depthformer(hidden, df_text_emb, target_codes=target_codes)

        out: dict[str, torch.Tensor] = {
            "text_logits": text_logits,
            "code_logits": code_logits,
            "vad_logits": vad_logits,
        }

        if target_text is not None or target_codes is not None:
            out.update(
                self.compute_loss(
                    text_logits=text_logits,
                    code_logits=code_logits,
                    vad_logits=vad_logits,
                    target_text=target_text,
                    target_codes=target_codes,
                    user_vad_target=user_vad_target,
                    transition_mask=transition_mask,
                    stage_mask=stage_mask,
                )
            )
        return out

    def compute_loss(
        self,
        text_logits: torch.Tensor,
        code_logits: torch.Tensor,
        vad_logits: torch.Tensor,
        target_text: torch.Tensor | None,
        target_codes: torch.Tensor | None,
        user_vad_target: torch.Tensor | None,
        transition_mask: torch.Tensor | None,
        stage_mask: dict[str, bool] | None = None,
    ) -> dict[str, torch.Tensor]:
        mask = stage_mask or {"text": True, "audio": True, "vad": True}
        device = text_logits.device
        zero = torch.zeros((), device=device, dtype=torch.float32)

        B, T = text_logits.shape[:2]
        if transition_mask is not None:
            weights = 1.0 + (self.loss_weights.transition_weight - 1.0) * transition_mask.float()
        else:
            weights = torch.ones((B, T), device=device, dtype=torch.float32)

        loss_text = zero
        if mask.get("text", True) and target_text is not None:
            ce_t = F.cross_entropy(
                text_logits.float().reshape(-1, text_logits.shape[-1]),
                target_text.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view(B, T)
            valid = (target_text != -100).float() * weights
            loss_text = (ce_t * valid).sum() / valid.sum().clamp_min(1.0)

        loss_sem = zero
        loss_ac = zero
        if mask.get("audio", True) and target_codes is not None:
            K = code_logits.shape[2]
            V = code_logits.shape[3]
            sem_ce = F.cross_entropy(
                code_logits[:, :, 0, :].float().reshape(-1, V),
                target_codes[:, :, 0].reshape(-1),
                reduction="none",
            ).view(B, T)
            loss_sem = (sem_ce * weights).sum() / weights.sum().clamp_min(1.0)
            if K > 1:
                ac_ce = F.cross_entropy(
                    code_logits[:, :, 1:, :].float().reshape(-1, V),
                    target_codes[:, :, 1:].reshape(-1),
                    reduction="none",
                ).view(B, T, K - 1).mean(dim=-1)
                loss_ac = (ac_ce * weights).sum() / weights.sum().clamp_min(1.0)

        loss_vad = zero
        if mask.get("vad", True) and user_vad_target is not None:
            loss_vad = F.binary_cross_entropy_with_logits(vad_logits.float(), user_vad_target.float())

        total = (
            self.loss_weights.lambda_text * loss_text
            + self.loss_weights.lambda_sem * loss_sem
            + self.loss_weights.lambda_ac * loss_ac
            + self.loss_weights.lambda_aux_vad * loss_vad
        )
        return {
            "loss": total,
            "loss_text": loss_text.detach(),
            "loss_sem": loss_sem.detach(),
            "loss_ac": loss_ac.detach(),
            "loss_vad": loss_vad.detach(),
        }

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Return only trainable parameters (keeps HF checkpoints compact!)."""
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        return {k: v.detach().cpu() for k, v in self.state_dict().items() if k in trainable_names}
