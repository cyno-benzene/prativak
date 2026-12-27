# AGENTS.md — `prativak`

Engineering conventions and workspace guide for coding agents working in this repo.

## Project Summary
- **Codename:** `prativak` (प्रतिवाक्, pronounced *PRAH-tee-vaak*)
- **Goal:** Open, modular, true full-duplex (`12.5 Hz` / `80 ms` tick) streaming speech-to-speech model for **Indic + English** running CPU-only on laptops within `< 80 ms/tick` and `< 3–4 GB` peak RAM.
- **Core Pipeline:** Causal continuous `AudioInputEncoder` → `AudioProjector` → fused single-token-per-tick `DuplexBackbone` (with Inner Monologue text head) → parallel `DepthFormer` → streaming `12.5 Hz` neural codec decoder.

## Source Control & Artifact Rules
- **GitHub (`origin`):** `https://github.com/cyno-benzene/prativak.git` — code, configs, scripts, eval reports, notebooks only.
  - **NEVER** commit/push model weights, checkpoints, shards, audio files, tokens, or `.cache/` contents.
  - **NEVER** commit/push private local planning docs (`PLAN.md`, `ARCHITECTURE.md`, `DATA_AND_COMPUTE.md` — listed in `.gitignore`).
- **HF Model Repo (`lokit2356/atomic`):** versioned checkpoints under:
  ```text
  v0.1/
    stage1-asr/{latest,step-NNNNNN}/
    stage2-tts/{latest,step-NNNNNN}/
    stage3-duplex/{latest,step-NNNNNN}/
    stage4-robust/{latest,step-NNNNNN}/
  release/
    v0.1-q4_0/
  ```
  Store trainable weights / LoRA adapters + `trainer_state.json` + `config.yaml` (base pretrained weights are downloaded fresh from HF Hub).
- **HF Dataset Repo (`lokit2356/prativak-shards`):** private by default; pre-encoded WebDataset `.tar` shards only (`.user.opus`, `.agent.codes.npy`, `.meta.json`). Audit licenses before making public.
- Always push/pull Hub artifacts with `hf upload` / `hf download` (not by mixing GitHub and HF git histories).

## Hardware & Precision Rules
- Local dev machine: AMD Ryzen 5 3400G (4C/8T), 32 GB RAM, NVIDIA GTX 1650 (4 GB VRAM, Turing — **`fp16` only, no `bf16`**).
- Always support `--precision bf16` (L4/A100+) and `--precision fp16` + `GradScaler` + grad clipping `1.0` (GTX 1650 / Kaggle T4).
- Windows PowerShell 5.1 shell note: use `;` instead of `&&` / `||`.

## Python & CLI Notes
- `tokenizers >= 1.0` requires calling `.compile()` before `.encode()` / `.token_to_id()`.
- Use `hf` CLI (v2.8+, replaces deprecated `huggingface-cli`). Run `hf <cmd> --help` before unfamiliar flags.
- Always force UTF-8 stdout (`sys.stdout.reconfigure(encoding="utf-8")`) in scripts printing Indic scripts on Windows.

## Phase 0 Key Finding (Locked)
- **Primary `v0.1` Backbone:** `Qwen/Qwen3.5-0.8B-Base` (`Apache-2.0`, 3:1 Gated DeltaNet + GQA hybrid, `473.2 MB` Q4_0, `25.5 MB` 4K Q8 KV, `35.1 → 39.9 → 52.2 ms/tok` on Ryzen 5 3400G, `3.84` mean Indic fertility — 11/12 langs pass `12.5 Hz`).
- **Runner-up:** `google/gemma-3-1b` (`12/12` Indic pass, flat `55.9 ms` @ 4K, Gemma Terms).
- **Codec (LOCKED):** `LiquidAI/Liquid-Codec` (`Aalto-Speech-Synthesis/Liquid-Codec-ONNX`, `75.83 MB` FP16, `12.5 Hz`, `12` GFSQ, `V=2016`, `LFM Open v1.0`). Beat `kyutai/mimi` on EN/HI/TA/MR round-trip CER, log-mel MAE (4/5 langs), CPU speed (`2×` faster), and listening quality.
- See `eval/PHASE0_REPORT.md`, `eval/phase0_tokenizer_fertility_v2.json`, and `configs/v0.1_qwen35_0.8b.yaml`.
