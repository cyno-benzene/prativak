# prativak (प्रतिवाक्)

**prativak** (*PRAH-tee-vaak*, Sanskrit for "answering voice") is an open, modular research codebase for building a full-duplex streaming speech-to-speech model in Indic languages and English, designed to run on a laptop CPU within an 80 ms frame budget (12.5 Hz) and under 3–4 GB of RAM.

The repo currently contains the Phase 0 backbone/tokenizer benchmarks and the Phase 1 PyTorch model skeleton, training loop, and cloud smoke-test notebook. It does not ship pretrained prativak weights yet.

## What's Inside

- **Streaming-first architecture (`src/`):** A strictly causal 80-bin log-mel encoder downsampled to exact 12.5 Hz frames, a SwiGLU projector, a pretrained text LM backbone wrapper (`Qwen/Qwen3.5-0.8B-Base` by default, vision tower stripped, LoRA-ready), a compact `DepthFormer` head (parallel or autoregressive codebook prediction), and a swappable codec adapter.
- **Single-token-per-tick fusion:** Each 80 ms tick sums the user audio embedding with the previous agent text and codec embeddings before entering the backbone, keeping context growth small (750 ticks per minute of audio).
- **Control tokens for turn-taking:** Adds `<PAD>`, `<EPAD>`, `<START_SPEAK>`, `<BACKCH>`, `<YIELD>`, `<LAUGH>`, and `<BREATH>` alongside text tokens.
- **Resumable training across machines:** `src/train.py` supports `fp16` (with `GradScaler` and gradient clipping), `bf16`, and `fp32`, streams WebDataset `.tar` shards, and saves compact trainable-only checkpoints synced via Hugging Face Hub.
- **Reproducible Phase 0 benchmarks (`eval/`, `scripts/`):** Tokenizer fertility across 12 languages/variants (English, Indian English, Hinglish, Hindi, Bengali, Tamil, Telugu, Marathi, Gujarati, Kannada, Malayalam, Punjabi), GGUF header/KV-cache analysis, and CPU-only `llama-bench` measurements.

## Current Baseline (Phase 0)

In [`eval/PHASE0_REPORT.md`](./eval/PHASE0_REPORT.md), **`Qwen/Qwen3.5-0.8B-Base`** (Apache-2.0, 3:1 Gated DeltaNet + GQA hybrid) was selected as the default `v0.1` backbone:

- **Q4_0 GGUF size:** `473.2 MB`
- **4K KV cache:** `48.0 MB` FP16 / `25.5 MB` Q8 (plus small constant recurrent state)
- **Measured CPU latency** (Ryzen 5 3400G, `llama-bench -ngl 0`, 8 threads): `35.1 ms` at depth 0, `39.9 ms` at 1K, `52.2 ms` at 4K
- **Indic tokenizer fertility:** `3.84` mean tokens/word across 9 native Indic scripts (11/12 tested languages fit under 12.5 tok/s at 150 wpm)

## Repository Layout

```text
configs/     YAML configs (v0.1_qwen35_0.8b.yaml, phase0_targets.yaml)
src/         Model, causal audio encoder, projector, DepthFormer, codec adapter, data, trainer
scripts/     Tokenizer, GGUF, CPU LLM, and codec benchmarks + Phase 1 smoke test
eval/        Benchmark outputs and PHASE0_REPORT.md
notebooks/   Colab/Kaggle notebook for codec benchmarking and smoke tests
```

## Prerequisites

- Python `>=3.11,<3.14`
- For training on GPU: PyTorch with CUDA (`fp16` works on Turing/T4/GTX 1650; `bf16` works on L4/A100 and newer)
- Optional: [`llama-bench`](https://github.com/ggml-org/llama.cpp) for CPU LLM benchmarks
- Optional: a Hugging Face account and the `hf` CLI if you want to pull/push checkpoints or shards (configured for `lokit2356/atomic` and `lokit2356/prativak-shards`)

## Installation

```bash
git clone https://github.com/cyno-benzene/prativak.git
cd prativak

python -m venv .venv
# On Linux/macOS:
source .venv/bin/activate
# On Windows PowerShell:
# .venv\Scripts\Activate.ps1

pip install -e .
```

Install extras depending on what you want to run:

```bash
# Benchmarks (tokenizers, ONNX codecs, llama-cpp fallback)
pip install -e ".[phase0]"

# Training (PyTorch, transformers, peft, webdataset, accelerate)
pip install -e ".[train]"
```

If you plan to download gated models or push checkpoints to Hugging Face Hub:

```bash
hf auth login
```

## Usage

### Run the Phase 1 smoke tests (offline, no downloads)

Checks encoder causality, `parallel` and `ar` DepthFormer modes, forward loss, and checkpoint save/resume using a tiny stub backbone:

```bash
PYTHONPATH=. python scripts/smoke_test_phase1.py
```

Run a 20-sample synthetic overfit test (and test resuming from the saved checkpoint):

```bash
PYTHONPATH=. python -m src.train --smoke-test --precision fp32 --max-steps 80
PYTHONPATH=. python -m src.train --smoke-test --precision fp32 --max-steps 100 \
  --resume-from checkpoints/v0.1/stage3-duplex/latest
```

On a GPU, pass `--precision fp16` (T4 / GTX 1650) or `--precision bf16` (L4 / A100+).

### Run benchmarks

```bash
# Indic + Hinglish tokenizer fertility
python scripts/bench_tokenizers.py --out eval/phase0_tokenizer_fertility_v2.json

# Inspect GGUF metadata, weight split, and estimated 4K KV cache
python scripts/inspect_gguf.py path/to/model.gguf

# CPU LLM throughput (uses llama-bench if on PATH, else llama-cpp-python)
python scripts/bench_cpu_llm.py --repo-file unsloth/Qwen3.5-0.8B-GGUF::Qwen3.5-0.8B-Q4_0.gguf --threads 8

# Streaming ONNX codec decode speed (80 ms tick and 1 s chunk)
python scripts/bench_codecs.py --onnx-liquid path/to/decoder_step_fp16.onnx --threads 1
```

### Run on Colab or Kaggle

Open [`notebooks/prativak_phase1_smoke_and_codec.ipynb`](./notebooks/prativak_phase1_smoke_and_codec.ipynb) to benchmark `Liquid-Codec-ONNX` on CPU, run the Phase 1 smoke tests, and verify loading `Qwen/Qwen3.5-0.8B-Base` with LoRA in one place.

## Source Control & Artifacts

- **Code & evals:** pushed to GitHub (`origin`).
- **Model checkpoints:** saved as trainable-only weights + optimizer state + config and uploaded to Hugging Face Hub (`hf://lokit2356/atomic/v0.1/<stage>/{latest,step-NNNNNN}/`).
- **Data shards:** stored separately on Hugging Face Datasets (`hf://datasets/lokit2356/prativak-shards`).

Weights, shards, audio files, and caches are excluded via `.gitignore`.

## License

Code is licensed under **Apache-2.0**. Base pretrained models and codecs you download (`Qwen3.5-0.8B-Base`, `Liquid-Codec`, `mimi`, etc.) remain under their respective licenses.
