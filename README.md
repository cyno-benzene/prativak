# `prativak` (प्रतिवाक्) — E2E Full-Duplex Streaming Speech-to-Speech

> *Prativāk* (pronounced **PRAH-tee-vaak**, Sanskrit: प्रतिवाक्, "answering voice / reciprocal speech") — an open, modular, true full-duplex (`12.5 Hz` / `80 ms` tick) streaming speech-to-speech model designed for **Indic + English** conversations and **CPU-only laptop inference** under 3–4 GB peak RAM.

## Repository Layout

```text
configs/    YAML experiment and target configs
src/        Modular PyTorch architecture & streaming trainer
scripts/    Benchmarking, shard building, and HF sync utilities
eval/       Benchmark scripts and evaluation reports
notebooks/  Kaggle / Colab runner notebooks
```

## Dual-Origin Storage Convention

Code and large ML artifacts are kept strictly separated:

| Destination | URL | Contents | Push Method |
| :--- | :--- | :--- | :--- |
| **GitHub (`origin`)** | `https://github.com/cyno-benzene/prativak.git` | Code, configs, scripts, eval harness, notebooks | `git push origin main` |
| **HF Model Repo** | `https://huggingface.co/lokit2356/atomic` | Checkpoints (`*.safetensors`), LoRA adapters, `trainer_state.json`, model card | `hf upload lokit2356/atomic ...` |
| **HF Dataset Repo** | `https://huggingface.co/datasets/lokit2356/prativak-shards` | Pre-encoded `12.5 Hz` WebDataset `.tar` shards | `hf upload lokit2356/prativak-shards ... --repo-type dataset` |

See [`AGENTS.md`](./AGENTS.md) for engineering conventions and checkpoint path rules.
