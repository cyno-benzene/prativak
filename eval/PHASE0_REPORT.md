# Phase 0 Report — `prativak` (प्रतिवाक्)

**Test Machine (Modest-CPU Ceiling Baseline):**
- **CPU:** AMD Ryzen 5 3400G (4 cores / 8 threads, Zen+)
- **RAM:** 32 GB
- **GPU:** NVIDIA GeForce GTX 1650 (4 GB VRAM, driver `610.88`, `fp16` only, Vulkan supported)
- **Runtimes:** `llama-bench` `b13728` (WinGet `ggml.llamacpp`), Python `3.14.11` (`tokenizers 1.0.1`, `huggingface_hub 2.8.0`)

---

## 1. Indic + Hinglish Tokenizer Fertility (`12.5 Hz` Inner Monologue Ceiling)

Raw data: [`phase0_tokenizer_fertility_v2.json`](./phase0_tokenizer_fertility_v2.json)  
Script: [`../scripts/bench_tokenizers.py`](../scripts/bench_tokenizers.py)

At conversational `150 wpm` (`2.5 words/s`), token emission rate must stay below **`12.5 tok/s`** to leave headroom for `<PAD>`, `<EPAD>`, control tokens, and fast speakers.

| Lang | `Gemma 3 1B` | `Gemma 4 E2B` | **`Qwen3.5-0.8B`** | `LFM3-1.7B` | `Qwen3-0.6B/1.7B` | `Granite 4 350M` | `Sarvam-1` (ref) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `en` | 1.20 (3.0 ✅) | 1.20 (3.0 ✅) | 1.20 (3.0 ✅) | 1.21 (3.0 ✅) | 1.20 (3.0 ✅) | 1.20 (3.0 ✅) | 1.30 (3.2 ✅) |
| `en-IN` | 1.14 (2.8 ✅) | 1.14 (2.8 ✅) | 1.15 (2.9 ✅) | 1.17 (2.9 ✅) | 1.15 (2.9 ✅) | 1.15 (2.9 ✅) | 1.33 (3.3 ✅) |
| `hi-en` | 1.46 (3.7 ✅) | 1.46 (3.7 ✅) | 1.64 (4.1 ✅) | 1.75 (4.4 ✅) | 1.73 (4.3 ✅) | 1.73 (4.3 ✅) | 2.15 (5.4 ✅) |
| `hi` | **1.23 (3.1 ✅)** | **1.23 (3.1 ✅)** | 2.16 (5.4 ✅) | 2.44 (6.1 ✅) | 4.61 (11.5 ✅) | 5.01 (12.5 ⚠️) | 1.29 (3.2 ✅) |
| `bn` | **1.53 (3.8 ✅)** | **1.53 (3.8 ✅)** | 2.58 (6.5 ✅) | 3.48 (8.7 ✅) | 6.22 (15.5 ⚠️) | 7.25 (18.1 ⚠️) | 1.65 (4.1 ✅) |
| `ta` | 2.42 (6.0 ✅) | 2.42 (6.0 ✅) | 4.12 (10.3 ✅) | 5.32 (13.3 ⚠️) | 9.80 (24.5 ⚠️) | 11.85 (29.6 ⚠️) | **2.34 (5.8 ✅)** |
| `te` | 3.10 (7.8 ✅) | 3.10 (7.8 ✅) | 4.87 (12.2 ✅) | 5.36 (13.4 ⚠️) | 12.54 (31.4 ⚠️) | 14.54 (36.4 ⚠️) | **2.33 (5.8 ✅)** |
| `mr` | 1.89 (4.7 ✅) | 1.89 (4.7 ✅) | 3.06 (7.6 ✅) | 3.43 (8.6 ✅) | 5.67 (14.2 ⚠️) | 6.11 (15.3 ⚠️) | **1.85 (4.6 ✅)** |
| `gu` | 2.12 (5.3 ✅) | 2.12 (5.3 ✅) | 3.67 (9.2 ✅) | 3.07 (7.7 ✅) | 7.56 (18.9 ⚠️) | 8.53 (21.3 ⚠️) | **1.56 (3.9 ✅)** |
| `kn` | 2.92 (7.3 ✅) | 2.92 (7.3 ✅) | 5.10 (12.8 ⚠️) | 5.22 (13.1 ⚠️) | 11.22 (28.1 ⚠️) | 14.00 (35.0 ⚠️) | **2.27 (5.7 ✅)** |
| `ml` | **2.83 (7.1 ✅)** | **2.83 (7.1 ✅)** | 4.93 (12.3 ✅) | 5.10 (12.7 ⚠️) | 11.51 (28.8 ⚠️) | 13.95 (34.9 ⚠️) | 2.85 (7.1 ✅) |
| `pa` | 2.76 (6.9 ✅) | 2.76 (6.9 ✅) | 4.08 (10.2 ✅) | 3.49 (8.7 ✅) | 7.33 (18.3 ⚠️) | 7.79 (19.5 ⚠️) | **1.37 (3.4 ✅)** |
| **Indic Mean** | **2.31** | **2.31** | **3.84** | 4.10 | 8.50 | 9.89 | **1.95** |
| **Vocab Size** | 262,145 | 262,144 | 248,066 | 125,033 | 151,669 | 100,352 | 68,096 |
| **License** | Gemma Terms | **Apache-2.0** | **Apache-2.0** | LFM Open 1.0 | Apache-2.0 | Apache-2.0 | Sarvam |

---

## 2. Why `Gemma 4 E2B` Was Evaluated & Not Chosen Directly (Design Lessons Kept)

Inspected `google/gemma-4-E2B` directly (`config.json`, `tokenizer.json`, and `google/gemma-4-E2B-it-qat-q4_0-gguf`):
- **Strengths:** **`Apache-2.0`** (major license upgrade over Gemma 3!), **exact same `262K` Indic tokenizer** (`IndicMean=2.31`), **KV cache sharing (`20/35` layers)**, **4:1 SWA=`512` : global**, **`p-RoPE` (`partial_rotary_factor=0.25`)**, and a **12-layer strictly causal audio encoder** (`chunk=12, left=13, right=0, conv_kernel=5`).
- **Disqualifier for CPU laptop RAM cap:** There is **no `1B` or `270M` Gemma 4**; `E2B` is the smallest (`5.1B` total params / `2.3B` active due to Per-Layer Embeddings `262K × 256 × 35`). Its GGUF is **`3.35 GB`** (`gemma-4-E2B_q4_0-it.gguf`) + **`0.99 GB`** `mmproj` = **`4.34 GB`** — exceeding our `3–4 GB` peak RAM target before even adding DepthFormer, codec, and audio buffers.
- **Architectural ideas we borrow for `prativak`:**
  1. Cross-layer **KV cache sharing** (for custom/looped blocks)
  2. **`p-RoPE` (`0.25`)** on global attention layers
  3. **Causal streaming audio encoder** config (`conv_kernel=5`, `chunk=12`, `left=13`, `right=0`, `residual_weight=0.5`)

---

## 3. GGUF Header Analysis & 4K KV Cache Footprint

Raw data: [`phase0_gguf_analysis.json`](./phase0_gguf_analysis.json) · Script: [`../scripts/inspect_gguf.py`](../scripts/inspect_gguf.py)

| Model (`Q4_0`) | File MB | Body MB | Tied `emb` MB | Architecture / Attention | 4K KV (FP16 / Q8) |
| :--- | ---: | ---: | ---: | :--- | ---: |
| **`Qwen3.5-0.8B-Q4_0`** | **`483.7`** | `274.3` | `198.9` (`Q6_K`) | 24L: 18 Gated DeltaNet + 6 GQA (`n_kv=2`, `p-RoPE=0.25`) | **`48.0 / 25.5 MB`** *(+ small O(1) SSM state)* |
| **`Qwen3-0.6B-Q4_0`** | `364.5` | `237.1` | `121.7` | 28L: dense GQA (`n_kv=8`, no SWA) | `448.0 / 238.0 MB` |
| **`gemma-3-1b-it-q4_0`** | `957.1` | `374.8` | **`576.0` (`F16`!)** | 26L: 5:1 SWA=`1024` : global (`n_kv=1`) | **`38.0 / 20.2 MB`** |
| **`LFM3-1.7B-QAD-Q4_0`** | `1001.0` | `788.0` | `205.1` | 24L: 13 short-conv + 11 attn (`n_kv=4`, SWA=`256`) | `50.5–90.0 / 26.8–48.0 MB` |
| **`Qwen3-1.7B-Q4_0`** | `1007.8` | `758.7` | `243.4` | 28L: dense GQA (`n_kv=8`, no SWA) | `448.0 / 238.0 MB` |

---

## 4. Measured Live `llama-bench` Throughput (AMD Ryzen 5 3400G, `b13728`)

Raw data: [`phase0_llama_bench_cpu.json`](./phase0_llama_bench_cpu.json), [`phase0_llama_bench_cpu_qwen35.json`](./phase0_llama_bench_cpu_qwen35.json), [`phase0_llama_bench_cpu_d4096.json`](./phase0_llama_bench_cpu_d4096.json), [`phase0_llama_bench_raw.json`](./phase0_llama_bench_raw.json) (Vulkan)

### A. CPU-Only (`-ngl 0`, `t=8`, `n_gen=64`) — Real Laptop Ceiling
| Model (`Q4_0`) | Size MB | `d=0` ms/tok (tok/s) | `d=1024` (~82s) ms/tok (tok/s) | **`d=4096` (~5.5 min) ms/tok (tok/s)** | Headroom @ `80 ms` |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`Qwen3.5-0.8B-Q4_0`** | `473.2` | **`35.1 ms` (28.5)** | **`39.9 ms` (25.1)** | **`52.2 ms` (19.2)** | **✅ `27.8 ms` left at 4K** |
| **`gemma-3-1b-it-q4_0`** | `950.8` | `52.8 ms` (19.0) | `57.5 ms` (17.4) | **`55.9 ms` (17.9)** | **✅ `24.1 ms` left at 4K** *(flat! + big upside if `F16` `emb` → `Q4_0`!)* |
| `Qwen3-0.6B-Q4_0` | `358.8` | `35.6 ms` (28.1) | `50.7 ms` (19.7) | — | ⚠️ +42% slowdown by 1K (`n_kv=8`) |
| `LFM3-1.7B-QAD-Q4_0` | `993.1` | `85.7 ms` (11.7) | `72.9 ms` (13.7) | — | ❌ No headroom on 4C Zen+ |
| `Qwen3-1.7B-Q4_0` | `1002.2` | `67.9 ms` (14.7) | `87.1 ms` (11.5) | — | ❌ Over `80 ms` cap at 1K |

### B. Bonus Vulkan GPU Baseline (`-ngl -1`, GTX 1650, `d=1024`, `t=4`)
| Model | `d=1024` ms/tok (tok/s) |
| :--- | ---: |
| `Qwen3-0.6B-Q4_0` | `7.5 ms` (`132.7 tok/s`) |
| `LFM3-1.7B-QAD-Q4_0` | `12.4 ms` (`80.5 tok/s`) |
| `gemma-3-1b-it-q4_0` | `13.4 ms` (`74.4 tok/s`) |
| `Qwen3-1.7B-Q4_0` | `13.5 ms` (`74.3 tok/s`) |

*(Note: `state_read_meta` / `state_read_data` messages from `llama-bench` occurred only when cycling across heterogeneous models/depths; decode timings completed cleanly with exit 0.)*

---

## 5. Audio Codecs — Final Indic Round-Trip Gate (LOCKED ✅: `LiquidAI/Liquid-Codec`)

Raw data: [`phase0_codecs_cloud.json`](./phase0_codecs_cloud.json) (speed) · [`phase0_codec_indic_roundtrip.json`](./phase0_codec_indic_roundtrip.json) (Indic round-trip, `google/fleurs`, 8 clips/lang, `whisper-small`)

### A. Streaming CPU Speed (`decoder_step_fp16.onnx`, `75.83 MB`, 1 thread)
| Codec / Chunk | p50 Latency | p95 Latency | ms / `80 ms` Tick | RTF | Speed |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **`Liquid-Codec-ONNX` FP16 (`k=1`, `80 ms`)** | **`21.81 ms`** | `45.08 ms` | **`21.81 ms`** | `0.2726` | **`3.7× RT`** |
| **`Liquid-Codec-ONNX` FP16 (`k=12`, `0.96 s`)** | `63.52 ms` | `79.20 ms` | **`5.29 ms`** | `0.0662` | **`15.1× RT`** |

### B. Indic + English Round-Trip Quality (`Liquid-Codec` vs `kyutai/mimi`, CPU offline decode)
| Lang | Mel MAE (L / M) dB ↓ | SI-SDR (L / M) dB ↑ | Orig CER | CER (L / M) ↓ | ΔWER (L / M) ↓ | Dec RTF (L / M) ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `en_us` | **`6.48`** / 11.99 | -21.9 / -8.7 | 0.063 | **`0.091`** / 0.415 | **`+0.052`** / +0.452 | **`0.082`** / 0.192 |
| `hi_in` | **`8.02`** / 9.25 | -14.2 / 2.9 | 0.365 | **`0.388`** / 0.636 | **`+0.063`** / +0.332 | **`0.089`** / 0.176 |
| `bn_in` | 8.32 / **`8.17`** | -15.7 / 2.0 | 0.946* | 0.986* / 0.998* | -0.027* / -0.027* | **`0.091`** / 0.184 |
| `ta_in` | **`8.19`** / 8.29 | -12.7 / 4.8 | 0.356 | **`0.400`** / 0.499 | **`+0.083`** / +0.141 | **`0.080`** / 0.176 |
| `mr_in` | **`8.35`** / 9.20 | -11.2 / 1.0 | 0.732* | **`0.700`** / 0.802 | -0.057* / -0.321* | **`0.083`** / 0.174 |

*\*`whisper-small` itself struggles on `bn_in` (`orig_cer=0.95`) and `mr_in` (`orig_wer=1.46`), so compare **CER**, **log-mel MAE**, and listening checks there. Negative SI-SDR for Liquid-Codec reflects phase/timing shift rather than distortion (log-mel MAE is lower than Mimi on 4/5 languages, and human listening confirmed crisper speech with no background hum).*

- **Listening verdict:** **`Liquid-Codec`** sounded noticeably crisper and sharper on Hindi, Marathi, and English; `kyutai/mimi` sounded warmer but introduced audible robotic/hum artifacts.
- **License note:** `LiquidAI/Liquid-Codec` is under **LFM Open v1.0** (free for research and commercial use under revenue cap — note in model card upon release).

> **Combined `80 ms` Tick Check (`Qwen3.5-0.8B` + `Liquid-Codec`):**
> `39.9 ms` (LLM @ `d=1024`, Ryzen 5 3400G) + `21.8 ms` (`k=1` codec, 1-thread Colab CPU) = **`61.7 ms`**, leaving **`~18 ms`** for `AudioInputEncoder` + `DepthFormer`. Multi-threading or `k=2` micro-chunking adds further margin.

---

## 6. Final Phase 0 Recommendation

1. **Top `v0.1` Backbone — `Qwen/Qwen3.5-0.8B` (`Apache-2.0`):**
   - **Best overall balance of license, RAM, CPU speed, and Indic fertility:** `473.2 MB` Q4_0, `25.5 MB` 4K Q8 KV cache, **`35.1 → 39.9 → 52.2 ms/tok`** across `0 → 1K → 4K` depth on a 2019 Ryzen 5 3400G, **`3.84` mean Indic fertility** (`11/12` pass `12.5 Hz` @ 150 wpm, `hi=2.16`, `bn=2.58`), `Apache-2.0`, modern 3:1 Gated DeltaNet + GQA hybrid with `p-RoPE=0.25`.
   - *(Note: only Kannada `kn=5.10` barely hits `12.8 tok/s` vs `12.5 Hz` at 150 wpm — well within natural pauses/1–2 tick lookahead.)*
2. **Best Max-Indic-Fidelity Runner-Up — `google/gemma-3-1b` (`Gemma Terms`):**
   - **`2.31` mean Indic fertility** (`12/12` pass with wide headroom), **completely flat** `52.8 → 57.5 → 55.9 ms/tok` across `0 → 1K → 4K` depth, **`20.2 MB` 4K Q8 KV cache**, and **`374.8 MB` body**. Quantizing its `576 MB` `F16` `lm_head` to `Q4_0` at export time is a huge optimization win if we ever prefer Gemma 3 over Qwen3.5.
3. **Architecture Lessons Borrowed from `Gemma 4 E2B`:**
   - Borrow causal audio encoder settings (`conv_kernel=5, chunk=12, left=13, right=0`), `p-RoPE=0.25`, and cross-layer KV sharing where applicable.
4. **Frame Rate & Codec:**
   - Lock **`12.5 Hz` (`80 ms` tick)**; test **`Liquid-Codec`** vs **`Mimi`** on real Hindi/Tamil/Bengali/Marathi round-trip WER in Kaggle/Colab before freezing Phase 2 shards.
