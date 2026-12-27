<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bitlimit_dark_banner.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bitlimit_light_banner.svg">
    <img alt="BitLimit" src="assets/bitlimit_dark_banner.svg" width="420">
  </picture>
</p>

<h3 align="center">Minimal High-Performance vLLM Inference Plugin for BitLimit Models</h3>

<p align="center">
  <a href="https://huggingface.co/bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen4--35B--A3B--2.9bpw-FAA949?style=flat-square" alt="HuggingFace Model"></a>
  <img src="https://img.shields.io/badge/vLLM-%3E%3D0.36.0%20Plugin-181818?style=flat-square" alt="vLLM Plugin">
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License">
</p>

---

`bitlimit-vllm` is a **zero-fork out-of-tree quantization plugin for vLLM** (`vllm.general_plugins`, `quant_method: "bitlimit"`). Install once and launch any [BitLimit](https://huggingface.co/bit-limit) Hugging Face model directly — **no vLLM forks, source patches, or manual builds required**.

<p align="center">
  <img src="assets/bitlimit_qwen4_35b_poster.gif" alt="Qwen4-35B-A3B-BitLimit 2.9 bpw Benchmarks & Live Demos" width="100%">
</p>

## 2-Step Quickstart

> **Prerequisites**: Linux + NVIDIA GPU (SM80+ Ampere / Ada / Hopper / Blackwell) + Python `3.11–3.13`.  
> Default PyPI `vllm>=0.36.0` ships with CUDA 13.0 (**NVIDIA Driver >= 580**). If your host has a CUDA 12.x driver (`550–575`), see [CUDA 12.x Install](#cuda-12x-driver-install) below.

### 1. Install (One Command)

```bash
pip install git+https://github.com/bit-limit/bitlimit-inference.git
```

This installs official PyPI `vllm>=0.36.0` together with the `bitlimit` plugin and the `bitlimit-serve` CLI. On first launch, the lightweight 2-file CUDA extension compiles automatically (~10–30 s) and caches under `~/.cache/bitlimit_vllm_ext/`.

*(Already have `vllm>=0.36.0` installed? Run `pip install --no-deps git+https://github.com/bit-limit/bitlimit-inference.git`.)*

### 2. Launch Directly from Hugging Face

```bash
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --port 8000
```

`bitlimit-serve` automatically:
- Downloads [`bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw`](https://huggingface.co/bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw) (`15.18 GiB`) and streams Qwen4's unmodified base PLE n-gram shards from `Qwen/Qwen4-35B-A3B` into host RAM (`pinned_ram`, >=64 GB RAM) or NVMe (`disk_nvme`, low-RAM systems) with **0 GiB GPU VRAM overhead**.
- Auto-tunes memory layout & context length for your GPU:
  - **>= 32 GB GPU** (RTX 4090 D 48G / L40S / A6000 / H100 / Blackwell) or **`--tp 2+`**: full `256K` context + load-time fused BF16 dense projections for peak throughput.
  - **24 GB single GPU** (RTX 3090 / 4090): `128K` context + compressed dense projections (~`14.9 GiB` GPU footprint, zero OOM out of the box; pass `--max-model-len 262144 --kv-cache-dtype fp8` for full `256K`).
- Enables Qwen4 reasoning (`--reasoning-parser qwen4`) and tool calling (`--tool-call-parser qwen4`).

### 3. Query the OpenAI-Compatible API

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw",
    "messages": [{"role": "user", "content": "What is 17 * 23? Answer concisely."}],
    "temperature": 1.0, "top_p": 0.95, "top_k": 20
  }'
```

---

### Common Launch Options

```bash
# Reuse an existing local Qwen/Qwen4-35B-A3B folder for base PLE shards (zero extra download)
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --ple-dir /path/to/Qwen4-35B-A3B --port 8000

# Multi-GPU Tensor Parallelism (e.g., 2x 24 GB GPUs with full 256K context & high concurrency)
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --tp 2 --port 8000

# Standard upstream `vllm serve` (plugin auto-registers via vllm.general_plugins)
vllm serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len 262144 \
  --engram-config '{"cpu_offload": true, "disk_offload": false}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
```

<details>
<summary><a id="cuda-12x-driver-install"></a>Installing on CUDA 12.x Drivers (NVIDIA Driver 550–575)</summary>

If `nvidia-smi` reports CUDA `< 13.0`, install a CUDA 12 vLLM wheel first (matching your driver), then install `bitlimit-inference` with `--no-deps`:

```bash
pip install "vllm>=0.36.0" --extra-index-url https://wheels.vllm.ai/0.36.0/cu128
pip install --no-deps git+https://github.com/bit-limit/bitlimit-inference.git
```

*(To precompile the CUDA extension ahead-of-time for 0-second startup, set `BITLIMIT_BUILD_EXT=1 pip install --no-build-isolation --no-deps git+https://github.com/bit-limit/bitlimit-inference.git`.)*

</details>

---

## Verified End-to-End Serving Throughput

Measured end-to-end via OpenAI streaming SSE (`/v1/completions`) on a **single RTX 4090 D 48 GB** (`vllm==0.36.0`, `bitlimit-serve`, BF16 KV cache, `256K` context, `pinned_ram` PLE, full CUDA Graph capture, unique non-cached prompts):

| Workload | BitLimit `2.9 bpw` (Default `--dense-mode bf16`) | BitLimit `2.9 bpw` (Min-VRAM `--dense-mode compressed`) |
|---|---:|---:|
| **Single-Stream Decode (`C = 1`)** | **116.8 tok/s** (`8.57 ms/tok`) | 99.3 tok/s (`10.07 ms/tok`) |
| **Batched Decode (`C = 4`)** | **287.8 tok/s** (`78.9 tok/s/user`) | 219.2 tok/s |
| **Batched Decode (`C = 8`)** | **448.1 tok/s** (`60.7 tok/s/user`) | 320.8 tok/s |
| **Batched Decode (`C = 16`)** | **693.0 tok/s** (`46.1 tok/s/user`) | 450.2 tok/s |
| **Batched Decode (`C = 32`)** | **930.1 tok/s** (`30.5 tok/s/user`) | 699.7 tok/s |
| **Long-Context Prefill (`18.6K` / `37.2K` tok)** | **9,934 / 9,992 tok/s** | 6,268 / 8,781 tok/s |
| **GPU Weight Footprint / KV Cache (48 GB)** | `17.7 GiB` / `1.04M` tok (`3.95× 256K`) | `15.6 GiB` / `1.22M` tok (`4.65× 256K`) |
| **Reasoning / Tool Calling / Vision (`ViT`)** | **PASS / PASS / PASS** | **PASS / PASS / PASS** |

*(Default `--dense-mode auto` uses `bf16` on >=32 GB GPUs / `TP >= 2` for maximum speed with exact bit-level parity, and `compressed` on 24 GB single GPUs for maximum KV cache headroom.)*

---

## Model Footprint & Hardware Guide (`Qwen4-35B-A3B-BitLimit-2.9bpw`)

> **Why is the Hugging Face repository `15.18 GiB` instead of `55+ GiB`?**  
> Official `Qwen/Qwen4-35B-A3B` includes an unmodified **38.15 GiB** host-side PLE n-gram embedding table (`model-00001..00011-of-00033.safetensors`) that stays in CPU RAM or NVMe and uses **0 GiB GPU VRAM**. BitLimit never duplicates those 38.15 GiB — the plugin mounts them automatically from `Qwen/Qwen4-35B-A3B` (or `--ple-dir`).

| Component | Precision | Size | Placement |
|---|---:|---:|---|
| **Quantized MoE Routed Experts** (40L × 256E) | BitLimit (`2.9 bpw`) | **10.80 GiB** | GPU VRAM |
| **Quantized Dense Projections** (249 layers) | BitLimit | **0.90 GiB** | GPU VRAM |
| *Quantized Transformer Core Subtotal* | | ***11.70 GiB*** | *GPU VRAM* |
| Embeddings + LM Head + Norms/Gates/HyperConn | BF16 | 2.65 GiB | GPU VRAM |
| Multimodal Vision Encoder (`visual.*`) | BF16 | 0.83 GiB | GPU VRAM |
| **Total BitLimit Repository Size** | | **15.18 GiB** | **GPU VRAM** |
| Base Qwen4 PLE N-gram Table *(auto-mounted)* | BF16 (unmodified base) | 38.15 GiB | Host RAM / NVMe (`0 GiB` VRAM) |

| GPU Setup | Weight VRAM / GPU | Host RAM (PLE) | Auto Context | Recommended Mode |
|---|---:|---:|---:|---|
| 1× 24 GB (RTX 3090 / 4090) | ~15.2 GiB | 64 GB+ (or NVMe) | `128K` (`256K` w/ FP8 KV) | `auto` (`compressed`) |
| 1× 48 GB (RTX 4090D 48G / L40S) | ~17.7 GiB | 64 GB+ | `256K` (`3.95×` conc.) | `auto` (`bf16` + `pinned_ram`) |
| 2× 24/48 GB (`--tp 2`) | ~9.5 GiB | 64 GB+ (shared) | `256K` | `auto` (`bf16` + `shared_ram`) |
| 1× H100 / Blackwell 80–96 GB | ~17.7 GiB | 64 GB+ | `256K` | `auto` (`bf16` + `pinned_ram`) |

---

## Benchmarks (`Qwen4-35B-A3B-BitLimit-2.9bpw`)

Evaluated end-to-end via `vllm serve` (`bfloat16` KV cache, `256K` context, `reasoning_effort=high`, `temperature=1.0`, `top_p=0.95`, `top_k=20`):

| Model | Effective Precision | MMMU-Pro (`1,730`) | GDPval-AA (`220`) | WorkBuddy (`260`) | DeepSWE v1.1 (`113`) |
|---|---:|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B-FP8` | 8.42 bpw | 74.97% | 82.79% | 60.06% | 47.79% |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 5.10 bpw | 75.14% | 79.31% | 61.97% | 46.90% |
| **`bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw`** | **2.9 bpw** | **74.22%** | **82.47%** | **59.51%** | **46.90%** |

---

## Verification

Run the included GPU kernel & CUDA Graph verification script against a local checkpoint:

```bash
python tests/test_bitlimit.py --model-dir /path/to/Qwen4-35B-A3B-BitLimit-2.9bpw
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
