<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bitlimit_dark_banner.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bitlimit_light_banner.svg">
    <img alt="BitLimit" src="assets/bitlimit_dark_banner.svg" width="420">
  </picture>
</p>

<h3 align="center">Minimal High-Performance vLLM Inference Plugin for BitLimit Models</h3>

<p align="center">
  <a href="https://huggingface.co/bit-limit"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-bit--limit-FAA949?style=flat-square" alt="HuggingFace"></a>
  <img src="https://img.shields.io/badge/vLLM-Out--of--Tree%20Plugin-181818?style=flat-square" alt="vLLM Plugin">
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License">
</p>

---

`bitlimit-vllm` is a **zero-fork out-of-tree quantization plugin for vLLM** registered via standard `vllm.general_plugins` entry points. Install once alongside vanilla `vllm` and run any [BitLimit](https://huggingface.co/bit-limit) model with standard `vllm serve` or the turnkey `bitlimit-serve` CLI — **no vLLM source patches or rebuilds required**.

### Highlights

- **Zero-Fork vLLM Integration**: Registers automatically through `vllm.general_plugins` (`quant_method: "bitlimit"`).
- **High-Throughput 3-Regime CUDA/Triton Engine**:
  - **Single-Token Decode (`T = 1`)**: Fused register-only CUDA kernels with full CUDA Graph capture.
  - **Batched Decode (`2 <= T <= 256`)**: Zero-CPU-sync GPU expert bucketing (`M_TILE = 4`) + fused multi-token GEMM-V.
  - **Long-Context Prefill**: Zero-sync chunked active-skip BF16 dequantization + vLLM Triton Grouped GEMM (`256K` context).
- **Slim Model Checkpoints + Auto-PLE Mounting**: BitLimit Qwen4-35B-A3B checkpoints ship **only the compressed model weights (`11.7 GiB` quantized body / `15.2 GiB` total GPU weights incl. BF16 embeddings & ViT)** — **not** a duplicated 38.1 GiB copy of Qwen4's frozen base PLE n-gram table. On launch, `bitlimit-vllm` transparently streams Qwen4's unmodified base PLE shards from `Qwen/Qwen4-35B-A3B` (or local `BITLIMIT_PLE_DIR`) into host RAM or NVMe with zero GPU VRAM overhead.
- **Full Production Feature Parity**: Supports `bfloat16` KV cache, `256K` context, multimodal ViT (`visual.*`), Qwen4 reasoning & tool-calling parsers, multi-GPU Tensor Parallelism (`--tp 2/4/8`), and Expert Parallelism (`--ep`).

---

## Quickstart

### 1. Install

Requires an existing `vllm` environment with Qwen4 support and CUDA `>= 12.4` (Ampere SM80 / Ada SM89 / Hopper SM90 / Blackwell SM100+):

```bash
pip install --no-build-isolation --no-deps git+https://github.com/bit-limit/bitlimit-inference.git
```

*(By default, the lightweight 2-file CUDA extension compiles automatically on first launch in ~6 seconds and is cached under `~/.cache/bitlimit_vllm_ext/`. To precompile ahead-of-time during install, set `BITLIMIT_BUILD_EXT=1`.)*

### 2. Serve in One Command

```bash
# Option A: Turnkey CLI (auto-selects pinned RAM vs NVMe PLE offload, enables Qwen4 reasoning & tool parsers)
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --port 8000

# Option B: Standard upstream `vllm serve` (plugin auto-registers via vllm.general_plugins)
vllm serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw \
  --dtype bfloat16 --trust-remote-code \
  --max-model-len 262144 \
  --engram-config '{"cpu_offload": true, "disk_offload": false}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
```

If you already have a local copy of `Qwen/Qwen4-35B-A3B` on NVMe, point `BITLIMIT_PLE_DIR` (or `--ple-dir`) to it to skip downloading the base PLE shards from Hugging Face:

```bash
BITLIMIT_PLE_DIR=/path/to/Qwen4-35B-A3B bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --port 8000
```

---

## Model Footprint & Hardware Guide (`Qwen4-35B-A3B-BitLimit-2.9bpw`)

> **Why is the repository ~15.2 GiB instead of ~55 GiB?**  
> Official `Qwen/Qwen4-35B-A3B` contains an unmodified **38.1 GiB** host-side PLE n-gram embedding table (`model-00001..00011-of-00033.safetensors`) that stays on CPU RAM / NVMe and never enters GPU VRAM. BitLimit does not duplicate those 38.1 GiB; the plugin mounts them automatically from `Qwen/Qwen4-35B-A3B`.

| Component | Precision | Size | Placement |
|---|---:|---:|---|
| **Quantized MoE Routed Experts** (40L × 256E) | BitLimit (~2.9 bpw avg) | **10.80 GiB** | GPU VRAM |
| **Quantized Dense Projections** (249 layers) | BitLimit | **0.90 GiB** | GPU VRAM |
| *Quantized Transformer Body Subtotal* | | ***11.70 GiB*** | *GPU VRAM* |
| Embeddings + LM Head + Norms/Gates/HyperConn | BF16 | 2.65 GiB | GPU VRAM |
| Multimodal Vision Encoder (`visual.*`) | BF16 | 0.83 GiB | GPU VRAM |
| **Total BitLimit Repository & GPU Weights** | | **15.18 GiB** | **GPU VRAM** |
| Base Qwen4 PLE N-gram Table *(auto-mounted)* | BF16 (unmodified base) | 38.15 GiB | Host RAM / NVMe (`0 GiB` VRAM) |

| GPU Setup | Weight VRAM / GPU | Host RAM (PLE) | Max Context | Recommended `--ple-mode` |
|---|---:|---:|---:|---|
| 1× 24 GB (RTX 3090 / 4090) | ~15.2 GiB | 64 GB+ (or NVMe) | 64K–128K | `pinned_ram` or `disk_nvme` |
| 1× 48 GB (RTX 4090D 48G / L40S) | ~15.2 GiB | 64 GB+ | 256K (high concurrency) | `pinned_ram` |
| 2× 24/48 GB (`--tp 2`) | ~8.5 GiB | 64 GB+ (shared) | 256K | `shared_ram` |
| 1× H100 / Blackwell 80–96 GB | ~15.2 GiB | 64 GB+ | 256K | `pinned_ram` |

---

## Benchmarks (`Qwen4-35B-A3B-BitLimit-2.9bpw`)

<p align="center">
  <img src="assets/qwen4_35b_pareto_spacegrotesk.png" width="49%" alt="Quantization Frontier">
  <img src="assets/qwen4_35b_benchmarks_spacegrotesk.png" width="49%" alt="Benchmark Comparison">
</p>

All benchmarks are evaluated end-to-end via `vllm serve` (`bfloat16` KV cache, `256K` context, `reasoning_effort=high`, temperature `1.0`, `top_p=0.95`, `top_k=20`).

| Model | Effective Precision | MMMU-Pro (`1,730`) | GDPval-AA (`220`) | WorkBuddy (`260`) | DeepSWE v1.1 (`113`) | OSWorld-V2.1 (`78`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen4-35B-A3B-FP8` | 8.42 bpw | 74.97% | 72.73% | 60.06% | 47.79% | 30.28% |
| `nvidia/Qwen4-35B-A3B-NVFP4` | 5.10 bpw | 75.14% | — | 61.97% | 46.90% | — |
| **`bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw`** | **2.9 bpw** | **74.22%** | **71.82%** | **59.51%** | **46.90%** | **34.89%** |

---

## Verification

Run the included GPU verification and single-layer microbenchmark against a downloaded checkpoint:

```bash
python tests/test_bitlimit.py --model-dir /path/to/Qwen4-35B-A3B-BitLimit-2.9bpw
```

---

## License

Apache License 2.0. See [LICENSE](LICENSE).
