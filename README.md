<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bitlimit_dark_banner.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bitlimit_light_banner.svg">
    <img alt="BitLimit" src="assets/bitlimit_dark_banner.svg" width="400">
  </picture>
</p>

<h3 align="center">Minimal High-Performance vLLM Inference Plugin for BitLimit Models</h3>

<p align="center">
  <a href="https://huggingface.co/bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Model-Qwen4--35B--A3B--2.9bpw-FAA949?style=flat-square" alt="HuggingFace Model"></a>
  <img src="https://img.shields.io/badge/vLLM-%3E%3D0.36.0%20Plugin-181818?style=flat-square" alt="vLLM Plugin">
  <img src="https://img.shields.io/badge/License-Apache%202.0-blue?style=flat-square" alt="License">
</p>

Zero-fork out-of-tree quantization plugin for vLLM (`vllm.general_plugins`, `quant_method: "bitlimit"`). Install once and serve [BitLimit](https://huggingface.co/bit-limit) models directly from Hugging Face — no vLLM forks or source patches required.

<p align="center">
  <img src="assets/bitlimit_qwen4_35b_poster.gif" alt="Qwen4-35B-A3B-BitLimit 2.9 bpw Overview & Live Demos" width="100%">
</p>

## Quickstart

> Linux · NVIDIA SM80+ GPU · Python `3.11–3.13` · Driver `>= 580` for default PyPI `vllm>=0.36.0` ([CUDA 12.x drivers](#cuda-12x-driver-install)).

```bash
# 1. Install vLLM >= 0.36.0 + BitLimit plugin (already have vLLM? add --no-deps)
pip install git+https://github.com/bit-limit/bitlimit-inference.git

# 2. Serve directly from Hugging Face
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --port 8000
```

`bitlimit-serve` auto-mounts Qwen4's unmodified base PLE table (host RAM or NVMe, `0 GiB` VRAM), auto-tunes context/memory for 24 GB vs 48 GB+ GPUs, and enables Qwen4 reasoning & tool-calling parsers.

```bash
# Reuse local Qwen/Qwen4-35B-A3B PLE shards (skip base PLE download)
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --ple-dir /path/to/Qwen4-35B-A3B --port 8000

# Multi-GPU Tensor Parallelism
bitlimit-serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw --tp 2 --port 8000

# Or run vanilla `vllm serve` directly
vllm serve bit-limit/Qwen4-35B-A3B-BitLimit-2.9bpw \
  --dtype bfloat16 --trust-remote-code --max-model-len 262144 \
  --engram-config '{"cpu_offload": true, "disk_offload": false}' \
  --reasoning-parser qwen4 --enable-auto-tool-choice --tool-call-parser qwen4
```

<details>
<summary><a id="cuda-12x-driver-install"></a>CUDA 12.x Drivers (NVIDIA Driver 550–575)</summary>

```bash
pip install "vllm>=0.36.0" --extra-index-url https://wheels.vllm.ai/0.36.0/cu128
pip install --no-deps git+https://github.com/bit-limit/bitlimit-inference.git
```

</details>

## Serving Throughput & Footprint

Measured end-to-end on a **single RTX 4090 D 48 GB** (`vllm==0.36.0`, BF16 KV cache, `256K` context, `pinned_ram` PLE, full CUDA Graph, non-cached prompts):

| Decode `C = 1` | Decode `C = 4` | Decode `C = 8` | Decode `C = 16` | Decode `C = 32` | Prefill (`37K` tok) |
|---:|---:|---:|---:|---:|---:|
| **116.8 tok/s** (`8.57 ms`) | **287.8 tok/s** | **448.1 tok/s** | **693.0 tok/s** | **930.1 tok/s** | **9,992 tok/s** |

- **Slim `15.18 GiB` Checkpoint (`11.70 GiB` Quantized Core)**: `10.80 GiB` MoE experts (`2.9 bpw`) + `0.90 GiB` dense projections + `2.65 GiB` BF16 embed/head/norms + `0.83 GiB` ViT. Qwen4's unmodified `38.15 GiB` PLE n-gram table is auto-mounted from `Qwen/Qwen4-35B-A3B` into host RAM or NVMe (`0 GiB` GPU VRAM).

| GPU Setup | Weight VRAM / GPU | Auto Context | Auto Mode |
|---|---:|---:|---|
| 1× 24 GB (RTX 3090 / 4090) | ~15.2 GiB | `128K` (`256K` w/ `--kv-cache-dtype fp8`) | `compressed` dense |
| 1× 48 GB+ (4090D 48G / L40S / H100 / Blackwell) | ~17.7 GiB | `256K` (`3.95×` conc. on 48 GB) | `bf16` fused dense |
| 2× 24/48 GB (`--tp 2`) | ~9.5 GiB | `256K` | `bf16` fused dense + `shared_ram` |

## License

Apache License 2.0. See [LICENSE](LICENSE).
