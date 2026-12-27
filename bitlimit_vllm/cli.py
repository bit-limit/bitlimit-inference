"""Turnkey CLI launcher (`bitlimit-serve`) wrapping standard `vllm serve`."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from bitlimit_vllm.kernels.ops import ensure_cuda_tooling_on_path


def _min_visible_gpu_vram_gib() -> float:
    """Query minimum VRAM (GiB) of visible GPUs via nvidia-smi without creating a CUDA context."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        by_idx: dict[str, float] = {}
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 2:
                by_idx[parts[0]] = float(parts[1]) / 1024.0
        if not by_idx:
            return 0.0
        vis = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if vis:
            vals = [by_idx[x.strip()] for x in vis.split(",") if x.strip() in by_idx]
            if vals:
                return min(vals)
        return min(by_idx.values())
    except Exception:
        return 0.0


def _available_ram_gib() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _ensure_nvidia_ld_library_path(env: dict[str, str]) -> None:
    try:
        import site

        found: list[str] = []
        cu13_tail: list[str] = []
        for sp in list(site.getsitepackages()) + [site.getusersitepackages()]:
            nv_root = Path(sp) / "nvidia"
            if not nv_root.is_dir():
                continue
            for lib_dir in sorted(nv_root.glob("*/lib")):
                if not lib_dir.is_dir():
                    continue
                s = str(lib_dir)
                if lib_dir.parent.name == "cu13":
                    cu13_tail.append(s)
                else:
                    found.append(s)
        ordered = found + cu13_tail
        if ordered:
            cur = env.get("LD_LIBRARY_PATH", "")
            parts = [p for p in cur.split(":") if p]
            to_add = [p for p in ordered if p not in parts]
            if to_add:
                env["LD_LIBRARY_PATH"] = ":".join(to_add + parts)
    except Exception:
        pass


def _guard_flashinfer_sampler_nvcc(env: dict[str, str]) -> None:
    if "VLLM_USE_FLASHINFER_SAMPLER" in env:
        return
    ch = env.get("CUDA_HOME", "")
    if ch and not (Path(ch) / "lib64" / "libcudart.so").exists():
        env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
        return
    try:
        nvcc = shutil.which("nvcc", path=env.get("PATH"))
        if not nvcc:
            return
        out = subprocess.check_output([nvcc, "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release\s+(\d+)\.(\d+)", out)
        if m and (int(m.group(1)), int(m.group(2))) < (12, 8):
            env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
    except Exception:
        pass


def _choose_engram_config(ple_mode: str, tp: int) -> dict | None:
    if ple_mode == "none":
        return None
    if ple_mode == "auto":
        avail_gib = _available_ram_gib()
        if tp > 1 and avail_gib >= 60.0:
            ple_mode = "shared_ram"
        elif tp == 1 and avail_gib >= 62.0:
            ple_mode = "pinned_ram"
        else:
            ple_mode = "disk_nvme"
        print(
            f"[bitlimit-serve] Auto PLE mode -> {ple_mode} "
            f"(available host RAM={avail_gib:.1f} GiB, tp={tp})",
            flush=True,
        )

    if ple_mode == "pinned_ram":
        return {"cpu_offload": True, "disk_offload": False}
    if ple_mode == "shared_ram":
        return {"cpu_offload": True, "disk_offload": False, "dp_shared_memory": True}
    if ple_mode == "disk_nvme":
        return {"disk_offload": True}
    raise ValueError(f"Unknown ple_mode: {ple_mode}")


def serve_main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="bitlimit-serve",
        description="Launch vLLM OpenAI-compatible server for BitLimit models.",
    )
    ap.add_argument("model", type=str, help="Hugging Face repo ID or local path")
    ap.add_argument("--host", type=str, default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", type=str, default=None)
    ap.add_argument("--tp", "--tensor-parallel-size", dest="tp", type=int, default=1)
    ap.add_argument("--ep", "--enable-expert-parallel", dest="ep", action="store_true", default=False)
    ap.add_argument(
        "--ple-mode",
        choices=("auto", "pinned_ram", "shared_ram", "disk_nvme", "none"),
        default="auto",
        help="Qwen4 PLE n-gram table offload backend: pinned_ram (fastest), shared_ram (multi-GPU), disk_nvme (low RAM), or auto.",
    )
    ap.add_argument(
        "--ple-dir",
        type=str,
        default=None,
        help="Optional local directory containing Qwen/Qwen4-35B-A3B PLE shards (sets BITLIMIT_PLE_DIR).",
    )
    ap.add_argument(
        "--dense-mode",
        choices=("auto", "bf16", "compressed"),
        default="auto",
        help="Dense projection runtime mode: auto (bf16 on >=32 GiB/TP>1 for max speed, compressed on 24 GiB single GPU for max KV cache), bf16, or compressed.",
    )
    ap.add_argument("--max-model-len", type=int, default=None, help="Max sequence length (auto: 131072 on 24 GiB single GPU, 262144 on >=32 GiB or TP>1)")
    ap.add_argument("--max-num-seqs", type=int, default=32)
    ap.add_argument("--max-num-batched-tokens", type=int, default=8192)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    ap.add_argument("--no-parsers", action="store_true", default=False, help="Disable qwen4 reasoning/tool parsers")
    ap.add_argument("--dry-run", action="store_true", default=False, help="Print resolved vllm command and exit")
    args, extra = ap.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    ensure_cuda_tooling_on_path()
    env = os.environ.copy()
    if args.ple_dir:
        env["BITLIMIT_PLE_DIR"] = args.ple_dir
    _ensure_nvidia_ld_library_path(env)
    _guard_flashinfer_sampler_nvcc(env)

    gpu_gib = _min_visible_gpu_vram_gib()
    is_tight_24g = (args.tp == 1) and (0.0 < gpu_gib < 32.0)

    if args.dense_mode == "auto":
        if "BITLIMIT_DENSE_MODE" not in env:
            env["BITLIMIT_DENSE_MODE"] = "compressed" if is_tight_24g else "bf16"
    else:
        env["BITLIMIT_DENSE_MODE"] = args.dense_mode

    max_model_len = args.max_model_len
    if max_model_len is None:
        if is_tight_24g:
            max_model_len = 131072
            print(
                f"[bitlimit-serve] Detected {gpu_gib:.1f} GiB GPU (tp=1) -> auto-tuning "
                f"--max-model-len={max_model_len}, dense_mode={env['BITLIMIT_DENSE_MODE']} "
                "(pass --max-model-len 262144 --kv-cache-dtype fp8 for full 256K on 24 GiB)",
                flush=True,
            )
        else:
            max_model_len = 262144

    vllm_bin = shutil.which("vllm")
    if vllm_bin is None:
        cand = Path(sys.executable).parent / "vllm"
        vllm_bin = str(cand) if cand.exists() else "vllm"

    cmd: list[str] = [
        vllm_bin,
        "serve",
        args.model,
        "--host",
        args.host,
        "--port",
        str(args.port),
        "--dtype",
        "bfloat16",
        "--trust-remote-code",
        "--tensor-parallel-size",
        str(args.tp),
        "--max-model-len",
        str(max_model_len),
        "--max-num-seqs",
        str(args.max_num_seqs),
        "--max-num-batched-tokens",
        str(args.max_num_batched_tokens),
        "--gpu-memory-utilization",
        str(args.gpu_memory_utilization),
    ]
    if args.served_model_name:
        cmd.extend(["--served-model-name", args.served_model_name])
    if args.ep:
        cmd.append("--enable-expert-parallel")

    engram_cfg = _choose_engram_config(args.ple_mode, args.tp)
    if engram_cfg is not None:
        cmd.extend(["--engram-config", json.dumps(engram_cfg)])

    if not args.no_parsers:
        cmd.extend([
            "--reasoning-parser",
            "qwen4",
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "qwen4",
        ])

    cmd.extend(extra)

    print("[bitlimit-serve] Launching:", " ".join(cmd), flush=True)
    if args.dry_run:
        return
    os.execvpe(cmd[0], cmd, env)
