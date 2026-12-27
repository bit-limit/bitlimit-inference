"""BitLimit CUDA/Triton extension loader, static workspaces, and `torch.library` ops."""
from __future__ import annotations

import hashlib
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from bitlimit_vllm.format import LEGACY_LUT_ELEM, TOTAL_LUT_ELEM

DECODE_MAX_T = int(os.environ.get("BITLIMIT_MOE_DECODE_MAX_T", "256"))
DENSE_DECODE_MAX_B = int(os.environ.get("BITLIMIT_DENSE_DECODE_MAX_B", "8"))
PREFILL_CHUNK_GU = int(os.environ.get("BITLIMIT_MOE_PREFILL_CHUNK", "64"))
PREFILL_TOKEN_CHUNK = int(os.environ.get("BITLIMIT_MOE_PREFILL_TOKEN_CHUNK", "4096"))
DENSE_PREFILL_CHUNK_ROWS = 4096

_EXT_CACHE: Any = None
_TRITON_MOE_FUNCS: tuple[Any, Any, Any] | None = None
_TRITON_MOE_CHECKED = False

# Per-device static workspaces (zero dynamic allocation in Decode & CUDA Graph capture)
_MOE_X_ROT_F32: dict[int, torch.Tensor] = {}
_MOE_GU_OUT: dict[int, torch.Tensor] = {}
_MOE_MID_ROT_F32: dict[int, torch.Tensor] = {}
_MOE_DN_OUT: dict[int, torch.Tensor] = {}
_MOE_GROUP_EXP: dict[int, torch.Tensor] = {}
_MOE_GROUP_SLOTS: dict[int, torch.Tensor] = {}
_MOE_GROUP_LEN: dict[int, torch.Tensor] = {}
_MOE_ACTIVE_MASK: dict[int, torch.Tensor] = {}
_MOE_W_SHARED_WS: dict[int, torch.Tensor] = {}
_CHUNK_EXPERT_MAPS: dict[tuple[int, int, int, int, int], torch.Tensor] = {}

_DENSE_X_ROT_F32: dict[int, torch.Tensor] = {}
_DENSE_X_ROT_BF16: dict[int, torch.Tensor] = {}
_DENSE_Y_ROT_F32: dict[int, torch.Tensor] = {}
_DENSE_Z_AUX_F32: dict[int, torch.Tensor] = {}
_DENSE_W_BF16: dict[int, torch.Tensor] = {}


def _nvcc_major(nvcc_bin: Path) -> str | None:
    try:
        import re
        import subprocess

        out = subprocess.check_output([str(nvcc_bin), "--version"], text=True, stderr=subprocess.STDOUT, timeout=5)
        m = re.search(r"release\s+(\d+)\.", out)
        return m.group(1) if m else None
    except Exception:
        return None


def _detect_cuda_home_and_includes() -> tuple[str | None, list[str]]:
    extra_inc: list[str] = []
    cuda_ver = (torch.version.cuda or "").split(".")[0]

    # 1. Respect user-set CUDA_HOME / CUDA_PATH if its major version matches PyTorch CUDA
    fallback_env: tuple[str, list[str]] | None = None
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        ch = os.environ.get(env_key)
        if ch and Path(ch, "bin", "nvcc").is_file():
            inc = [str(Path(ch) / "include")] if (Path(ch) / "include").is_dir() else []
            if not cuda_ver or _nvcc_major(Path(ch, "bin", "nvcc")) == cuda_ver:
                return ch, inc
            if fallback_env is None:
                fallback_env = (ch, inc)

    # 2. Prefer matching toolkit bundled inside the active Python environment (e.g. nvidia/cu13)
    for sp in sys.path:
        nv_root = Path(sp) / "nvidia"
        if not nv_root.is_dir():
            continue
        if cuda_ver:
            u = nv_root / f"cu{cuda_ver}"
            if (u / "bin" / "nvcc").is_file():
                if (u / "include").is_dir():
                    extra_inc.append(str(u / "include"))
                return str(u), extra_inc
        nvcc_dir = nv_root / "cuda_nvcc"
        if (nvcc_dir / "bin" / "nvcc").is_file():
            for sub in ("cuda_nvcc", "cuda_runtime", "cuda_cccl", "cublas"):
                inc = nv_root / sub / "include"
                if inc.is_dir():
                    extra_inc.append(str(inc))
            return str(nvcc_dir), extra_inc

    if fallback_env is not None:
        return fallback_env

    nvcc_which = shutil.which("nvcc")
    if nvcc_which:
        ch_path = Path(nvcc_which).resolve().parent.parent
        if (ch_path / "include").is_dir():
            extra_inc.append(str(ch_path / "include"))
        return str(ch_path), extra_inc

    sys_cuda = Path("/usr/local/cuda")
    if (sys_cuda / "bin" / "nvcc").is_file():
        if (sys_cuda / "include").is_dir():
            extra_inc.append(str(sys_cuda / "include"))
        return str(sys_cuda), extra_inc
    return None, []


def ensure_cuda_tooling_on_path() -> tuple[str | None, list[str]]:
    """Ensure active environment's ninja and matching CUDA toolkit (nvcc) are discoverable."""
    cuda_home, extra_inc = _detect_cuda_home_and_includes()
    cur_path = os.environ.get("PATH", "")
    path_parts = [p for p in cur_path.split(os.pathsep) if p]

    candidates = [
        str(Path(sys.executable).parent),
        str(Path.home() / ".local" / "bin"),
    ]
    if cuda_home is not None:
        os.environ["CUDA_HOME"] = cuda_home
        candidates.insert(0, str(Path(cuda_home) / "bin"))
        cpp_ext_mod = sys.modules.get("torch.utils.cpp_extension")
        if cpp_ext_mod is not None:
            setattr(cpp_ext_mod, "CUDA_HOME", cuda_home)

    changed = False
    for c in reversed(candidates):
        if Path(c).is_dir() and c not in path_parts:
            path_parts.insert(0, c)
            changed = True
    if changed:
        os.environ["PATH"] = os.pathsep.join(path_parts)
    return cuda_home, extra_inc


def load_cuda_extension(verbose: bool = False) -> Any:
    """Load precompiled `_C` extension if installed, else compile once and cache."""
    global _EXT_CACHE
    if _EXT_CACHE is not None:
        return _EXT_CACHE

    if os.environ.get("BITLIMIT_FORCE_JIT", "0") != "1":
        try:
            from bitlimit_vllm import _C as prebuilt_ext  # type: ignore[attr-defined]
            _EXT_CACHE = prebuilt_ext
            return _EXT_CACHE
        except ImportError:
            pass

    cuda_home, extra_include_paths = ensure_cuda_tooling_on_path()

    import torch.utils.cpp_extension as _cpp_ext
    if cuda_home is not None:
        _cpp_ext.CUDA_HOME = cuda_home
    load = _cpp_ext.load

    csrc_dir = Path(__file__).resolve().parent / "csrc"
    cu_path = csrc_dir / "bitlimit_kernels.cu"
    hdr_path = csrc_dir / "bitlimit_kernels.h"
    cpp_path = csrc_dir / "bitlimit_bindings.cpp"
    hasher = hashlib.sha256()
    for p in (hdr_path, cu_path, cpp_path):
        hasher.update(p.read_bytes())
    src_hash = hasher.hexdigest()[:12]

    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability()
        arch_tag = f"sm{major}{minor}"
        arch_flags = [f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"]
    else:
        arch_tag = "sm89"
        arch_flags = ["-gencode=arch=compute_89,code=sm_89"]

    cache_root = Path(os.environ.get("BITLIMIT_CACHE_DIR", str(Path.home() / ".cache" / "bitlimit_vllm_ext")))
    build_dir = cache_root / f"{arch_tag}_{src_hash}"
    build_dir.mkdir(parents=True, exist_ok=True)

    extra_ldflags: list[str] = []
    if cuda_home is not None:
        cu_lib = Path(cuda_home) / "lib"
        if cu_lib.is_dir() and not (cu_lib / "libcudart.so").exists():
            cands = sorted(cu_lib.glob("libcudart.so.*"))
            if cands:
                shim = build_dir / "libcudart.so"
                if not shim.exists():
                    try:
                        os.symlink(cands[0], shim)
                    except FileExistsError:
                        pass
                extra_ldflags.extend([f"-L{build_dir}", f"-Wl,-rpath,{cu_lib}"])

    _tv = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    _cpp_std = "-std=c++20" if _tv >= (2, 11) else "-std=c++17"
    _cuda_compat = (
        ["-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK"]
        if (torch.version.cuda and torch.version.cuda.startswith("13."))
        else []
    )

    _EXT_CACHE = load(
        name=f"bitlimit_vllm_cuda_{arch_tag}_{src_hash}",
        sources=[str(cu_path), str(cpp_path)],
        build_directory=str(build_dir),
        extra_include_paths=[str(csrc_dir), *extra_include_paths],
        extra_cflags=["-O3", _cpp_std],
        extra_cuda_cflags=[
            "-O3", "--use_fast_math", _cpp_std, *_cuda_compat, *arch_flags
        ],
        extra_ldflags=extra_ldflags,
        verbose=verbose,
    )
    return _EXT_CACHE


def _ensure_lut_f16(lut: torch.Tensor) -> torch.Tensor:
    if lut.dtype == torch.float16 and lut.numel() >= TOTAL_LUT_ELEM and lut.is_contiguous():
        return lut
    out = lut.to(torch.float16).contiguous()
    if out.numel() == LEGACY_LUT_ELEM:
        padded = torch.zeros((TOTAL_LUT_ELEM,), dtype=torch.float16, device=out.device)
        padded[:LEGACY_LUT_ELEM].copy_(out.reshape(-1))
        return padded
    return out


def _get_triton_moe_funcs() -> tuple[Any, Any, Any] | None:
    global _TRITON_MOE_FUNCS, _TRITON_MOE_CHECKED
    if _TRITON_MOE_CHECKED:
        return _TRITON_MOE_FUNCS
    _TRITON_MOE_CHECKED = True
    if os.environ.get("BITLIMIT_DISABLE_TRITON_PREFILL", "0") == "1":
        return None
    try:
        from vllm.model_executor.layers.fused_moe.fused_moe import (
            invoke_fused_moe_triton_kernel,
        )
        from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
            moe_align_block_size,
        )
        from vllm.triton_utils import tl

        _TRITON_MOE_FUNCS = (moe_align_block_size, invoke_fused_moe_triton_kernel, tl)
    except Exception:
        _TRITON_MOE_FUNCS = None
    return _TRITON_MOE_FUNCS


def _dev_idx(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _get_ws(
    cache: dict[int, torch.Tensor],
    device: torch.device,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    zero: bool = False,
) -> torch.Tensor:
    idx = _dev_idx(device)
    need = 1
    for d in shape:
        need *= d
    ws = cache.get(idx)
    if ws is not None and ws.dtype == dtype and ws.numel() >= need:
        return ws[:need].view(*shape)
    if not torch.cuda.is_current_stream_capturing():
        ws = torch.zeros(need, dtype=dtype, device=device) if zero else torch.empty(need, dtype=dtype, device=device)
        cache[idx] = ws
        return ws.view(*shape)
    return torch.zeros(shape, dtype=dtype, device=device) if zero else torch.empty(shape, dtype=dtype, device=device)


def ensure_moe_workspaces(
    device: torch.device,
    max_decode_t: int = DECODE_MAX_T,
    top_k: int = 8,
    hidden_size: int = 2048,
    intermediate_size: int = 512,
    local_num_experts: int = 256,
) -> None:
    """Pre-allocate static decode & grouping scratchpads outside CUDA Graph capture."""
    max_slots = max(max_decode_t * top_k, 512)
    _get_ws(_MOE_X_ROT_F32, device, (max_decode_t, hidden_size), torch.float32)
    _get_ws(_MOE_GU_OUT, device, (max_slots, 2 * intermediate_size), torch.bfloat16)
    _get_ws(_MOE_MID_ROT_F32, device, (max_slots, intermediate_size), torch.float32)
    _get_ws(_MOE_DN_OUT, device, (max_slots, hidden_size), torch.bfloat16)
    _get_ws(_MOE_GROUP_EXP, device, (max_slots,), torch.int32)
    _get_ws(_MOE_GROUP_SLOTS, device, (max_slots * 4,), torch.int32)
    _get_ws(_MOE_GROUP_LEN, device, (max_slots,), torch.uint8)
    _get_ws(_MOE_ACTIVE_MASK, device, (max(local_num_experts, 256),), torch.uint8)


def ensure_dense_workspaces(
    device: torch.device,
    max_decode_b: int = DENSE_DECODE_MAX_B,
    max_k: int = 4096,
    max_m: int = 8192,
    max_w_elems: int = 8192 * 2048,
) -> None:
    """Pre-allocate static dense scratchpads outside CUDA Graph capture."""
    _get_ws(_DENSE_X_ROT_F32, device, (max_decode_b, max_k), torch.float32)
    _get_ws(_DENSE_X_ROT_BF16, device, (DENSE_PREFILL_CHUNK_ROWS, max_k), torch.bfloat16)
    _get_ws(_DENSE_Y_ROT_F32, device, (max_decode_b, max_m), torch.float32, zero=True)
    _get_ws(_DENSE_Z_AUX_F32, device, (max_decode_b, 64), torch.float32)
    _get_ws(_DENSE_W_BF16, device, (max_w_elems,), torch.bfloat16)


def _get_chunk_expert_map(
    device: torch.device,
    global_num_experts: int,
    e0: int,
    e1: int,
    expert_map: torch.Tensor | None,
) -> torch.Tensor:
    emap_id = int(expert_map.data_ptr()) if (expert_map is not None and expert_map.numel() > 0) else 0
    key = (_dev_idx(device), global_num_experts, e0, e1, emap_id)
    cached = _CHUNK_EXPERT_MAPS.get(key)
    if cached is not None:
        return cached
    if expert_map is not None and expert_map.numel() > 0:
        le = expert_map.to(device=device, dtype=torch.int32)
    else:
        le = torch.arange(global_num_experts, device=device, dtype=torch.int32)
    valid = (le >= e0) & (le < e1)
    cmap = torch.where(valid, le - e0, torch.full_like(le, -1)).contiguous()
    _CHUNK_EXPERT_MAPS[key] = cmap
    return cmap


def _select_triton_moe_config(T: int, top_k: int, N: int, K: int, chunk_e: int) -> dict[str, int]:
    avg_tok_per_e = (T * top_k) / max(chunk_e, 1)
    if avg_tok_per_e <= 16:
        block_m, num_stages = 16, 4
    elif avg_tok_per_e <= 48:
        block_m, num_stages = 32, 3
    else:
        block_m, num_stages = 64, 3
    return {
        "BLOCK_SIZE_M": block_m,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 8 if avg_tok_per_e > 32 else 1,
        "SPLIT_K": 1,
        "num_warps": 4,
        "num_stages": num_stages,
    }


def _prefill_triton_chunked(
    ext: Any,
    x_bf16: torch.Tensor,
    topk_w_f32: torch.Tensor,
    topk_i32_2d: torch.Tensor,
    expert_map_opt: torch.Tensor | None,
    gu_bs_u32: torch.Tensor,
    gu_tile_off: torch.Tensor,
    gu_tile_mid: torch.Tensor,
    gu_tile_sc: torch.Tensor,
    gu_lut: torch.Tensor,
    gu_s_l: torch.Tensor,
    gu_s_r: torch.Tensor,
    gu_u_out_opt: torch.Tensor | None,
    dn_bs_u32: torch.Tensor,
    dn_tile_off: torch.Tensor,
    dn_tile_mid: torch.Tensor,
    dn_tile_sc: torch.Tensor,
    dn_lut: torch.Tensor,
    dn_s_l: torch.Tensor,
    dn_s_r: torch.Tensor,
    dn_u_out_opt: torch.Tensor | None,
    global_num_experts: int,
    local_num_experts: int,
    intermediate_size: int,
    triton_funcs: tuple[Any, Any, Any],
) -> torch.Tensor:
    moe_align_block_size, invoke_fused_moe_triton_kernel, tl = triton_funcs
    T, hidden_size = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    top_k = int(topk_i32_2d.shape[1])
    w13_m = 2 * intermediate_size
    dev = x_bf16.device
    num_slots = T * top_k
    topk_i32_flat = topk_i32_2d.reshape(-1)
    has_emap = expert_map_opt is not None and expert_map_opt.numel() > 0

    x_rot_bf16 = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=dev)
    ext.launch_moe_h512(x_bf16, gu_s_r, x_rot_bf16, True)

    active_mask = _get_ws(_MOE_ACTIVE_MASK, dev, (local_num_experts,), torch.uint8)
    ext.launch_moe_mark_active(topk_i32_flat, expert_map_opt, active_mask, global_num_experts, local_num_experts)

    chunk_gu = max(1, min(PREFILL_CHUNK_GU, local_num_experts))
    gu_out = (
        torch.zeros((T, top_k, w13_m), dtype=torch.bfloat16, device=dev)
        if has_emap
        else torch.empty((T, top_k, w13_m), dtype=torch.bfloat16, device=dev)
    )
    cfg_gu = _select_triton_moe_config(T, top_k, w13_m, hidden_size, local_num_experts)

    for e0 in range(0, local_num_experts, chunk_gu):
        e1 = min(local_num_experts, e0 + chunk_gu)
        clen = e1 - e0
        w_gu = _get_ws(_MOE_W_SHARED_WS, dev, (clen, w13_m, hidden_size), torch.bfloat16)
        ext.launch_moe_dequant_chunk_bf16(
            active_mask, e0, clen, local_num_experts,
            gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_u_out_opt,
            w_gu, w13_m, hidden_size,
        )
        cmap = _get_chunk_expert_map(dev, global_num_experts, e0, e1, expert_map_opt)
        s_ids, e_ids, ntp = moe_align_block_size(
            topk_i32_2d, cfg_gu["BLOCK_SIZE_M"], global_num_experts,
            expert_map=cmap, ignore_invalid_experts=True,
        )
        invoke_fused_moe_triton_kernel(
            A=x_rot_bf16,
            B=w_gu,
            C=gu_out,
            A_scale=None,
            B_scale=None,
            topk_weights=None,
            sorted_token_ids=s_ids,
            expert_ids=e_ids,
            num_tokens_post_padded=ntp,
            mul_routed_weight=False,
            top_k=top_k,
            config=cfg_gu,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )

    mid_rot_bf16 = torch.empty((num_slots, intermediate_size), dtype=torch.bfloat16, device=dev)
    ext.launch_moe_fused_swiglu_h512(gu_out.view(num_slots, w13_m), dn_s_r, mid_rot_bf16, True)
    del gu_out

    chunk_dn = max(1, min(chunk_gu * 2, local_num_experts))
    dn_out = torch.empty((T, top_k, hidden_size), dtype=torch.bfloat16, device=dev)
    cfg_dn = _select_triton_moe_config(T, top_k, hidden_size, intermediate_size, local_num_experts)

    for e0 in range(0, local_num_experts, chunk_dn):
        e1 = min(local_num_experts, e0 + chunk_dn)
        clen = e1 - e0
        w_dn = _get_ws(_MOE_W_SHARED_WS, dev, (clen, hidden_size, intermediate_size), torch.bfloat16)
        ext.launch_moe_dequant_chunk_bf16(
            active_mask, e0, clen, local_num_experts,
            dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_u_out_opt,
            w_dn, hidden_size, intermediate_size,
        )
        cmap = _get_chunk_expert_map(dev, global_num_experts, e0, e1, expert_map_opt)
        s_ids, e_ids, ntp = moe_align_block_size(
            topk_i32_2d, cfg_dn["BLOCK_SIZE_M"], global_num_experts,
            expert_map=cmap, ignore_invalid_experts=True,
        )
        invoke_fused_moe_triton_kernel(
            A=mid_rot_bf16,
            B=w_dn,
            C=dn_out,
            A_scale=None,
            B_scale=None,
            topk_weights=None,
            sorted_token_ids=s_ids,
            expert_ids=e_ids,
            num_tokens_post_padded=ntp,
            mul_routed_weight=False,
            top_k=1,
            config=cfg_dn,
            compute_type=tl.bfloat16,
            use_fp8_w8a8=False,
            use_int8_w8a8=False,
            use_int8_w8a16=False,
            use_int4_w4a16=False,
            per_channel_quant=False,
        )

    y_out = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=dev)
    ext.launch_moe_weighted_reduce(
        dn_out.view(num_slots, hidden_size),
        topk_w_f32,
        topk_i32_flat if has_emap else None,
        expert_map_opt if has_emap else None,
        y_out,
        T, hidden_size, top_k, global_num_experts, local_num_experts,
    )
    return y_out


def _prefill_fallback_eager(
    ext: Any,
    x_bf16: torch.Tensor,
    topk_w_f32: torch.Tensor,
    topk_i32_2d: torch.Tensor,
    expert_map_opt: torch.Tensor | None,
    gu_bs_u32: torch.Tensor,
    gu_tile_off: torch.Tensor,
    gu_tile_mid: torch.Tensor,
    gu_tile_sc: torch.Tensor,
    gu_lut: torch.Tensor,
    gu_s_l: torch.Tensor,
    gu_s_r: torch.Tensor,
    gu_u_out_opt: torch.Tensor | None,
    dn_bs_u32: torch.Tensor,
    dn_tile_off: torch.Tensor,
    dn_tile_mid: torch.Tensor,
    dn_tile_sc: torch.Tensor,
    dn_lut: torch.Tensor,
    dn_s_l: torch.Tensor,
    dn_s_r: torch.Tensor,
    dn_u_out_opt: torch.Tensor | None,
    global_num_experts: int,
    local_num_experts: int,
    intermediate_size: int,
) -> torch.Tensor:
    T, hidden_size = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    top_k = int(topk_i32_2d.shape[1])
    w13_m = 2 * intermediate_size
    dev = x_bf16.device
    has_emap = expert_map_opt is not None and expert_map_opt.numel() > 0

    x_rot_bf16 = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=dev)
    ext.launch_moe_h512(x_bf16, gu_s_r, x_rot_bf16, True)

    flat_e = topk_i32_2d.reshape(-1).to(torch.long)
    if has_emap:
        valid_g = (flat_e >= 0) & (flat_e < global_num_experts)
        flat_e = torch.where(
            valid_g,
            expert_map_opt.to(torch.long)[flat_e.clamp(0, global_num_experts - 1)],
            torch.full_like(flat_e, -1),
        )
    flat_w = topk_w_f32.reshape(-1)
    flat_tok = torch.arange(T, device=dev, dtype=torch.long).unsqueeze(1).expand(T, top_k).reshape(-1)
    valid = (flat_e >= 0) & (flat_e < local_num_experts)
    if not bool(valid.all().item()):
        flat_e = flat_e[valid]
        flat_w = flat_w[valid]
        flat_tok = flat_tok[valid]
        if flat_e.numel() == 0:
            return torch.zeros((T, hidden_size), dtype=torch.bfloat16, device=dev)

    order = torch.argsort(flat_e, stable=False)
    sorted_e = flat_e.index_select(0, order)
    sorted_tok = flat_tok.index_select(0, order)
    sorted_w = flat_w.index_select(0, order)

    counts = torch.bincount(sorted_e, minlength=local_num_experts)
    offs = counts.cumsum(0)
    active_e = torch.nonzero(counts > 0, as_tuple=False).squeeze(-1)
    n_act = int(active_e.numel())
    use_gmm = (torch.cuda.get_device_capability(dev)[0] >= 9) and hasattr(F, "grouped_mm")

    counts_cpu = counts.cpu().tolist()
    offs_cpu = offs.cpu().tolist()
    active_cpu = active_e.cpu().tolist()

    x_sorted = x_rot_bf16.index_select(0, sorted_tok).contiguous()
    out_f32 = torch.zeros((T, hidden_size), dtype=torch.float32, device=dev)
    chunk_sz = max(1, min(PREFILL_CHUNK_GU, 64))

    for c0 in range(0, n_act, chunk_sz):
        c1 = min(n_act, c0 + chunk_sz)
        clen = c1 - c0
        chunk_e_i32 = active_e[c0:c1].to(torch.int32).contiguous()
        w_gu = _get_ws(_MOE_W_SHARED_WS, dev, (clen, w13_m, hidden_size), torch.bfloat16)
        ext.launch_moe_dequant_active_bf16(
            chunk_e_i32, gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, w_gu, w13_m, hidden_size,
            gu_u_out_opt,
        )

        c_offs = []
        tok_slices = []
        tot_c = 0
        for la in range(clen):
            eid = active_cpu[c0 + la]
            cnt = counts_cpu[eid]
            s1 = offs_cpu[eid]
            s0 = s1 - cnt
            tot_c += cnt
            c_offs.append(tot_c)
            tok_slices.append((la, s0, s1))

        if use_gmm and clen > 1:
            x_c = torch.cat([x_sorted[s0:s1] for _, s0, s1 in tok_slices], dim=0).contiguous()
            tok_c_all = torch.cat([sorted_tok[s0:s1] for _, s0, s1 in tok_slices], dim=0)
            offs_t = torch.tensor(c_offs, dtype=torch.int32, device=dev)
            gu_cat = F.grouped_mm(x_c, w_gu.transpose(1, 2), offs=offs_t)
            mid_rot = torch.empty((tot_c, intermediate_size), dtype=torch.bfloat16, device=dev)
            ext.launch_moe_fused_swiglu_h512(gu_cat, dn_s_r, mid_rot, True)
            w_dn = _get_ws(_MOE_W_SHARED_WS, dev, (clen, hidden_size, intermediate_size), torch.bfloat16)
            ext.launch_moe_dequant_active_bf16(
                chunk_e_i32, dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, w_dn, hidden_size, intermediate_size,
                dn_u_out_opt,
            )
            dn_cat = F.grouped_mm(mid_rot, w_dn.transpose(1, 2), offs=offs_t).float()
            w_c = torch.cat([sorted_w[s0:s1] for _, s0, s1 in tok_slices], dim=0)
            dn_cat.mul_(w_c.unsqueeze(-1))
            out_f32.index_add_(0, tok_c_all, dn_cat)
        else:
            gu_list = [F.linear(x_sorted[s0:s1], w_gu[la]) for la, s0, s1 in tok_slices]
            gu_cat = torch.cat(gu_list, dim=0).contiguous()
            mid_rot = torch.empty((tot_c, intermediate_size), dtype=torch.bfloat16, device=dev)
            ext.launch_moe_fused_swiglu_h512(gu_cat, dn_s_r, mid_rot, True)
            w_dn = _get_ws(_MOE_W_SHARED_WS, dev, (clen, hidden_size, intermediate_size), torch.bfloat16)
            ext.launch_moe_dequant_active_bf16(
                chunk_e_i32, dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, w_dn, hidden_size, intermediate_size,
                dn_u_out_opt,
            )
            dn_list = []
            cur = 0
            for la, s0, s1 in tok_slices:
                cnt = s1 - s0
                dn_list.append(F.linear(mid_rot[cur : cur + cnt], w_dn[la]))
                cur += cnt
            dn_cat_bf = torch.cat(dn_list, dim=0).contiguous()
            cur = 0
            for la, s0, s1 in tok_slices:
                cnt = s1 - s0
                dn = dn_cat_bf[cur : cur + cnt].float()
                cur += cnt
                dn.mul_(sorted_w[s0:s1].unsqueeze(-1))
                out_f32.index_add_(0, sorted_tok[s0:s1], dn)

    return out_f32.to(torch.bfloat16)


@torch.library.custom_op("bitlimit::routed_moe_forward", mutates_args=())
def _routed_moe_op(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gu_bs_u32: torch.Tensor,
    gu_tile_off: torch.Tensor,
    gu_tile_mid: torch.Tensor,
    gu_tile_sc: torch.Tensor,
    gu_lut: torch.Tensor,
    gu_s_l: torch.Tensor,
    gu_s_r: torch.Tensor,
    dn_bs_u32: torch.Tensor,
    dn_tile_off: torch.Tensor,
    dn_tile_mid: torch.Tensor,
    dn_tile_sc: torch.Tensor,
    dn_lut: torch.Tensor,
    dn_s_l: torch.Tensor,
    dn_s_r: torch.Tensor,
    expert_map: torch.Tensor | None,
    gu_u_out: torch.Tensor | None,
    dn_u_out: torch.Tensor | None,
    global_num_experts: int,
    local_num_experts: int,
    intermediate_size: int,
) -> torch.Tensor:
    ext = load_cuda_extension()
    gu_lut = _ensure_lut_f16(gu_lut)
    dn_lut = _ensure_lut_f16(dn_lut)
    x_bf16 = x.contiguous() if x.dtype == torch.bfloat16 else x.to(torch.bfloat16).contiguous()
    T, hidden_size = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    if T == 0:
        return torch.empty_like(x)
    top_k = int(topk_ids.shape[1])
    w13_m = 2 * int(intermediate_size)
    dev = x_bf16.device
    capturing = torch.cuda.is_current_stream_capturing()

    topk_i32_2d = topk_ids.to(torch.int32).contiguous()
    topk_i32_flat = topk_i32_2d.reshape(-1)
    topk_w_f32 = topk_weights.reshape(-1).to(torch.float32).contiguous()
    num_slots = T * top_k
    has_emap = expert_map is not None and expert_map.numel() > 0

    # Decode & CUDA Graph path (zero CPU sync, zero weight materialization)
    if T <= DECODE_MAX_T or capturing:
        x_rot_f32 = _get_ws(_MOE_X_ROT_F32, dev, (T, hidden_size), torch.float32)
        gu_out = _get_ws(_MOE_GU_OUT, dev, (num_slots, w13_m), torch.bfloat16)
        mid_rot_f32 = _get_ws(_MOE_MID_ROT_F32, dev, (num_slots, intermediate_size), torch.float32)
        dn_out = _get_ws(_MOE_DN_OUT, dev, (num_slots, hidden_size), torch.bfloat16)
        y_out = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=dev)

        ext.launch_moe_h512(x_bf16, gu_s_r, x_rot_f32, False)

        use_grouped = (
            T >= 2
            and num_slots <= 2048
            and local_num_experts <= 512
            and os.environ.get("BITLIMIT_DISABLE_GROUPED_DECODE", "0") != "1"
        )
        if use_grouped:
            g_exp = _get_ws(_MOE_GROUP_EXP, dev, (num_slots,), torch.int32)
            g_slots = _get_ws(_MOE_GROUP_SLOTS, dev, (num_slots * 4,), torch.int32)
            g_len = _get_ws(_MOE_GROUP_LEN, dev, (num_slots,), torch.uint8)
            ext.launch_moe_build_groups(
                topk_i32_flat, expert_map if has_emap else None,
                g_exp, g_slots, g_len, global_num_experts, local_num_experts,
            )
            ext.launch_moe_grouped_gemmv(
                x_rot_f32, g_exp, g_slots, g_len,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_u_out,
                gu_out, w13_m, hidden_size, top_k, False,
            )
            ext.launch_moe_fused_swiglu_h512(gu_out, dn_s_r, mid_rot_f32, False)
            ext.launch_moe_grouped_gemmv(
                mid_rot_f32, g_exp, g_slots, g_len,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_u_out,
                dn_out, hidden_size, intermediate_size, top_k, True,
            )
        else:
            ext.launch_moe_gemv_routed(
                x_rot_f32, topk_i32_flat, expert_map if has_emap else None,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_u_out,
                gu_out, w13_m, hidden_size, top_k, global_num_experts, local_num_experts, False,
            )
            ext.launch_moe_fused_swiglu_h512(gu_out, dn_s_r, mid_rot_f32, False)
            ext.launch_moe_gemv_routed(
                mid_rot_f32, topk_i32_flat, expert_map if has_emap else None,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_u_out,
                dn_out, hidden_size, intermediate_size, top_k, global_num_experts, local_num_experts, True,
            )

        ext.launch_moe_weighted_reduce(
            dn_out, topk_w_f32,
            topk_i32_flat if (has_emap or use_grouped) else None,
            expert_map if has_emap else None,
            y_out,
            T, hidden_size, top_k, global_num_experts, local_num_experts,
        )
        return y_out if x.dtype == torch.bfloat16 else y_out.to(x.dtype)

    # Prefill path (chunked active-skip dequant + Triton grouped GEMM)
    triton_funcs = _get_triton_moe_funcs()
    if T <= PREFILL_TOKEN_CHUNK:
        if triton_funcs is not None:
            y_out = _prefill_triton_chunked(
                ext, x_bf16, topk_w_f32, topk_i32_2d, expert_map if has_emap else None,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_s_r, gu_u_out,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_s_r, dn_u_out,
                global_num_experts, local_num_experts, intermediate_size, triton_funcs,
            )
        else:
            y_out = _prefill_fallback_eager(
                ext, x_bf16, topk_w_f32, topk_i32_2d, expert_map if has_emap else None,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_s_r, gu_u_out,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_s_r, dn_u_out,
                global_num_experts, local_num_experts, intermediate_size,
            )
        return y_out if x.dtype == torch.bfloat16 else y_out.to(x.dtype)

    y_out = torch.empty((T, hidden_size), dtype=torch.bfloat16, device=dev)
    for t0 in range(0, T, PREFILL_TOKEN_CHUNK):
        t1 = min(T, t0 + PREFILL_TOKEN_CHUNK)
        if triton_funcs is not None:
            yc = _prefill_triton_chunked(
                ext, x_bf16[t0:t1], topk_weights[t0:t1].reshape(-1).to(torch.float32).contiguous(),
                topk_i32_2d[t0:t1].contiguous(), expert_map if has_emap else None,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_s_r, gu_u_out,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_s_r, dn_u_out,
                global_num_experts, local_num_experts, intermediate_size, triton_funcs,
            )
        else:
            yc = _prefill_fallback_eager(
                ext, x_bf16[t0:t1], topk_weights[t0:t1].reshape(-1).to(torch.float32).contiguous(),
                topk_i32_2d[t0:t1].contiguous(), expert_map if has_emap else None,
                gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_s_r, gu_u_out,
                dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_s_r, dn_u_out,
                global_num_experts, local_num_experts, intermediate_size,
            )
        y_out[t0:t1].copy_(yc)
    return y_out if x.dtype == torch.bfloat16 else y_out.to(x.dtype)


@_routed_moe_op.register_fake
def _routed_moe_fake(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gu_bs_u32: torch.Tensor,
    gu_tile_off: torch.Tensor,
    gu_tile_mid: torch.Tensor,
    gu_tile_sc: torch.Tensor,
    gu_lut: torch.Tensor,
    gu_s_l: torch.Tensor,
    gu_s_r: torch.Tensor,
    dn_bs_u32: torch.Tensor,
    dn_tile_off: torch.Tensor,
    dn_tile_mid: torch.Tensor,
    dn_tile_sc: torch.Tensor,
    dn_lut: torch.Tensor,
    dn_s_l: torch.Tensor,
    dn_s_r: torch.Tensor,
    expert_map: torch.Tensor | None,
    gu_u_out: torch.Tensor | None,
    dn_u_out: torch.Tensor | None,
    global_num_experts: int,
    local_num_experts: int,
    intermediate_size: int,
) -> torch.Tensor:
    return torch.empty_like(x)


def routed_moe_forward(
    x: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    gu_bs_u32: torch.Tensor,
    gu_tile_off: torch.Tensor,
    gu_tile_mid: torch.Tensor,
    gu_tile_sc: torch.Tensor,
    gu_lut: torch.Tensor,
    gu_s_l: torch.Tensor,
    gu_s_r: torch.Tensor,
    dn_bs_u32: torch.Tensor,
    dn_tile_off: torch.Tensor,
    dn_tile_mid: torch.Tensor,
    dn_tile_sc: torch.Tensor,
    dn_lut: torch.Tensor,
    dn_s_l: torch.Tensor,
    dn_s_r: torch.Tensor,
    num_experts: int,
    intermediate_size: int,
    expert_map: torch.Tensor | None = None,
    local_num_experts: int | None = None,
    gu_u_out: torch.Tensor | None = None,
    dn_u_out: torch.Tensor | None = None,
) -> torch.Tensor:
    if expert_map is not None and expert_map.numel() > 0:
        glob_e = max(int(num_experts), int(expert_map.numel()))
        loc_e = int(local_num_experts) if local_num_experts is not None else int(num_experts)
    else:
        glob_e = int(num_experts)
        loc_e = int(local_num_experts) if local_num_experts is not None else int(num_experts)
    return torch.ops.bitlimit.routed_moe_forward(
        x, topk_weights, topk_ids,
        gu_bs_u32, gu_tile_off, gu_tile_mid, gu_tile_sc, gu_lut, gu_s_l, gu_s_r,
        dn_bs_u32, dn_tile_off, dn_tile_mid, dn_tile_sc, dn_lut, dn_s_l, dn_s_r,
        expert_map, gu_u_out, dn_u_out,
        glob_e, loc_e, int(intermediate_size),
    )


@torch.library.custom_op("bitlimit::dense_linear_single", mutates_args=())
def _dense_linear_single_op(
    x: torch.Tensor,
    bitstream_u32: torch.Tensor,
    tile_u32_off: torch.Tensor,
    tile_mode_id: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_slab: torch.Tensor,
    s_l: torch.Tensor,
    s_r: torch.Tensor,
    row_perm: torch.Tensor,
    col_perm: torch.Tensor,
    out_sc: torch.Tensor,
    in_sc: torch.Tensor,
    aux_b_col: torch.Tensor,
    aux_a_perm: torch.Tensor,
    aux_a_orig: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    ext = load_cuda_extension()
    lut_slab = _ensure_lut_f16(lut_slab)
    x_2d = x.reshape(-1, x.shape[-1])
    if x_2d.dtype != torch.bfloat16:
        x_2d = x_2d.to(torch.bfloat16)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    B, K = int(x_2d.shape[0]), int(x_2d.shape[1])
    M = int(row_perm.shape[0])
    y = torch.empty((B, M), dtype=torch.bfloat16, device=x_2d.device)
    if B == 0:
        return y.view(*x.shape[:-1], M)

    opt_in_sc = in_sc if in_sc.numel() > 0 else None
    opt_out_sc = out_sc if out_sc.numel() > 0 else None
    has_aux = aux_b_col.numel() > 0

    if B <= DENSE_DECODE_MAX_B:
        x_rot = _get_ws(_DENSE_X_ROT_F32, x_2d.device, (B, K), torch.float32, zero=False)
        y_rot = _get_ws(_DENSE_Y_ROT_F32, x_2d.device, (B, M), torch.float32, zero=True)
        z_aux = _get_ws(_DENSE_Z_AUX_F32, x_2d.device, (B, max(int(aux_b_col.shape[0]), 1)), torch.float32, zero=False)
        ext.launch_dense_h512_input(x_2d, opt_in_sc, col_perm, s_r, x_rot, False)
        ext.launch_dense_gemv_fused(
            x_2d, x_rot,
            bitstream_u32, tile_u32_off, tile_mode_id, tile_scales, lut_slab,
            s_l, opt_out_sc, row_perm,
            aux_b_col if has_aux else None,
            aux_a_perm if has_aux else None,
            bias,
            z_aux, y_rot, y,
            M, M, 0,
        )
    else:
        w_bf16 = _get_ws(_DENSE_W_BF16, x_2d.device, (M, K), torch.bfloat16, zero=False)
        ext.launch_dense_dequant_bf16(
            bitstream_u32, tile_u32_off, tile_mode_id, tile_scales, lut_slab,
            s_l, opt_out_sc, row_perm, w_bf16, M, K,
        )
        for c0 in range(0, B, DENSE_PREFILL_CHUNK_ROWS):
            c1 = min(B, c0 + DENSE_PREFILL_CHUNK_ROWS)
            xc = x_2d[c0:c1]
            bc = c1 - c0
            xr_bf = _get_ws(_DENSE_X_ROT_BF16, x_2d.device, (bc, K), torch.bfloat16, zero=False)
            ext.launch_dense_h512_input(xc, opt_in_sc, col_perm, s_r, xr_bf, True)
            yc = F.linear(xr_bf, w_bf16, bias)
            if has_aux:
                z = F.linear(xc, aux_b_col)
                yc = yc + F.linear(z, aux_a_orig)
            y[c0:c1].copy_(yc)

    return y.view(*x.shape[:-1], M)


@_dense_linear_single_op.register_fake
def _dense_linear_single_fake(
    x: torch.Tensor,
    bitstream_u32: torch.Tensor,
    tile_u32_off: torch.Tensor,
    tile_mode_id: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_slab: torch.Tensor,
    s_l: torch.Tensor,
    s_r: torch.Tensor,
    row_perm: torch.Tensor,
    col_perm: torch.Tensor,
    out_sc: torch.Tensor,
    in_sc: torch.Tensor,
    aux_b_col: torch.Tensor,
    aux_a_perm: torch.Tensor,
    aux_a_orig: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    M = row_perm.shape[0]
    return x.new_empty((*x.shape[:-1], M), dtype=torch.bfloat16)


def dense_linear_single(
    x: torch.Tensor,
    bitstream_u32: torch.Tensor,
    tile_u32_off: torch.Tensor,
    tile_mode_id: torch.Tensor,
    tile_scales: torch.Tensor,
    lut_slab: torch.Tensor,
    s_l: torch.Tensor,
    s_r: torch.Tensor,
    row_perm: torch.Tensor,
    col_perm: torch.Tensor,
    out_sc: torch.Tensor,
    in_sc: torch.Tensor,
    aux_b_col: torch.Tensor,
    aux_a_perm: torch.Tensor,
    aux_a_orig: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    return torch.ops.bitlimit.dense_linear_single(
        x, bitstream_u32, tile_u32_off, tile_mode_id, tile_scales, lut_slab,
        s_l, s_r, row_perm, col_perm, out_sc, in_sc,
        aux_b_col, aux_a_perm, aux_a_orig, bias,
    )
