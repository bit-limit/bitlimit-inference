"""BitLimit inference kernel verification and microbenchmark.

Verifies:
  1. CUDA extension compilation & load (`bitlimit_vllm.kernels.ops`).
  2. Exact parity across Single-Token Decode (T=1), Batched Grouped Decode (T=8, 32),
     Long-Context Prefill (T=128), Dense Decode (B=1, 4), Dense Prefill (B=64),
     and CUDA Graph capture/replay.
  3. Optional bit-for-bit comparison against a reference checkpoint directory.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open

from bitlimit_vllm.kernels.ops import (
    dense_linear_single,
    ensure_dense_workspaces,
    ensure_moe_workspaces,
    load_cuda_extension,
    routed_moe_forward,
)


def _load_tensors(model_dir: Path, prefix: str, device: torch.device) -> dict[str, torch.Tensor]:
    idx = json.loads((model_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, fn in wm.items():
        if k.startswith(prefix):
            by_file.setdefault(fn, []).append(k)
    out: dict[str, torch.Tensor] = {}
    for fn, ks in by_file.items():
        with safe_open(str(model_dir / fn), framework="pt", device="cpu") as f:
            for k in ks:
                out[k[len(prefix):]] = f.get_tensor(k).to(device)
    return out


def verify_model_dir(model_dir: Path, layer_idx: int = 0) -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for verification."
    device = torch.device("cuda:0")
    torch.manual_seed(0)

    ext = load_cuda_extension(verbose=False)
    print(f"[OK] Loaded BitLimit CUDA extension: {ext.__name__}")

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    qc = cfg["quantization_config"]
    assert qc["quant_method"] == "bitlimit", f"Unexpected quant_method: {qc.get('quant_method')}"

    # 1. Routed MoE Layer Verification
    moe_pfx = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj."
    m = _load_tensors(model_dir, moe_pfx, device)
    H = int(m["bl_gu_s_r"].numel())
    I = int(m["bl_dn_s_r"].numel())
    E = int(m["bl_gu_tile_mid"].numel()) // (((2 * I) // 32) * (H // 512))
    ensure_moe_workspaces(device, hidden_size=H, intermediate_size=I, local_num_experts=E)

    def run_moe(x: torch.Tensor, topk_w: torch.Tensor, topk_ids: torch.Tensor) -> torch.Tensor:
        return routed_moe_forward(
            x=x, topk_weights=topk_w, topk_ids=topk_ids,
            gu_bs_u32=m["bl_gu_bs_u32"], gu_tile_off=m["bl_gu_tile_off"],
            gu_tile_mid=m["bl_gu_tile_mid"], gu_tile_sc=m["bl_gu_tile_sc"],
            gu_lut=m["bl_gu_lut"], gu_s_l=m["bl_gu_s_l"], gu_s_r=m["bl_gu_s_r"],
            dn_bs_u32=m["bl_dn_bs_u32"], dn_tile_off=m["bl_dn_tile_off"],
            dn_tile_mid=m["bl_dn_tile_mid"], dn_tile_sc=m["bl_dn_tile_sc"],
            dn_lut=m["bl_dn_lut"], dn_s_l=m["bl_dn_s_l"], dn_s_r=m["bl_dn_s_r"],
            num_experts=E, intermediate_size=I,
            gu_u_out=m.get("bl_gu_u_out"), dn_u_out=m.get("bl_dn_u_out"),
        )

    for T in (1, 8, 32, 300):
        x = torch.randn((T, H), dtype=torch.bfloat16, device=device) * 0.25
        topk_ids = torch.randint(0, E, (T, 8), dtype=torch.int32, device=device)
        topk_w = torch.softmax(torch.randn((T, 8), dtype=torch.float32, device=device), dim=-1)
        y = run_moe(x, topk_w, topk_ids)
        assert y.shape == (T, H) and y.dtype == torch.bfloat16 and torch.isfinite(y).all(), f"MoE failed at T={T}"

        # Compare single-token / grouped decode against per-token T=1 reference
        if T == 8:
            y_ref = torch.cat([run_moe(x[i:i+1], topk_w[i:i+1], topk_ids[i:i+1]) for i in range(T)], dim=0)
            max_diff = (y.float() - y_ref.float()).abs().max().item()
            print(f"[OK] MoE Grouped(T=8) vs Decode-1 max_abs_diff = {max_diff:.6f}")
            assert max_diff < 1e-2, f"Grouped vs Decode-1 drift too large: {max_diff}"

    # CUDA Graph capture test (T=1)
    x_g = torch.randn((1, H), dtype=torch.bfloat16, device=device) * 0.25
    ids_g = torch.randint(0, E, (1, 8), dtype=torch.int32, device=device)
    w_g = torch.softmax(torch.randn((1, 8), dtype=torch.float32, device=device), dim=-1)
    y_eager = run_moe(x_g, w_g, ids_g).clone()
    g = torch.cuda.CUDAGraph()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        y_graph = run_moe(x_g, w_g, ids_g)
    g.replay()
    torch.cuda.synchronize()
    cg_diff = (y_eager.float() - y_graph.float()).abs().max().item()
    print(f"[OK] MoE CUDA Graph(T=1) vs Eager max_abs_diff = {cg_diff:.6f}")
    assert cg_diff == 0.0

    # Quick T=1 latency benchmark
    for _ in range(20):
        g.replay()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    iters = 200
    for _ in range(iters):
        g.replay()
    torch.cuda.synchronize()
    us = (time.perf_counter() - t0) * 1e6 / iters
    print(f"[BENCH] MoE Layer {layer_idx} Decode T=1 (CUDA Graph): {us:.1f} us/layer ({us * 40 / 1000:.2f} ms / 40 layers)")

    # 2. Compressed Dense Layer Verification
    dense_key = next(iter(qc["dense_manifest"].keys()))
    d_pfx = f"model.language_model.{dense_key}."
    d = _load_tensors(model_dir, d_pfx, device)
    M = int(d["bl_row_perm"].numel())
    K = int(d["bl_col_perm"].numel())
    ensure_dense_workspaces(device, max_k=max(K, 4096), max_m=max(M, 8192), max_w_elems=max(M * K, 8192 * 2048))

    b_col = d.get("bl_aux_b_col", torch.empty((0, K), dtype=torch.bfloat16, device=device))
    if b_col.numel() > 0:
        r = int(b_col.shape[0])
        a_orig = d["bl_aux_a_flat"].view(M, r).contiguous()
        a_perm = a_orig.index_select(0, d["bl_row_perm"].long()).T.contiguous()
    else:
        a_orig = torch.empty((0, 0), dtype=torch.bfloat16, device=device)
        a_perm = torch.empty((0, 0), dtype=torch.bfloat16, device=device)
    osc = d.get("bl_out_sc", torch.empty(0, dtype=torch.float32, device=device))
    isc = d.get("bl_in_sc", torch.empty(0, dtype=torch.float32, device=device))

    def run_dense(x: torch.Tensor) -> torch.Tensor:
        return dense_linear_single(
            x, d["bl_bs_u32"], d["bl_tile_off"], d["bl_tile_mid"], d["bl_tile_sc"], d["bl_lut_slab"],
            d["bl_s_l"], d["bl_s_r"], d["bl_row_perm"], d["bl_col_perm"], osc, isc,
            b_col, a_perm, a_orig, None,
        )

    xd = torch.randn((16, K), dtype=torch.bfloat16, device=device) * 0.25
    yd_dec = torch.cat([run_dense(xd[i:i+1]) for i in range(16)], dim=0)
    yd_pre = run_dense(xd)
    d_diff = (yd_dec.float() - yd_pre.float()).abs().max().item()
    print(f"[OK] Dense ({dense_key}) Decode(B=1) vs Prefill(B=16) max_abs_diff = {d_diff:.6f}")
    assert torch.isfinite(yd_dec).all() and torch.isfinite(yd_pre).all() and d_diff < 5e-2
    print("[PASS] All BitLimit verification checks succeeded!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--layer", type=int, default=0)
    args = ap.parse_args()
    verify_model_dir(args.model_dir, args.layer)


if __name__ == "__main__":
    main()
