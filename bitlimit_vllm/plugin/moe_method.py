"""vLLM `FusedMoEMethodBase` implementation for BitLimit compressed MoE layers."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEQuantConfig
from vllm.model_executor.layers.fused_moe.fused_moe_method_base import FusedMoEMethodBase
from vllm.model_executor.utils import set_weight_attrs

from bitlimit_vllm.format import (
    ID_TO_U32_WORDS,
    LEGACY_LUT_ELEM,
    TOTAL_LUT_ELEM,
    ZERO_MODE_ID,
)
from bitlimit_vllm.kernels.ops import (
    ensure_moe_workspaces,
    load_cuda_extension,
    routed_moe_forward,
)

if TYPE_CHECKING:
    from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExperts


def _make_single_slice_loader():
    def _load(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str = "",
        shard_id: Any = None,
        expert_id: int = 0,
        return_success: bool = False,
    ) -> bool | None:
        if expert_id != 0:
            return True if return_success else None
        src = loaded_weight.reshape(-1).to(device=param.device, dtype=param.dtype)
        if src.numel() != param.numel():
            raise ValueError(
                f"BitLimit MoE size mismatch for {weight_name}: got {src.numel()}, expected {param.numel()}"
            )
        param.data.copy_(src.view_as(param.data))
        return True if return_success else None

    return _load


def _make_lut_slab_loader():
    def _load(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str = "",
        shard_id: Any = None,
        expert_id: int = 0,
        return_success: bool = False,
    ) -> bool | None:
        if expert_id != 0:
            return True if return_success else None
        src = loaded_weight.reshape(-1).to(device=param.device, dtype=param.dtype)
        n = src.numel()
        if n == param.numel():
            param.data.copy_(src.view_as(param.data))
        elif n == LEGACY_LUT_ELEM and param.numel() == TOTAL_LUT_ELEM:
            param.data.zero_()
            param.data[:LEGACY_LUT_ELEM].copy_(src)
        else:
            raise ValueError(
                f"BitLimit MoE LUT size mismatch for {weight_name}: got {n}, expected {param.numel()}"
            )
        return True if return_success else None

    return _load


def _make_per_expert_tile_loader(elems_per_exp: int):
    def _load(
        param: nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str = "",
        shard_id: Any = None,
        expert_id: int = 0,
        return_success: bool = False,
    ) -> bool | None:
        src = loaded_weight.reshape(-1).to(device=param.device, dtype=param.dtype)
        off = int(expert_id) * elems_per_exp
        if off + elems_per_exp <= param.numel():
            param.data[off : off + elems_per_exp].copy_(src)
        return True if return_success else None

    return _load


def _compact_expert_bank_for_local_rank(
    bs_u32: torch.Tensor,
    tile_off: torch.Tensor,
    tile_mid: torch.Tensor,
    tile_sc: torch.Tensor,
    u_out: torch.Tensor | None,
    global_e_indices: list[int],
    tiles_per_exp: int,
    m_exp: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Compact global expert tensors down to only the local rank's experts for TP/EP."""
    dev = bs_u32.device
    bs_cpu = bs_u32.detach().cpu()
    off_cpu = tile_off.detach().cpu().view(-1, tiles_per_exp)
    mid_cpu = tile_mid.detach().cpu().view(-1, tiles_per_exp)
    sc_cpu = tile_sc.detach().cpu().view(-1, tiles_per_exp)

    n_loc = len(global_e_indices)
    new_off = torch.zeros((n_loc, tiles_per_exp), dtype=torch.int32)
    new_mid = torch.empty((n_loc, tiles_per_exp), dtype=torch.uint8)
    new_sc = torch.empty((n_loc, tiles_per_exp), dtype=torch.float16)

    chunks: list[torch.Tensor] = []
    cur = 0
    for loc_i, ge in enumerate(global_e_indices):
        new_mid[loc_i].copy_(mid_cpu[ge])
        new_sc[loc_i].copy_(sc_cpu[ge])
        for ti in range(tiles_per_exp):
            m_val = int(mid_cpu[ge, ti].item())
            if m_val == ZERO_MODE_ID:
                new_off[loc_i, ti] = 0
            else:
                n_u32 = ID_TO_U32_WORDS[m_val] * 32
                src_off = int(off_cpu[ge, ti].item())
                chunks.append(bs_cpu[src_off : src_off + n_u32])
                new_off[loc_i, ti] = cur
                cur += n_u32

    new_bs = torch.cat(chunks, dim=0).contiguous() if chunks else torch.zeros((1,), dtype=torch.int32)
    new_u_out = None
    if u_out is not None and u_out.numel() > 0:
        u_cpu = u_out.detach().cpu().view(-1, m_exp)
        idx_t = torch.tensor(global_e_indices, dtype=torch.long)
        new_u_out = u_cpu.index_select(0, idx_t).contiguous().to(dev)

    return (
        new_bs.to(dev),
        new_off.reshape(-1).contiguous().to(dev),
        new_mid.reshape(-1).contiguous().to(dev),
        new_sc.reshape(-1).contiguous().to(dev),
        new_u_out,
    )


class BitLimitMoEMethod(FusedMoEMethodBase):
    """FusedMoE quantization method running BitLimit CUDA + Triton kernels."""

    def __init__(self, moe: FusedMoEConfig, layer_spec: dict[str, Any]) -> None:
        super().__init__(moe)
        self.layer_spec = layer_spec

    @property
    def supports_eplb(self) -> bool:
        return False

    @property
    def supports_expert_substitution(self) -> bool:
        return False

    def create_weights(
        self,
        layer: "RoutedExperts",
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        tp_size = int(self.moe.tp_size)
        ep_size = int(self.moe.ep_size)
        full_inter = int(intermediate_size_per_partition) * tp_size
        global_num_experts = int(extra_weight_attrs.get("global_num_experts", self.moe.num_experts))

        if full_inter % 512 != 0 or hidden_size % 512 != 0:
            raise ValueError(
                f"BitLimitMoEMethod requires hidden_size ({hidden_size}) and full intermediate_size ({full_inter}) "
                "to be multiples of 512."
            )

        sp = self.layer_spec
        w13_m = 2 * full_inter
        gu_tiles_per_exp = (w13_m // 32) * (hidden_size // 512)
        dn_tiles_per_exp = (hidden_size // 32) * (full_inter // 512)
        gu_n_tiles = global_num_experts * gu_tiles_per_exp
        dn_n_tiles = global_num_experts * dn_tiles_per_exp
        gu_num_u32 = int(sp["gu_num_u32"])
        dn_num_u32 = int(sp["dn_num_u32"])
        has_gu_u_out = bool(sp.get("has_gu_u_out", False))
        has_dn_u_out = bool(sp.get("has_dn_u_out", False))

        single_loader = _make_single_slice_loader()
        lut_loader = _make_lut_slab_loader()
        gu_tile_loader = _make_per_expert_tile_loader(gu_tiles_per_exp)
        dn_tile_loader = _make_per_expert_tile_loader(dn_tiles_per_exp)

        def _reg(name: str, shape: tuple[int, ...], dtype: torch.dtype, loader: Any) -> None:
            p = nn.Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            set_weight_attrs(p, {"weight_loader": loader})
            layer.register_parameter(name, p)

        _reg("w2_bl_gu_bs_u32",   (gu_num_u32,),      torch.int32,   single_loader)
        _reg("w2_bl_gu_tile_off", (gu_n_tiles,),      torch.int32,   gu_tile_loader)
        _reg("w2_bl_gu_tile_mid", (gu_n_tiles,),      torch.uint8,   gu_tile_loader)
        _reg("w2_bl_gu_tile_sc",  (gu_n_tiles,),      torch.float16, gu_tile_loader)
        _reg("w2_bl_gu_lut",      (TOTAL_LUT_ELEM,),  torch.float16, lut_loader)
        _reg("w2_bl_gu_s_l",      (w13_m,),           torch.float32, single_loader)
        _reg("w2_bl_gu_s_r",      (hidden_size,),     torch.float32, single_loader)
        if has_gu_u_out:
            _reg("w2_bl_gu_u_out", (global_num_experts * w13_m,), torch.float32, _make_per_expert_tile_loader(w13_m))

        _reg("w2_bl_dn_bs_u32",   (dn_num_u32,),      torch.int32,   single_loader)
        _reg("w2_bl_dn_tile_off", (dn_n_tiles,),      torch.int32,   dn_tile_loader)
        _reg("w2_bl_dn_tile_mid", (dn_n_tiles,),      torch.uint8,   dn_tile_loader)
        _reg("w2_bl_dn_tile_sc",  (dn_n_tiles,),      torch.float16, dn_tile_loader)
        _reg("w2_bl_dn_lut",      (TOTAL_LUT_ELEM,),  torch.float16, lut_loader)
        _reg("w2_bl_dn_s_l",      (hidden_size,),     torch.float32, single_loader)
        _reg("w2_bl_dn_s_r",      (full_inter,),      torch.float32, single_loader)
        if has_dn_u_out:
            _reg("w2_bl_dn_u_out", (global_num_experts * hidden_size,), torch.float32, _make_per_expert_tile_loader(hidden_size))

        layer._bl_global_num_experts = global_num_experts
        layer._bl_local_num_experts = global_num_experts
        layer._bl_intermediate_size = full_inter
        layer._bl_hidden_size = int(hidden_size)
        layer._bl_gu_tiles_per_exp = gu_tiles_per_exp
        layer._bl_dn_tiles_per_exp = dn_tiles_per_exp
        layer._bl_has_gu_u_out = has_gu_u_out
        layer._bl_has_dn_u_out = has_dn_u_out
        layer._bl_tp_size = tp_size
        layer._bl_ep_size = ep_size
        layer._bl_expert_map = None

    def process_weights_after_loading(self, layer: "RoutedExperts") -> None:
        super().process_weights_after_loading(layer)
        dev = layer.w2_bl_gu_bs_u32.device
        global_e = int(layer._bl_global_num_experts)
        tp_size = int(self.moe.tp_size)
        tp_rank = int(self.moe.tp_rank)
        ep_size = int(self.moe.ep_size)

        local_global_ids: list[int] | None = None
        if ep_size > 1 and getattr(layer, "expert_map", None) is not None:
            emap = layer.expert_map.to(device=dev, dtype=torch.int32).contiguous()
            emap_cpu = emap.cpu().tolist()
            pairs = sorted((loc, ge) for ge, loc in enumerate(emap_cpu) if loc >= 0)
            local_global_ids = [ge for _, ge in pairs]
            layer._bl_expert_map = emap
        elif tp_size > 1:
            per_rank = (global_e + tp_size - 1) // tp_size
            e0 = tp_rank * per_rank
            e1 = min(global_e, e0 + per_rank)
            local_global_ids = list(range(e0, e1))
            emap = torch.full((global_e,), -1, dtype=torch.int32, device=dev)
            if e1 > e0:
                emap[e0:e1] = torch.arange(e1 - e0, dtype=torch.int32, device=dev)
            layer._bl_expert_map = emap
        else:
            layer._bl_expert_map = None

        if local_global_ids is not None and len(local_global_ids) < global_e:
            w13_m = 2 * int(layer._bl_intermediate_size)
            H = int(layer._bl_hidden_size)
            gu_u = getattr(layer, "w2_bl_gu_u_out", None) if layer._bl_has_gu_u_out else None
            dn_u = getattr(layer, "w2_bl_dn_u_out", None) if layer._bl_has_dn_u_out else None

            gu_bs, gu_off, gu_mid, gu_sc, new_gu_u = _compact_expert_bank_for_local_rank(
                layer.w2_bl_gu_bs_u32.data, layer.w2_bl_gu_tile_off.data,
                layer.w2_bl_gu_tile_mid.data, layer.w2_bl_gu_tile_sc.data,
                gu_u.data if gu_u is not None else None,
                local_global_ids, layer._bl_gu_tiles_per_exp, w13_m,
            )
            dn_bs, dn_off, dn_mid, dn_sc, new_dn_u = _compact_expert_bank_for_local_rank(
                layer.w2_bl_dn_bs_u32.data, layer.w2_bl_dn_tile_off.data,
                layer.w2_bl_dn_tile_mid.data, layer.w2_bl_dn_tile_sc.data,
                dn_u.data if dn_u is not None else None,
                local_global_ids, layer._bl_dn_tiles_per_exp, H,
            )
            layer.w2_bl_gu_bs_u32 = nn.Parameter(gu_bs, requires_grad=False)
            layer.w2_bl_gu_tile_off = nn.Parameter(gu_off, requires_grad=False)
            layer.w2_bl_gu_tile_mid = nn.Parameter(gu_mid, requires_grad=False)
            layer.w2_bl_gu_tile_sc = nn.Parameter(gu_sc, requires_grad=False)
            if new_gu_u is not None:
                layer.w2_bl_gu_u_out = nn.Parameter(new_gu_u, requires_grad=False)

            layer.w2_bl_dn_bs_u32 = nn.Parameter(dn_bs, requires_grad=False)
            layer.w2_bl_dn_tile_off = nn.Parameter(dn_off, requires_grad=False)
            layer.w2_bl_dn_tile_mid = nn.Parameter(dn_mid, requires_grad=False)
            layer.w2_bl_dn_tile_sc = nn.Parameter(dn_sc, requires_grad=False)
            if new_dn_u is not None:
                layer.w2_bl_dn_u_out = nn.Parameter(new_dn_u, requires_grad=False)

            layer._bl_local_num_experts = len(local_global_ids)
        else:
            layer._bl_local_num_experts = global_e

        if dev.type == "cuda":
            load_cuda_extension()
            ensure_moe_workspaces(
                dev,
                hidden_size=int(layer._bl_hidden_size),
                intermediate_size=int(layer._bl_intermediate_size),
                local_num_experts=int(layer._bl_local_num_experts),
            )

    def get_fused_moe_quant_config(self, layer: nn.Module) -> FusedMoEQuantConfig:
        return FusedMoEQuantConfig.make()

    def apply(
        self,
        layer: "RoutedExperts",
        x: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        shared_experts: "SharedExperts | None" = None,
        shared_experts_input: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = routed_moe_forward(
            x=x,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            gu_bs_u32=layer.w2_bl_gu_bs_u32,
            gu_tile_off=layer.w2_bl_gu_tile_off,
            gu_tile_mid=layer.w2_bl_gu_tile_mid,
            gu_tile_sc=layer.w2_bl_gu_tile_sc,
            gu_lut=layer.w2_bl_gu_lut,
            gu_s_l=layer.w2_bl_gu_s_l,
            gu_s_r=layer.w2_bl_gu_s_r,
            dn_bs_u32=layer.w2_bl_dn_bs_u32,
            dn_tile_off=layer.w2_bl_dn_tile_off,
            dn_tile_mid=layer.w2_bl_dn_tile_mid,
            dn_tile_sc=layer.w2_bl_dn_tile_sc,
            dn_lut=layer.w2_bl_dn_lut,
            dn_s_l=layer.w2_bl_dn_s_l,
            dn_s_r=layer.w2_bl_dn_s_r,
            num_experts=layer._bl_global_num_experts,
            local_num_experts=layer._bl_local_num_experts,
            intermediate_size=layer._bl_intermediate_size,
            expert_map=layer._bl_expert_map,
            gu_u_out=getattr(layer, "w2_bl_gu_u_out", None) if layer._bl_has_gu_u_out else None,
            dn_u_out=getattr(layer, "w2_bl_dn_u_out", None) if layer._bl_has_dn_u_out else None,
        )
        if shared_experts is not None:
            sx = shared_experts_input if shared_experts_input is not None else x
            out = out + shared_experts(sx)
        return out
