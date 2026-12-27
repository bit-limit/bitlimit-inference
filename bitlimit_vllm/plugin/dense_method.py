"""vLLM `LinearMethodBase` implementation for BitLimit compressed dense layers."""
from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.model_executor.layers.linear import LinearMethodBase
from vllm.model_executor.utils import set_weight_attrs

from bitlimit_vllm.format import LEGACY_LUT_ELEM, TOTAL_LUT_ELEM
from bitlimit_vllm.kernels.ops import (
    dense_linear_single,
    ensure_dense_workspaces,
    load_cuda_extension,
)


@dataclass(frozen=True)
class DenseSubLayerSpec:
    canonical_name: str
    shard_id: Any
    out_features: int
    in_features: int
    num_bs_u32: int
    num_tiles: int
    aux_rank: int
    has_out_sc: bool
    has_in_sc: bool
    sub_idx: int = 0
    out_offset: int = 0
    bs_offset: int = 0
    tile_offset: int = 0
    aux_offset: int = 0


def build_dense_sublayer_specs(
    raw_specs: list[tuple[str, Any, dict[str, Any]]],
) -> list[DenseSubLayerSpec]:
    out_off = bs_off = tile_off = aux_off = 0
    specs: list[DenseSubLayerSpec] = []
    for idx, (cname, shard_id, m) in enumerate(raw_specs):
        out_f = int(m["out_features"])
        in_f = int(m["in_features"])
        n_tiles = (out_f // 32) * (in_f // 512)
        n_bs = int(m["num_bs_u32"])
        r = int(m.get("aux_rank", m.get("lr_rank", 0)))
        spec = DenseSubLayerSpec(
            canonical_name=cname,
            shard_id=shard_id,
            out_features=out_f,
            in_features=in_f,
            num_bs_u32=n_bs,
            num_tiles=n_tiles,
            aux_rank=r,
            has_out_sc=bool(m.get("has_out_sc", True)),
            has_in_sc=bool(m.get("has_in_sc", True)),
            sub_idx=idx,
            out_offset=out_off,
            bs_offset=bs_off,
            tile_offset=tile_off,
            aux_offset=aux_off,
        )
        specs.append(spec)
        out_off += out_f
        bs_off += n_bs
        tile_off += n_tiles
        aux_off += r
    return specs


def _block_h512_inverse(w_rot: torch.Tensor, s_r: torch.Tensor, col_perm: torch.Tensor) -> torch.Tensor:
    M, K = w_rot.shape
    x = w_rot.float().view(M, K // 512, 512)
    h = 1
    while h < 512:
        x = x.view(M, K // 512, 512 // (2 * h), 2, h)
        a, b = x[..., 0, :], x[..., 1, :]
        x = torch.stack((a + b, a - b), dim=-2).reshape(M, K // 512, 512)
        h <<= 1
    x = x.reshape(M, K) * (512.0 ** -0.5) * s_r.float().unsqueeze(0)
    out = torch.empty_like(x)
    out.index_copy_(1, col_perm.long(), x)
    return out


class BitLimitDenseLinearMethod(LinearMethodBase):
    """BitLimit compressed dense linear method (TP=1 native compressed, TP>1 auto-sharded)."""

    def __init__(self, sublayers: list[DenseSubLayerSpec]) -> None:
        self.sublayers = sublayers
        self._shard_map: dict[Any, DenseSubLayerSpec] = {s.shard_id: s for s in sublayers}

    def _resolve_sublayer(
        self, loaded_weight: torch.Tensor, loaded_shard_id: Any = None
    ) -> DenseSubLayerSpec:
        if len(self.sublayers) == 1:
            return self.sublayers[0]
        sid = loaded_shard_id if loaded_shard_id is not None else getattr(loaded_weight, "shard_id", None)
        if sid in self._shard_map:
            return self._shard_map[sid]
        raise KeyError(
            f"Unexpected shard_id={sid!r} for BitLimit fused dense layer; expected {list(self._shard_map.keys())}"
        )

    def _make_1d_loader(self, offset_attr: str, length_attr: str, *, fixed_len: int | None = None):
        def _load(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            spec = self._resolve_sublayer(loaded_weight, loaded_shard_id)
            if fixed_len is not None:
                off = spec.sub_idx * fixed_len
                length = fixed_len
            else:
                off = getattr(spec, offset_attr)
                length = getattr(spec, length_attr)
            if length == 0 or loaded_weight.numel() == 0:
                return
            src = loaded_weight.reshape(-1).to(device=param.device, dtype=param.dtype)
            param.data[off : off + length].copy_(src)

        return _load

    def _make_lut_slab_loader(self):
        def _load(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            spec = self._resolve_sublayer(loaded_weight, loaded_shard_id)
            off = spec.sub_idx * TOTAL_LUT_ELEM
            src = loaded_weight.reshape(-1).to(device=param.device, dtype=param.dtype)
            n = src.numel()
            if n == TOTAL_LUT_ELEM:
                param.data[off : off + TOTAL_LUT_ELEM].copy_(src)
            elif n == LEGACY_LUT_ELEM:
                param.data[off : off + TOTAL_LUT_ELEM].zero_()
                param.data[off : off + LEGACY_LUT_ELEM].copy_(src)
            else:
                raise ValueError(
                    f"BitLimit dense LUT size mismatch for {spec.canonical_name}: got {n}, expected {TOTAL_LUT_ELEM}"
                )

        return _load

    def _make_aux_loader(self, kind: str):
        def _load(param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: Any = None) -> None:
            spec = self._resolve_sublayer(loaded_weight, loaded_shard_id)
            if spec.aux_rank <= 0 or loaded_weight.numel() == 0:
                return
            src = loaded_weight.to(device=param.device, dtype=param.dtype)
            if kind == "b_col":
                param.data[spec.aux_offset : spec.aux_offset + spec.aux_rank].copy_(src)
            elif kind == "a_orig":
                flat_off = sum(s.out_features * s.aux_rank for s in self.sublayers[: spec.sub_idx])
                n_el = spec.out_features * spec.aux_rank
                param.data[flat_off : flat_off + n_el].copy_(src.reshape(-1))

        return _load

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs: Any,
    ) -> None:
        total_out = sum(s.out_features for s in self.sublayers)
        n_subs = len(self.sublayers)
        total_bs = max(sum(s.num_bs_u32 for s in self.sublayers), 1)
        total_tiles = sum(s.num_tiles for s in self.sublayers)
        total_aux_r = sum(s.aux_rank for s in self.sublayers)
        total_aux_a_el = sum(s.out_features * s.aux_rank for s in self.sublayers)

        is_tp_sharded = (input_size_per_partition != input_size) or (sum(output_partition_sizes) != total_out)
        has_any_out_sc = any(s.has_out_sc for s in self.sublayers)
        has_any_in_sc = any(s.has_in_sc for s in self.sublayers)

        specs: list[tuple[str, tuple[int, ...], torch.dtype, Any]] = [
            ("bl_bs_u32", (total_bs,), torch.int32, self._make_1d_loader("bs_offset", "num_bs_u32")),
            ("bl_tile_off", (total_tiles,), torch.int32, self._make_1d_loader("tile_offset", "num_tiles")),
            ("bl_tile_mid", (total_tiles,), torch.uint8, self._make_1d_loader("tile_offset", "num_tiles")),
            ("bl_tile_sc", (total_tiles,), torch.float16, self._make_1d_loader("tile_offset", "num_tiles")),
            ("bl_lut_slab", (n_subs * TOTAL_LUT_ELEM,), torch.float16, self._make_lut_slab_loader()),
            ("bl_s_l", (total_out,), torch.float32, self._make_1d_loader("out_offset", "out_features")),
            ("bl_s_r", (n_subs * input_size,), torch.float32, self._make_1d_loader("", "", fixed_len=input_size)),
            ("bl_row_perm", (total_out,), torch.int32, self._make_1d_loader("out_offset", "out_features")),
            ("bl_col_perm", (n_subs * input_size,), torch.int32, self._make_1d_loader("", "", fixed_len=input_size)),
        ]
        if has_any_out_sc:
            specs.append(("bl_out_sc", (total_out,), torch.float32, self._make_1d_loader("out_offset", "out_features")))
        if has_any_in_sc:
            specs.append(("bl_in_sc", (n_subs * input_size,), torch.float32, self._make_1d_loader("", "", fixed_len=input_size)))
        if total_aux_r > 0:
            specs.append(("bl_aux_b_col", (total_aux_r, input_size), torch.bfloat16, self._make_aux_loader("b_col")))
            specs.append(("bl_aux_a_flat", (total_aux_a_el,), torch.bfloat16, self._make_aux_loader("a_orig")))

        for name, shape, dtype, loader in specs:
            init_t = torch.ones(shape, dtype=dtype) if name in ("bl_out_sc", "bl_in_sc") else torch.zeros(shape, dtype=dtype)
            param = nn.Parameter(init_t, requires_grad=False)
            set_weight_attrs(param, {"weight_loader": loader})
            layer.register_parameter(name, param)

        layer._bl_sublayers = self.sublayers
        layer._bl_in_features = input_size
        layer._bl_in_part = input_size_per_partition
        layer._bl_out_parts = list(output_partition_sizes)
        layer._bl_is_tp_sharded = is_tp_sharded
        layer._bl_tp_weight = None

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        subs: list[DenseSubLayerSpec] = layer._bl_sublayers
        K = int(layer._bl_in_features)
        dev = layer.bl_bs_u32.device

        ext = load_cuda_extension() if dev.type == "cuda" else None

        dense_mode = os.environ.get("BITLIMIT_DENSE_MODE", "bf16").strip().lower()
        need_materialize = layer._bl_is_tp_sharded or (dense_mode != "compressed")

        sub_views: list[dict[str, torch.Tensor]] = []
        a_flat_off = 0
        max_m = 0
        for s in subs:
            M = s.out_features
            max_m = max(max_m, M)
            bs = layer.bl_bs_u32.data[s.bs_offset : s.bs_offset + s.num_bs_u32].contiguous()
            off = layer.bl_tile_off.data[s.tile_offset : s.tile_offset + s.num_tiles].contiguous()
            mid = layer.bl_tile_mid.data[s.tile_offset : s.tile_offset + s.num_tiles].contiguous()
            ts = layer.bl_tile_sc.data[s.tile_offset : s.tile_offset + s.num_tiles].contiguous()
            lut = layer.bl_lut_slab.data[s.sub_idx * TOTAL_LUT_ELEM : (s.sub_idx + 1) * TOTAL_LUT_ELEM].contiguous()
            s_l = layer.bl_s_l.data[s.out_offset : s.out_offset + M].contiguous()
            s_r = layer.bl_s_r.data[s.sub_idx * K : (s.sub_idx + 1) * K].contiguous()
            rp = layer.bl_row_perm.data[s.out_offset : s.out_offset + M].contiguous()
            cp = layer.bl_col_perm.data[s.sub_idx * K : (s.sub_idx + 1) * K].contiguous()
            osc = layer.bl_out_sc.data[s.out_offset : s.out_offset + M].contiguous() if s.has_out_sc else torch.empty(0, dtype=torch.float32, device=dev)
            isc = layer.bl_in_sc.data[s.sub_idx * K : (s.sub_idx + 1) * K].contiguous() if s.has_in_sc else torch.empty(0, dtype=torch.float32, device=dev)
            if s.aux_rank > 0:
                b_col = layer.bl_aux_b_col.data[s.aux_offset : s.aux_offset + s.aux_rank].contiguous()
                n_el = M * s.aux_rank
                a_orig = layer.bl_aux_a_flat.data[a_flat_off : a_flat_off + n_el].view(M, s.aux_rank).contiguous()
                a_perm = torch.empty((0, 0), dtype=torch.bfloat16, device=dev) if need_materialize else a_orig.index_select(0, rp.long()).T.contiguous()
                a_flat_off += n_el
            else:
                b_col = torch.empty((0, K), dtype=torch.bfloat16, device=dev)
                a_orig = torch.empty((0, 0), dtype=torch.bfloat16, device=dev)
                a_perm = torch.empty((0, 0), dtype=torch.bfloat16, device=dev)

            sub_views.append({
                "bs": bs, "off": off, "mid": mid, "ts": ts, "lut": lut,
                "s_l": s_l, "s_r": s_r, "rp": rp, "cp": cp, "osc": osc, "isc": isc,
                "b_col": b_col, "a_perm": a_perm, "a_orig": a_orig,
            })

        if not need_materialize:
            layer._bl_sub_views = sub_views
            if dev.type == "cuda":
                ensure_dense_workspaces(
                    dev, max_k=max(K, 4096), max_m=max(max_m, 8192), max_w_elems=max(max_m * K, 8192 * 2048)
                )
            return

        assert ext is not None
        tp_rank = int(getattr(layer, "tp_rank", 0))
        tp_size = int(getattr(layer, "tp_size", 1))
        sharded_parts: list[torch.Tensor] = []
        for s, v in zip(subs, sub_views):
            M = s.out_features
            w_rot = torch.empty((M, K), dtype=torch.bfloat16, device=dev)
            ext.launch_dense_dequant_bf16(
                v["bs"], v["off"], v["mid"], v["ts"], v["lut"],
                v["s_l"], v["osc"] if v["osc"].numel() > 0 else None, v["rp"], w_rot, M, K,
            )
            w_full = _block_h512_inverse(w_rot, v["s_r"], v["cp"])
            del w_rot
            if v["isc"].numel() > 0:
                w_full.mul_(v["isc"].unsqueeze(0))
            if s.aux_rank > 0:
                w_full.addmm_(v["a_orig"].float(), v["b_col"].float())
            w_bf16 = w_full.to(torch.bfloat16)
            del w_full
            if not layer._bl_is_tp_sharded:
                w_slice = w_bf16.contiguous()
            elif layer._bl_in_part != K:
                k_part = layer._bl_in_part
                w_slice = w_bf16[:, tp_rank * k_part : (tp_rank + 1) * k_part].contiguous()
            elif isinstance(s.shard_id, tuple):
                cur = 0
                sub_slices: list[torch.Tensor] = []
                for sid in s.shard_id:
                    p_sz = int(layer._bl_out_parts[int(sid)])
                    full_sz = p_sz * tp_size
                    sub_slices.append(w_bf16[cur + tp_rank * p_sz : cur + (tp_rank + 1) * p_sz, :])
                    cur += full_sz
                w_slice = torch.cat(sub_slices, dim=0).contiguous()
            elif s.shard_id in ("q", "k", "v"):
                if s.shard_id == "q":
                    p_sz = int(layer._bl_out_parts[0])
                    w_slice = w_bf16[tp_rank * p_sz : (tp_rank + 1) * p_sz, :].contiguous()
                else:
                    kv_rep = int(getattr(layer, "num_kv_head_replicas", 1))
                    kv_rank = tp_rank // kv_rep
                    p_sz = int(layer._bl_out_parts[1 if s.shard_id == "k" else 2])
                    w_slice = w_bf16[kv_rank * p_sz : (kv_rank + 1) * p_sz, :].contiguous()
            else:
                m_part = M // tp_size
                w_slice = w_bf16[tp_rank * m_part : (tp_rank + 1) * m_part, :].contiguous()
            del w_bf16
            sharded_parts.append(w_slice)

        w_tp = sharded_parts[0] if len(sharded_parts) == 1 else torch.cat(sharded_parts, dim=0).contiguous()
        del sharded_parts, sub_views
        layer._bl_tp_weight = nn.Parameter(w_tp, requires_grad=False)
        layer._bl_sub_views = []
        for pname in (
            "bl_bs_u32", "bl_tile_off", "bl_tile_mid", "bl_tile_sc", "bl_lut_slab",
            "bl_s_l", "bl_s_r", "bl_row_perm", "bl_col_perm", "bl_out_sc", "bl_in_sc",
            "bl_aux_b_col", "bl_aux_a_flat",
        ):
            if hasattr(layer, pname):
                setattr(layer, pname, None)

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if layer._bl_tp_weight is not None:
            return F.linear(x, layer._bl_tp_weight, bias)

        views: list[dict[str, torch.Tensor]] = layer._bl_sub_views
        subs: list[DenseSubLayerSpec] = layer._bl_sublayers
        if len(views) == 1:
            v = views[0]
            return dense_linear_single(
                x, v["bs"], v["off"], v["mid"], v["ts"], v["lut"],
                v["s_l"], v["s_r"], v["rp"], v["cp"], v["osc"], v["isc"],
                v["b_col"], v["a_perm"], v["a_orig"], bias,
            )

        outs: list[torch.Tensor] = []
        for s, v in zip(subs, views):
            b_sub = bias[s.out_offset : s.out_offset + s.out_features] if bias is not None else None
            outs.append(
                dense_linear_single(
                    x, v["bs"], v["off"], v["mid"], v["ts"], v["lut"],
                    v["s_l"], v["s_r"], v["rp"], v["cp"], v["osc"], v["isc"],
                    v["b_col"], v["a_perm"], v["a_orig"], b_sub,
                )
            )
        return torch.cat(outs, dim=-1)
