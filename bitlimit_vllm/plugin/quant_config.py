"""vLLM `QuantizationConfig` registration for BitLimit."""
from __future__ import annotations

from typing import Any

import torch
from torch import nn

from vllm.model_executor.layers.fused_moe.routed_experts import RoutedExperts
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import (
    QUANTIZATION_METHODS,
    register_quantization_config,
)
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)

from bitlimit_vllm.format import QUANT_METHOD_NAME
from bitlimit_vllm.plugin.dense_method import (
    BitLimitDenseLinearMethod,
    build_dense_sublayer_specs,
)
from bitlimit_vllm.plugin.moe_method import BitLimitMoEMethod

_FUSED_PROJECTION_SPECS: dict[str, list[tuple[str, Any]]] = {
    "gate_up_proj": [("gate_proj", 0), ("up_proj", 1)],
    "qkv_proj": [("q_proj", "q"), ("k_proj", "k"), ("v_proj", "v")],
    "in_proj_qkvz": [("in_proj_qkv", (0, 1, 2)), ("in_proj_z", 3)],
    "in_proj_ba": [("in_proj_b", 0), ("in_proj_a", 1)],
}


def _canonicalize_prefix(prefix: str) -> str:
    parts = [p for p in prefix.split(".") if p]
    while parts and parts[0] in {"model", "language_model"}:
        parts.pop(0)
    return ".".join(parts)


class BitLimitQuantConfig(QuantizationConfig):
    """Out-of-tree vLLM quantization config for BitLimit compressed models."""

    def __init__(
        self,
        expert_manifest: dict[str, dict[str, Any]],
        dense_manifest: dict[str, dict[str, Any]] | None = None,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.expert_manifest = expert_manifest
        self.dense_manifest = dense_manifest or {}
        self.extra_config = extra_config or {}

        self._canon_expert_manifest: dict[str, dict[str, Any]] = {
            _canonicalize_prefix(k): v for k, v in self.expert_manifest.items()
        }
        self._canon_dense: dict[str, dict[str, Any]] = {
            _canonicalize_prefix(k): v for k, v in self.dense_manifest.items()
        }

    def get_name(self) -> str:
        return QUANT_METHOD_NAME

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> BitLimitQuantConfig:
        manifest = cls.get_from_keys(config, ["expert_manifest"])
        dense = cls.get_from_keys_or(config, ["dense_manifest"], None)
        return cls(
            expert_manifest=manifest,
            dense_manifest=dense,
            extra_config=config,
        )

    def _resolve_dense(self, prefix: str) -> list[tuple[str, Any, dict[str, Any]]] | None:
        if not self._canon_dense:
            return None
        canon = _canonicalize_prefix(prefix)
        if canon in self._canon_dense:
            return [(canon, None, self._canon_dense[canon])]
        parent, leaf = canon.rsplit(".", 1) if "." in canon else ("", canon)
        fused_components = _FUSED_PROJECTION_SPECS.get(leaf)
        if fused_components is not None:
            resolved: list[tuple[str, Any, dict[str, Any]]] = []
            for comp_leaf, shard_id in fused_components:
                comp_canon = f"{parent}.{comp_leaf}" if parent else comp_leaf
                if comp_canon not in self._canon_dense:
                    return None
                resolved.append((comp_canon, shard_id, self._canon_dense[comp_canon]))
            return resolved
        return None

    def get_quant_method(
        self,
        layer: nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        if isinstance(layer, RoutedExperts):
            canon = _canonicalize_prefix(prefix)
            spec = self._canon_expert_manifest.get(canon)
            if spec is not None:
                return BitLimitMoEMethod(moe=layer.moe_config, layer_spec=spec)
            return None

        if isinstance(layer, LinearBase):
            dense_sub = self._resolve_dense(prefix)
            if dense_sub is not None:
                return BitLimitDenseLinearMethod(sublayers=build_dense_sublayer_specs(dense_sub))
            return UnquantizedLinearMethod()

        return None


_REGISTERED = False


def register_bitlimit_quantization() -> None:
    global _REGISTERED
    if _REGISTERED or QUANT_METHOD_NAME in QUANTIZATION_METHODS:
        _REGISTERED = True
        return
    register_quantization_config(QUANT_METHOD_NAME)(BitLimitQuantConfig)
    _REGISTERED = True
