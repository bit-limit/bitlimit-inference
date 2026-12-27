"""BitLimit out-of-tree quantization plugin for vLLM.

Automatically discovered by vLLM via the `vllm.general_plugins` entry point.
"""
from __future__ import annotations

__version__ = "0.1.0"


def register() -> None:
    """Register the `bitlimit` quantization backend and base PLE table loader hook."""
    from bitlimit_vllm.kernels.ops import ensure_cuda_tooling_on_path
    from bitlimit_vllm.plugin.ple_loader import install_ple_loader_hook
    from bitlimit_vllm.plugin.quant_config import register_bitlimit_quantization

    ensure_cuda_tooling_on_path()
    register_bitlimit_quantization()
    install_ple_loader_hook()
