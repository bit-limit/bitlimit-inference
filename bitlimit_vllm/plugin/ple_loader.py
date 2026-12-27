"""Automatic base PLE n-gram table loader for slim BitLimit checkpoints.

Qwen4-35B-A3B includes a frozen 38.1 GiB host-resident PLE n-gram embedding table
(128 shards in `Qwen/Qwen4-35B-A3B`) that is never modified during BitLimit
compression and never resides in GPU VRAM. To avoid duplicating 38.1 GiB inside
each BitLimit checkpoint repository, this hook transparently resolves and streams
those 128 shards (as zero-copy mmap views compatible with both `cpu_offload` and
`disk_offload`) from either `BITLIMIT_PLE_DIR` or the Hugging Face cache of
`ple_source_repo`.
"""
from __future__ import annotations

import fcntl
import glob
import json
import os
from collections.abc import Generator
from pathlib import Path
from typing import Any

import torch

from bitlimit_vllm.format import QUANT_METHOD_NAME

_PLE_PATTERNS = [
    "model-0000[1-9]-of-00033.safetensors",
    "model-0001[0-1]-of-00033.safetensors",
]
_PLE_KEY_SUBSTR = "ngram_embedding.shard_"
_HOOK_INSTALLED = False


def _read_bitlimit_ple_config(model_dir: str) -> tuple[str | None, list[str]]:
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None, []
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return None, []
    qc = cfg.get("quantization_config") or {}
    if qc.get("quant_method") != QUANT_METHOD_NAME:
        return None, []
    ple_repo = qc.get("ple_source_repo")
    if not ple_repo:
        return None, []
    patterns = qc.get("ple_shard_patterns") or _PLE_PATTERNS
    return str(ple_repo), list(patterns)


def _checkpoint_has_ple(model_dir: str) -> bool:
    idx_path = Path(model_dir) / "model.safetensors.index.json"
    if idx_path.is_file():
        try:
            wm = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map", {})
            return any(_PLE_KEY_SUBSTR in k for k in wm)
        except Exception:
            pass
    return False


def resolve_ple_shard_files(
    ple_repo: str,
    patterns: list[str],
    download_dir: str | None = None,
) -> list[str]:
    """Return sorted local paths to the base Qwen4 PLE safetensors shards."""
    override = os.environ.get("BITLIMIT_PLE_DIR")
    if override and os.path.isdir(override):
        ple_dir = override
    else:
        from huggingface_hub import snapshot_download

        lock_dir = Path(download_dir) if download_dir else (Path.home() / ".cache" / "bitlimit")
        lock_dir.mkdir(parents=True, exist_ok=True)
        lock_path = lock_dir / ".ple_download.lock"
        with open(lock_path, "w", encoding="utf-8") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                ple_dir = snapshot_download(
                    repo_id=ple_repo,
                    allow_patterns=patterns,
                    cache_dir=download_dir,
                )
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    found: set[str] = set()
    for pat in patterns:
        found.update(glob.glob(os.path.join(ple_dir, pat)))
    files = sorted(found)
    if not files:
        raise FileNotFoundError(
            f"BitLimit could not find Qwen4 PLE shard files ({patterns}) in `{ple_dir}`. "
            f"Set BITLIMIT_PLE_DIR to a local Qwen/Qwen4-35B-A3B directory or ensure Hugging Face access."
        )
    return files


def install_ple_loader_hook() -> None:
    """Wrap vLLM's `DefaultModelLoader._get_weights_iterator` to stream base PLE shards."""
    global _HOOK_INSTALLED
    if _HOOK_INSTALLED:
        return

    from safetensors import safe_open
    from vllm.model_executor.model_loader.default_loader import DefaultModelLoader

    orig_get_iter = DefaultModelLoader._get_weights_iterator

    def _wrapped_get_weights_iterator(
        self: DefaultModelLoader, source: Any
    ) -> Generator[tuple[str, torch.Tensor], None, None]:
        # Skip PLE streaming in vision-encoder-only mode
        if getattr(self, "_encoder_only_lm_prefixes", None) is not None:
            yield from orig_get_iter(self, source)
            return

        hf_folder, _, use_safetensors, _ = self._prepare_weights(
            source.model_or_path,
            source.subfolder,
            source.revision,
            source.fall_back_to_pt,
            source.allow_patterns_overrides,
        )

        yield from orig_get_iter(self, source)

        if not use_safetensors:
            return
        ple_repo, ple_patterns = _read_bitlimit_ple_config(hf_folder)
        if ple_repo is None or _checkpoint_has_ple(hf_folder):
            return

        ple_files = resolve_ple_shard_files(
            ple_repo=ple_repo,
            patterns=ple_patterns,
            download_dir=self.load_config.download_dir,
        )
        prefix = getattr(source, "prefix", "") or ""
        for st_file in ple_files:
            with safe_open(st_file, framework="pt") as f:
                for name in f.keys():
                    if _PLE_KEY_SUBSTR in name:
                        yield (prefix + name, f.get_tensor(name))

    DefaultModelLoader._get_weights_iterator = _wrapped_get_weights_iterator  # type: ignore[method-assign]
    _HOOK_INSTALLED = True
