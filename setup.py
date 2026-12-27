"""Build configuration for `bitlimit-vllm`.

By default (`pip install .`), the package installs as Python + CUDA sources and
compiles the lightweight 2-file extension automatically on first launch (~6s,
content-hashed and cached under `~/.cache/bitlimit_vllm_ext/`).

To precompile the CUDA extension ahead-of-time for 0-second startup:
    BITLIMIT_BUILD_EXT=1 pip install --no-build-isolation .
"""
from __future__ import annotations

import os
from pathlib import Path
from setuptools import setup

ext_modules = []
cmdclass = {}

if os.environ.get("BITLIMIT_BUILD_EXT", "0") == "1":
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    csrc = Path("bitlimit_vllm/kernels/csrc")
    ext_modules = [
        CUDAExtension(
            name="bitlimit_vllm._C",
            sources=[
                str(csrc / "bitlimit_kernels.cu"),
                str(csrc / "bitlimit_bindings.cpp"),
            ],
            include_dirs=[str(csrc.resolve())],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20"],
                "nvcc": [
                    "-O3",
                    "--use_fast_math",
                    "-std=c++20",
                    "-DCCCL_DISABLE_CTK_COMPATIBILITY_CHECK",
                ],
            },
        )
    ]
    cmdclass = {"build_ext": BuildExtension.with_options(use_ninja=True)}

setup(ext_modules=ext_modules, cmdclass=cmdclass)
