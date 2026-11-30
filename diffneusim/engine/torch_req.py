"""The torch the CUDA extensions build against (the engine's two and diffneusim-experiments's fused reward node).

They compile as C++17. torch 2.11 accepts that; torch 2.15's headers stop with "C++20 or later compatible compiler is required" (the
release's fresh-install check). The tested build is torch 2.11.0+cu128; torch 2.12 to 2.14 were not tested. PyPI's own torch is
built for CUDA 13, so the install line takes torch from PyTorch's cu128 index. The CPU-only paths (the CPU engine, the G1 transfer check)
build no torch extension and are not held to this.
"""
import torch

INSTALL = "pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128"


def check():
    """stop before a CUDA extension build with a torch it does not compile against, naming the install line"""
    v = torch.__version__
    assert v.startswith("2.11."), (f"torch {v}: the CUDA extensions build as C++17 against torch 2.11 (tested: 2.11.0+cu128; newer torch "
                                   f"headers need C++20). Install it first: {INSTALL}")
