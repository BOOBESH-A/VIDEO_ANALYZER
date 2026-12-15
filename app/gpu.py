"""GPU / VRAM lifecycle helpers for 16 GB T4 compatibility."""
from __future__ import annotations

import gc
from typing import Any


def has_cuda() -> bool:
    """Return True if PyTorch detects an active CUDA GPU."""
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def is_oom_error(exc: BaseException) -> bool:
    """Return True if an exception indicates GPU/host out-of-memory."""
    msg = str(exc).lower()
    return any(
        tok in msg
        for tok in (
            "out of memory",
            "cuda error: out of memory",
            "cublas",
            "cudnn",
            "insufficient memory",
        )
    )


def release_gpu_memory(*objs: Any) -> None:
    """Delete passed references, run GC, and flush PyTorch CUDA cache if present."""
    for obj in objs:
        del obj
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
    except Exception:
        pass
