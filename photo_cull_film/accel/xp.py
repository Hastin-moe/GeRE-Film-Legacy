# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""统一 GPU 数组后端适配层：在 Apple Silicon 上使用 MLX Metal，在 NVIDIA GPU（Windows / Linux）上使用 CuPy CUDA。

对外暴露与 mlx.core 一致的轻量接口（array、contiguous、eval、clear_cache、take、fft 等），并补充
`to_numpy()` 与 `is_gpu_array()` 以屏蔽 MLX（支持隐式 np.asarray）与 CuPy（要求显式 cp.asnumpy）的差异。
"""
from __future__ import annotations

import os
import sys
import numpy as np

_BACKEND: str = ""          # "metal" | "cuda" | ""
_MOD = None                 # mlx.core 或 cupy
_INIT = False


def _detect_backend():
    global _BACKEND, _MOD, _INIT
    if _INIT:
        return _BACKEND, _MOD
    _INIT = True
    force = os.environ.get("PHOTO_CULL_FILM_BACKEND", "").strip().lower()
    order = [force] if force in ("metal", "cuda") else (["metal", "cuda"] if sys.platform == "darwin" else ["cuda", "metal"])
    if force == "cpu":
        return _BACKEND, _MOD
    for cand in order:
        if cand == "metal":
            try:
                import mlx.core as mx
                if mx.metal.is_available():
                    _BACKEND, _MOD = "metal", mx
                    return _BACKEND, _MOD
            except Exception:
                pass
        elif cand == "cuda":
            try:
                import cupy as cp
                if cp.cuda.runtime.getDeviceCount() > 0:
                    _BACKEND, _MOD = "cuda", cp
                    return _BACKEND, _MOD
            except Exception:
                pass
    return _BACKEND, _MOD


def backend_name() -> str:
    return _detect_backend()[0]


def raw_module():
    return _detect_backend()[1]


def has_metal() -> bool:
    return backend_name() == "metal"


def has_cuda() -> bool:
    return backend_name() == "cuda"


def has_gpu() -> bool:
    return backend_name() in ("metal", "cuda")


def _m():
    be, m = _detect_backend()
    if m is None:
        raise RuntimeError("当前环境未检测到可用的 Metal 或 CUDA GPU 后端")
    return be, m


def is_gpu_array(x) -> bool:
    be, m = _detect_backend()
    if m is None:
        return False
    if be == "metal":
        return isinstance(x, m.array)
    return isinstance(x, m.ndarray)


def to_numpy(x, dtype=None) -> np.ndarray:
    if hasattr(x, "get") and not isinstance(x, (dict, np.ndarray)):
        a = x.get()
        return np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a)
    return np.asarray(x, dtype=dtype) if dtype is not None else np.asarray(x)


def array(a, dtype=None):
    be, m = _m()
    if dtype is not None:
        return m.array(a, dtype=dtype)
    if be == "cuda" and isinstance(a, np.ndarray):
        return m.asarray(a)
    return m.array(a)


def f32(a):
    be, m = _m()
    return m.array(np.asarray(a, dtype=np.float32), dtype=m.float32)


def contiguous(x):
    be, m = _m()
    return m.contiguous(x) if be == "metal" else m.ascontiguousarray(x)


def eval(*args):  # noqa: A001
    be, m = _detect_backend()
    if be == "metal" and m is not None:
        m.eval(*args)


def synchronize():
    be, m = _detect_backend()
    if be == "cuda" and m is not None:
        m.cuda.Stream.null.synchronize()


def clear_cache():
    be, m = _detect_backend()
    if m is None:
        return
    if be == "metal":
        fn = getattr(m, "clear_cache", None) or getattr(getattr(m, "metal", None), "clear_cache", None)
        if callable(fn):
            fn()
    elif be == "cuda":
        try:
            m.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass


def pad(x, pad_width):
    be, m = _m()
    if be == "metal":
        return m.pad(x, pad_width)
    return m.pad(x, pad_width, mode="constant")


def compile_fn(fn):
    be, m = _detect_backend()
    if be == "metal" and m is not None and hasattr(m, "compile"):
        return m.compile(fn)
    return fn


class _FftProxy:
    def rfft2(self, a, s=None):
        _, m = _m()
        return m.fft.rfft2(a, s=s)

    def irfft2(self, a, s=None):
        _, m = _m()
        return m.fft.irfft2(a, s=s)


fft = _FftProxy()


def __getattr__(name: str):
    be, m = _detect_backend()
    if m is not None and hasattr(m, name):
        return getattr(m, name)
    if name in ("float32", "int32", "uint32", "float64", "uint8", "uint16"):
        return getattr(np, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
