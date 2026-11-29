# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""模糊核和有效半径（只用 numpy，不依赖 MLX，CPU 后备也要用）。数值和 spektrafilm.utils.fast_gaussian_filter 一致。"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

SMALL_SIGMA_MAX = 3.0                         # σ ≥ 3 时原版用 IIR


@lru_cache(maxsize=256)
def _fir_kernel(sigma: float, truncate: float) -> tuple[tuple[float, ...], int]:
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return tuple(k.tolist()), radius


def yvv_coeffs(sigma: float) -> tuple[float, float, float, float]:
    if sigma >= 2.5:
        q = 0.98711 * sigma - 0.96330
    else:
        q = 3.97156 - 4.14554 * np.sqrt(1.0 - 0.26891 * sigma)
    q2, q3 = q * q, q * q * q
    b0 = 1.57825 + 2.44413 * q + 1.4281 * q2 + 0.422205 * q3
    b1 = 2.44413 * q + 2.85619 * q2 + 1.26661 * q3
    b2 = -(1.4281 * q2 + 1.26661 * q3)
    b3 = 0.422205 * q3
    B = 1.0 - (b1 + b2 + b3) / b0
    return B, b1 / b0, b2 / b0, b3 / b0


_EXP_FITS = {2: ((0.6235, 0.9401), (0.3765, 2.5177)),
             3: ((0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684))}



@lru_cache(maxsize=512)
def support_radius(sigma: float, truncate: float = 3.0, tol: float = 1e-7) -> int:
    """模糊的有效半径（分条时的重叠宽度）：FIR 就是核半径；IIR 取前向＋后向冲激响应尾部 < tol 的位置。"""
    if sigma <= 0:
        return 0
    if sigma < SMALL_SIGMA_MAX:
        return _fir_kernel(float(sigma), float(truncate))[1]
    B, b1, b2, b3 = yvv_coeffs(sigma)
    n = int(40 * sigma) + 64
    x = np.zeros(2 * n + 1)
    x[n] = 1.0
    y = np.zeros_like(x)
    w1 = w2 = w3 = 0.0
    for i in range(x.size):
        w = B * x[i] + b1 * w1 + b2 * w2 + b3 * w3
        y[i] = w
        w3, w2, w1 = w2, w1, w
    z = np.zeros_like(y)
    w1 = w2 = w3 = 0.0
    for i in range(y.size - 1, -1, -1):
        w = B * y[i] + b1 * w1 + b2 * w2 + b3 * w3
        z[i] = w
        w3, w2, w1 = w2, w1, w
    tail = np.cumsum(np.abs(z[::-1]))[::-1]     # tail[i] = Σ_{k≥i} |z|
    r = np.nonzero(tail[n:] < tol)[0]
    return int(r[0]) if r.size else n
