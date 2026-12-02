# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""柔光镜（spektrafilm.model.diffusion.apply_diffusion_filter_um）的 GPU 版。

原版：E_out = (1 − p)·E + p·(K * E)。K 是每个通道一份的点扩散函数（若干个二维指数核之和，按通道归一化），
截断半径 r = ceil(max(8·λ_max, 5)) 像素（不超过短边的一半），图像先按 reflect 方式四周补 r，
再用 scipy 的 fftconvolve(mode="same") 卷积，最后裁掉补的边。

这里：
  · 点扩散函数直接调原版的 diffusion_filter_psf 生成（同一份 float64 数据，转 float32），p、r 的算法照搬；
  · 卷积用 GPU 上的二维实数 FFT（循环卷积）。可以证明：对补边后的图做尺寸 ≥ (H+2r)×(W+2r) 的循环卷积，
    裁出的中间 H×W 和原版线性卷积的结果完全相同（环绕只落在被裁掉的边上），所以不需要再额外补零；
  · FFT 尺寸取不小于补边尺寸、只含 2/3/5/7 因子的长度（快）。
精度：float32 FFT，和原版 float64 的相对差约 1e-6（测试检查）。60MP、CineBloom（最大的一种）每个通道约 0.8 GB 显存。
"""
from __future__ import annotations

import math

import numpy as np

from . import xp as mx


def _good_size(n: int) -> int:
    """≥ n 且只含 2、3、5、7 因子的最小整数（FFT 快）。"""
    best = 1 << (n - 1).bit_length()
    p7 = 1
    while p7 < best:
        p5 = p7
        while p5 < best:
            p3 = p5
            while p3 < best:
                p2 = p3
                while p2 < n:
                    p2 *= 2
                best = min(best, p2)
                p3 *= 3
            p5 *= 5
        p7 *= 7
    return best


def plan(diffusion_filter, pixel_size_um: float, shape_hw: tuple[int, int]):
    """原版里的标量部分：(p_s, 半径 r, 每通道点扩散函数 (2r+1, 2r+1, 3) float64)；不需要做时返回 None。"""
    from spektrafilm.model import diffusion as D
    if not diffusion_filter.active or diffusion_filter.strength <= 0 or diffusion_filter.spatial_scale <= 0:
        return None
    family = diffusion_filter.filter_family
    if family not in D._DIFFUSION_FILTER_SHAPES:
        raise ValueError(f"未知的柔光镜类型：{family!r}")
    p_s = D._strength_to_scatter(diffusion_filter.strength, family)
    if p_s <= 0:
        return None
    overrides = D._overrides_from_params(diffusion_filter)
    lam = D._bloom_max_lambda_um(family, overrides) * diffusion_filter.spatial_scale / pixel_size_um
    radius = int(np.ceil(max(8.0 * lam, 5.0)))
    radius = min(radius, max(min(shape_hw) // 2 - 1, 1))
    psf = D.diffusion_filter_psf((2 * radius + 1, 2 * radius + 1), family=family,
                                 spatial_scale=diffusion_filter.spatial_scale, pixel_size_um=pixel_size_um,
                                 halo_warmth=float(getattr(diffusion_filter, "halo_warmth", 0.0)), overrides=overrides)
    return p_s, radius, psf


def _reflect_index(n: int, r: int) -> np.ndarray:
    """numpy.pad(mode="reflect") 的下标：两端各补 r 个，镜像但不重复边上那一个。"""
    i = np.arange(-r, n + r)
    period = 2 * (n - 1) if n > 1 else 1
    i = np.mod(i, period)
    return np.where(i >= n, period - i, i).astype(np.int32)


def apply(x: mx.array, diffusion_filter, pixel_size_um: float) -> mx.array:
    """x：平面布局 (3, H, W) float32。返回同形状。"""
    H, W = int(x.shape[1]), int(x.shape[2])
    pl = plan(diffusion_filter, pixel_size_um, (H, W))
    if pl is None:
        return x
    p_s, r, psf = pl
    Hp, Wp = H + 2 * r, W + 2 * r
    NH, NW = _good_size(Hp), _good_size(Wp)
    ry, rx = mx.array(_reflect_index(H, r)), mx.array(_reflect_index(W, r))
    K = 2 * r + 1
    out = []
    for c in range(3):
        xp = mx.take(mx.take(x[c], ry, axis=0), rx, axis=1)                    # (Hp, Wp) 反射补边
        k = np.zeros((NH, NW), dtype=np.float32)
        k[:K, :K] = psf[..., c]
        k = np.roll(k, (-r, -r), axis=(0, 1))                                   # 核的中心挪到 (0, 0)
        fx = mx.fft.rfft2(xp, s=(NH, NW))
        fk = mx.fft.rfft2(mx.array(k))
        y = mx.fft.irfft2(fx * fk, s=(NH, NW))[r:r + H, r:r + W]
        y = (1.0 - p_s) * x[c] + p_s * y
        mx.eval(y)
        out.append(y)
        del xp, fx, fk
    return mx.stack(out)


def halo_px(diffusion_filter, pixel_size_um: float, shape_hw: tuple[int, int]) -> int:
    pl = plan(diffusion_filter, pixel_size_um, shape_hw)
    return 0 if pl is None else int(pl[1])


assert _good_size(1) == 1 and _good_size(11) == 12 and math.gcd(_good_size(1000003), 11) == 1
