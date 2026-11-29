# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""颗粒（对应 spektrafilm.model.grain.apply_grain）。

和原版的关系：
  · 结构、常数、每一步的公式都照原版：子层密度插值 → 每个子层的粒子模型 → 染料云模糊 → 微结构团聚 → 减最小密度 → 颗粒模糊。
  · 随机部分：原版每个子层先抽 seeds ~ Poisson(λ)，再抽 Binom(seeds, p)。按泊松稀疏化定理，这和直接抽 Poisson(λ·p)
    的分布完全相同，这里每层只抽一次。
  · 原版的颗粒本来就不能逐像素复现：泊松/二项用 scipy 和固定种子，但只要输入概率在第 7 位有效数字上不同，
    某次抽样的接受/拒绝就可能翻转，之后整条随机数流全部错位；微结构团聚和相纸眩光用的 numba 随机数没有设种子，
    每次运行都不同。所以颗粒的验收用统计量（均值、标准差、功率谱），不比逐像素。
  · 这里的随机数只由 种子、通道、子层、全图坐标 决定：同一张图每次导出颗粒一样，分块与否、只渲染局部（放大查看）也一样。

两种颗粒模型（model），随机数都按全图坐标固定（同一像素每次拿到同一组随机数），所以曝光略变时颗粒结构都基本稳定
（测试：曝光 +0.15 档，颗粒残差相关系数 0.93～0.98）：
  · "emulsion" 乳剂固定（默认）：粒子数是泊松分布在固定随机数处的分位数——晶体位置固定、曝光只决定多少显影。
    额外保证粒子数随曝光严格单调（不会出现曝光变亮反而少一个粒子）；对舍入扰动的敏感度约为经典的一半。
  · "classic" 经典随机：乘法法 + PTRS 拒绝抽样（numpy 的算法）。约 2% 的样本不单调，拖动滑块时会有细微闪动。
  两者分布都和原版相同。spektrafilm 原版（暗房档）用全局随机数流，每次运行颗粒整体不同。
"""
from __future__ import annotations

import math

import mlx.core as mx
import numpy as np

from . import kernels, mx_ops as O
from .chroma_nr import clean_grain_residual_cpu, dye_cloud_sigma_px, neutral_density_axis  # noqa: F401

GRAIN_SEED = 0


def _key(tag: int) -> int:
    return kernels.layer_key(GRAIN_SEED, tag)


def grain_halo(pixel_size_um: float, grain, density_curves_layers: np.ndarray, grain_chroma: float = 1.0) -> int:
    """颗粒这一步里所有模糊的有效半径之和（像素）：染料云（σ = blur_dye_clouds_um·√od，按每个子层的 od 取最大）、
    微结构团聚（只有图很小时才启用）、颗粒模糊，以及 0 < grain_chroma < 1 时的物理染料云横向扩散。"""
    from .support import support_radius
    if not grain.active:
        return 0
    extra = support_radius(dye_cloud_sigma_px(pixel_size_um)) if (1e-6 < float(grain_chroma) < 0.999) else 0
    if not grain.sublayers_active:
        return (support_radius(float(grain.blur)) if grain.blur > 0.4 else 0) + extra
    dcl = np.asarray(density_curves_layers, dtype=np.float64)
    dml = np.nanmax(dcl, axis=0)
    fr = dml / np.sum(dml, axis=0)[None, :]
    dmax = dml + fr * np.asarray(grain.density_min, dtype=np.float64)[None, :]
    area = (grain.particle_area_um2 * np.asarray(grain.particle_scale, dtype=np.float64)[None, :]
            * np.asarray(grain.particle_scale_layers, dtype=np.float64)[:, None])
    n = pixel_size_um ** 2 * fr / area
    r = 0
    if grain.blur_dye_clouds_um > 0:
        r += support_radius(float(grain.blur_dye_clouds_um * np.sqrt(np.max(dmax / n))))
    if grain.micro_structure[1] * 0.001 / pixel_size_um > 0.05 and grain.micro_structure[0] / pixel_size_um > 0.4:
        r += support_radius(float(grain.micro_structure[0] / pixel_size_um))
    if grain.blur > 0:
        r += support_radius(float(grain.blur))
    return int(r) + int(extra)


def _apply_residual_chroma_control(d_clean: mx.array, d_grain: mx.array, pixel_size_um: float,
                                   density_curves: np.ndarray, grain_chroma: float) -> mx.array:
    """在负片 CMY 密度残差域（Δd = d_grain − d_clean）分离纯银盐亮度颗粒与彩噪染料云：
      · d_clean 完全不动 → 零图像边缘串色（红唇、发丝、霓虹色边 100% 锐利）；
      · Δd_achrom = (Δd · u)·u 保留 100% 锐利且振幅一致的银盐颗粒质感；
      · Δd_chroma = Δd − Δd_achrom 在 grain_chroma=0 时完全消除，在 0<grain_chroma<1 时按真实
        物理染料云微米尺度横向扩散后再按比例叠加，彻底告别高像素数码 RGB 碎彩点。"""
    gc = float(min(1.0, max(0.0, grain_chroma)))
    if gc >= 0.999:
        return d_grain
    u = O.f32(neutral_density_axis(density_curves))[:, None, None]
    delta = d_grain - d_clean
    achrom = mx.sum(delta * u, axis=0, keepdims=True) * u
    if gc <= 1e-6:
        return d_clean + achrom
    chroma = delta - achrom
    sigma_dye = dye_cloud_sigma_px(pixel_size_um)
    chroma = O.gauss3(chroma, sigma_dye)
    return d_clean + achrom + chroma * gc


def apply_grain(d: mx.array, pixel_size_um: float, grain, density_curves: np.ndarray,
                density_curves_layers: np.ndarray, positive: bool, model: str = "emulsion",
                origin=None, grain_chroma: float = 1.0) -> mx.array:
    """d：负片 CMY 密度，平面布局 (3, H, W)。density_curves 是减过最小值的曲线（和原版 develop() 传进来的一样）。
    origin = (y0, x0, 全图宽)：d 是全图里从 (y0, x0) 开始的一块（放大查看时）；None 表示整张图。
    grain_chroma：颗粒色度（0 = 纯银盐零彩噪，0.15～0.3 = 柔和物理染料云，1 = 原版独立三通道彩粒）。"""
    if not grain.active:
        return d
    H, W = d.shape[1], d.shape[2]
    origin = origin or (0, 0, W)
    if not grain.sublayers_active:
        out = _grain_simple(d, pixel_size_um, grain, density_curves, model, origin)
        return _apply_residual_chroma_control(d, out, pixel_size_um, density_curves, grain_chroma)

    dc = np.asarray(density_curves, dtype=np.float64)
    dcl = np.asarray(density_curves_layers, dtype=np.float64)
    density_max_layers = np.nanmax(dcl, axis=0)                          # (子层, 通道)
    total = np.sum(density_max_layers, axis=0)
    fractions = density_max_layers / total[None, :]
    dmin = np.asarray(grain.density_min, dtype=np.float64)
    dmin_layers = fractions * dmin[None, :]
    dmax_layers = density_max_layers + dmin_layers
    pixel_area = pixel_size_um ** 2
    area_layers = (grain.particle_area_um2 * np.asarray(grain.particle_scale, dtype=np.float64)[None, :]
                   * np.asarray(grain.particle_scale_layers, dtype=np.float64)[:, None])
    n_layers = pixel_area * fractions / area_layers
    uniformity = np.asarray(grain.uniformity, dtype=np.float64)
    blur_particle = float(grain.blur_dye_clouds_um)          # 原版就是把这个值直接乘 sqrt(od) 当像素 σ 用

    out = []
    for ch in range(3):
        if positive:
            axis = O.SearchAxis(-dc[:, ch], dcl[:, :, ch])
            layers = axis(-d[ch])
        else:
            axis = O.SearchAxis(dc[:, ch], dcl[:, :, ch])
            layers = axis(d[ch])
        acc = None
        for sl in range(3):
            dl = layers[sl] + float(dmin_layers[sl, ch])
            dmax = float(dmax_layers[sl, ch])
            n = float(n_layers[sl, ch])
            p = mx.clip(dl / dmax, 1e-6, 1 - 1e-6)
            od = dmax / n
            sat = 1.0 - p * float(uniformity[ch]) * (1 - 1e-6)
            count = O.poisson((n / sat) * p, _key(100 + 10 * ch + sl), origin, model)
            g = count * od * sat
            if blur_particle > 0:
                g = O.gauss_plane(g, blur_particle * math.sqrt(od))
            acc = g if acc is None else acc + g
            mx.eval(acc)
        out.append(acc)
    out = mx.stack(out)

    # 微结构团聚（add_micro_structure）
    ms_blur_px = grain.micro_structure[0] / pixel_size_um
    ms_sigma = grain.micro_structure[1] * 0.001 / pixel_size_um
    if ms_sigma > 0.05:
        clump = mx.stack([O.lognormal_mean_std((H, W), 1.0, ms_sigma, _key(200 + ch), origin) for ch in range(3)])
        if ms_blur_px > 0.4:
            clump = O.gauss3(clump, ms_blur_px)
        out = out * clump

    out = out - O.f32(dmin)[:, None, None]
    if grain.blur > 0:
        out = O.gauss3(out, grain.blur)
    return _apply_residual_chroma_control(d, out, pixel_size_um, density_curves, grain_chroma)


def _grain_simple(d: mx.array, pixel_size_um: float, grain, density_curves: np.ndarray, model="emulsion",
                  origin=(0, 0, None)) -> mx.array:
    """apply_grain_to_density（不分子层的旧模型）。"""
    dc = np.asarray(density_curves, dtype=np.float64)
    dmin = np.asarray(grain.density_min, dtype=np.float64)
    dmax = np.nanmax(dc, axis=0) + dmin
    area = grain.particle_area_um2 * np.asarray(grain.particle_scale, dtype=np.float64)
    n_all = pixel_size_um ** 2 / area
    nsub = int(grain.n_sub_layers)
    if nsub > 1:
        n_all = n_all / nsub
    uniformity = np.asarray(grain.uniformity, dtype=np.float64)
    out = []
    for ch in range(3):
        dd = d[ch] + float(dmin[ch])
        acc = None
        for sl in range(nsub):
            p = mx.clip(dd / float(dmax[ch]), 1e-6, 1 - 1e-6)
            od = float(dmax[ch]) / float(n_all[ch])
            sat = 1.0 - p * float(uniformity[ch]) * (1 - 1e-6)
            g = O.poisson((float(n_all[ch]) / sat) * p, _key(300 + 10 * ch + sl), origin, model) * od * sat
            acc = g if acc is None else acc + g
        out.append(acc / nsub - float(dmin[ch]))
    out = mx.stack(out)
    if grain.blur > 0.4:
        out = O.gauss3(out, grain.blur)
    return out
