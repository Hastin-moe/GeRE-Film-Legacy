# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""体育纪实档的「极速近似」：把后半段里逐像素的部分（印放曝光 → 相纸冲洗 → 扫描成色）预先算成一张 3D 查找表。

设计（11-02 定）：颗粒照常在负片上精确计算；查找表只替代「负片 CMY 密度 → 成片颜色」这一段逐像素的计算。
空间上的步骤（扫描的镜头模糊、锐化、相纸眩光）照常精确计算；放大机柔光镜要在印放曝光里做卷积，开着时不用查找表。

  负片 CMY（含颗粒） ──查找表──▶ log10(扫描得到的 XYZ) ──精确──▶ XYZ（＋相纸眩光）→ 输出 RGB → 色域压缩
  之后：镜头模糊 → 锐化 → 输出曲线（sRGB／Adobe RGB）
  表里存 log10(XYZ) 而不是最终 RGB：XYZ 大致是 10^(−相纸密度) 的加权和，取对数后随负片密度变化平缓，插值误差小得多。

插值用四面体插值（每个像素查 4 个格点）。本模块不依赖 MLX：xp 传 numpy 或 mlx.core 都行（云端用 numpy 测）。
误差（查找表 vs 精确，16 位）要在 Mac 上用真实 spektrafilm 测，见 tests/test_accel.py 的 test_fast_lut_vs_exact、基准测试的「极速近似」一节。
"""
from __future__ import annotations

import numpy as np

DEFAULT_SIZE = 97          # 每个轴的格点数：97³ ≈ 91 万个点（表 11 MB）；11-05 实测 65³ 建表 8～20 ms，97³ 约为 3 倍


def grid(lo, hi, n: int) -> np.ndarray:
    """格点坐标：(3, n³)，第 0 轴变化最慢（和 flat 下标 (i·n + j)·n + k 对应）。"""
    lo, hi = np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)
    axes = [np.linspace(lo[c], hi[c], n) for c in range(3)]
    g = np.stack(np.meshgrid(*axes, indexing="ij"), axis=0)
    return g.reshape(3, -1).astype(np.float32)


class Lut3D:
    """table：(n³, 3)，按 grid() 的顺序；lo／hi：每个通道的取值范围（超出的按边界取）。"""

    def __init__(self, table, lo, hi, n: int, xp=np):
        self.xp, self.n = xp, int(n)
        self.lo = np.asarray(lo, dtype=np.float32)
        self.hi = np.asarray(hi, dtype=np.float32)
        self.table = table
        self.scale = (self.n - 1) / np.maximum(self.hi - self.lo, 1e-6)

    @classmethod
    def build(cls, fn, lo, hi, n: int = DEFAULT_SIZE, xp=np, chunk: int = 1 << 18) -> "Lut3D":
        """fn：(3, N) → (3, N) 的逐像素函数（xp 数组）。分块算，免得一次占太多显存。"""
        g = grid(lo, hi, n)
        outs = []
        for a in range(0, g.shape[1], chunk):
            o = fn(xp.array(g[:, a:a + chunk]))
            if hasattr(xp, "eval"):
                xp.eval(o)
            outs.append(o)
        out = outs[0] if len(outs) == 1 else xp.concatenate(outs, axis=1)
        table = xp.transpose(out, (1, 0))
        return cls(table, lo, hi, n, xp)

    def apply(self, x):
        """x：(3, N) → (3, N)。四面体插值：按三个方向的小数部分从大到小走一条路径，只查 4 个格点。"""
        xp, n = self.xp, self.n
        lo = xp.array(self.lo.reshape(3, 1))
        sc = xp.array(self.scale.reshape(3, 1).astype(np.float32))
        u = xp.clip((x - lo) * sc, 0.0, float(n - 1))
        i0 = xp.minimum(xp.floor(u), float(n - 2))
        f = u - i0
        i0 = i0.astype(xp.int32)
        fx, fy, fz = f[0], f[1], f[2]
        sx, sy, sz = n * n, n, 1
        base = i0[0] * sx + i0[1] * sy + i0[2] * sz
        # 最大的方向（同大时按 x、y、z 的顺序）和最小的方向（同小时按 z、y、x 的顺序）
        land, lnot = xp.logical_and, xp.logical_not          # MLX 和 numpy 都有，比 & ~ 稳妥
        x_max = land(fx >= fy, fx >= fz)
        y_max = land(fy >= fz, lnot(x_max))
        o1 = xp.where(x_max, sx, xp.where(y_max, sy, sz))
        f1 = xp.where(x_max, fx, xp.where(y_max, fy, fz))
        z_min = land(fz <= fy, fz <= fx)
        y_min = land(fy <= fx, lnot(z_min))
        o3 = xp.where(z_min, sz, xp.where(y_min, sy, sx))
        f3 = xp.where(z_min, fz, xp.where(y_min, fy, fx))
        all_eq = land(fx == fy, fy == fz)                 # 三个一样：路径 x → xy → xyz
        o1 = xp.where(all_eq, sx, o1)
        o3 = xp.where(all_eq, sz, o3)
        f2 = fx + fy + fz - f1 - f3
        S = sx + sy + sz
        idx = (base, base + o1, base + S - o3, base + S)
        w = (1.0 - f1, f1 - f2, f2 - f3, f3)
        out = None
        for i, wi in zip(idx, w):
            v = xp.take(self.table, i, axis=0)             # (N, 3)
            v = xp.transpose(v, (1, 0))
            out = v * wi[None] if out is None else out + v * wi[None]
        return out


def domain(density_min, density_max, margin_lo: float = 0.05, margin_hi: float = 0.3):
    """负片 CMY 密度的取值范围：下限是片基以下（颗粒会让密度略低于最小值），上限留出颗粒和过曝的余量。"""
    dmin = np.asarray(density_min, dtype=np.float64).reshape(-1)
    dmax = np.asarray(density_max, dtype=np.float64).reshape(-1)
    dmin = np.broadcast_to(dmin, (3,)) if dmin.size == 1 else dmin[:3]
    dmax = np.broadcast_to(dmax, (3,)) if dmax.size == 1 else dmax[:3]
    lo = np.minimum(0.0, -dmin) - margin_lo
    hi = dmax + margin_hi
    return lo.astype(np.float32), hi.astype(np.float32)
