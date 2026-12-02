# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""MLX 基础运算。每个函数都对应 spektrafilm 里的一段实现，注释里写明对应关系；精度要求见 accel/__init__.py。

图像在 GPU 上一律用「平面」布局 (3, H, W) float32：每个通道连续存放，模糊按平面做，逐像素运算按通道向量化。
"""
from __future__ import annotations

import math
import os

import numpy as np

from . import kernels, xp as mx

F32 = mx.float32

# PCF_IIR=numba|modal_np|metal|cuda 可强制选择 IIR 实现（测试用）；默认有 Metal/CUDA 用 GPU，否则用 spektrafilm 的 numba 原版
_IIR_FORCE = os.environ.get("PCF_IIR", "")
# mx.compile 把一串逐像素运算融合成一个 GPU 内核（少读写显存、少启动内核）；结果和不编译逐位相同（测试检查）。
# 只编译「常数在构造时就固定、结果只取决于输入」的函数；不用 shapeless（实测换尺寸后输出形状会错），每种尺寸各编译一次。
# 默认关闭：GPU 上的收益要在 Mac 上实测后再决定（基准测试会测开、关两种情况）
COMPILE = os.environ.get("PCF_COMPILE", "0") == "1"


def _cmp(fn):
    return mx.compile_fn(fn) if COMPILE else fn


def has_metal() -> bool:
    return mx.has_metal()


def has_cuda() -> bool:
    return mx.has_cuda()


def has_gpu() -> bool:
    return mx.has_gpu()


def f32(a):
    return mx.f32(a)


# ───────────────────────── 高斯模糊（对应 spektrafilm.utils.fast_gaussian_filter） ─────────────────────────
# fast_gaussian_filter(image, sigma, truncate=3.0)：σ < 3 用截断 FIR（reflect 边界），σ ≥ 3 用 Young–van Vliet IIR。

SMALL_SIGMA_MAX = 3.0


def _reflect_index(n: int, r: int) -> np.ndarray:
    """scipy.ndimage mode='reflect'（d c b a | a b c d | d c b a），和 spektrafilm 的 _reflect 相同。"""
    i = np.arange(-r, n + r)
    period = 2 * n
    i = np.mod(i, period)
    return np.where(i >= n, period - 1 - i, i).astype(np.int32)


def _gauss_kernel(sigma: float, truncate: float) -> tuple[np.ndarray, int]:
    """和 _gaussian_kernel_1d 相同：radius = int(truncate·σ + 0.5)，按和归一化（float64 算好再转 float32）。"""
    radius = int(truncate * sigma + 0.5)
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum(), radius


def _fir_axis(x: mx.array, k: np.ndarray, r: int, axis: int, eager: bool = True) -> mx.array:
    n = x.shape[axis]
    xp = mx.take(x, mx.array(_reflect_index(n, r)), axis=axis)
    acc = None
    for t in range(2 * r + 1):
        sl = [slice(None)] * x.ndim
        sl[axis] = slice(t, t + n)
        term = xp[tuple(sl)] * float(k[t])
        acc = term if acc is None else acc + term
        if eager and t % 4 == 3:
            mx.eval(acc)                                # 不编译时：防止惰性图里堆积整组移位副本
    return acc


_FIR_FNS: dict = {}


def fir_plane(x: mx.array, sigma: float, truncate: float = 3.0) -> mx.array:
    """_gaussian_filter_2d_small：先纵向再横向。"""
    k, r = _gauss_kernel(float(sigma), float(truncate))
    if r == 0:
        return x
    # 不编译：模糊作用在整个平面上，形状随图像尺寸变，编译了每种尺寸都要重新编译（实测得不偿失）
    return _fir_axis(_fir_axis(x, k, r, 0), k, r, 1)


_IIR_KERNEL = None


def _iir_kernel():
    global _IIR_KERNEL
    if _IIR_KERNEL is None:
        _IIR_KERNEL = mx.fast.metal_kernel(
            name="pcf_iir_cols", input_names=["x", "c"], output_names=["out"],
            source=kernels.IIR_COLS_SOURCE, header=kernels.IIR_HEADER, ensure_row_contiguous=True)
    return _IIR_KERNEL


def _iir_cols_metal(x: mx.array, sigma: float) -> mx.array:
    c = f32(kernels.modal_coeffs(sigma))
    H, W = x.shape
    tg = min(256, max(32, W))
    return _iir_kernel()(inputs=[x, c], grid=(W, 1, 1), threadgroup=(tg, 1, 1),
                         output_shapes=[(H, W)], output_dtypes=[F32])[0]


def iir_impl() -> str:
    if _IIR_FORCE:
        return _IIR_FORCE
    if has_metal():
        return "metal"
    if has_cuda():
        return "cuda"
    return "numba"


def iir_plane(x: mx.array, sigma: float) -> mx.array:
    """_gaussian_filter_2d_large：先横向再纵向。"""
    impl = iir_impl()
    if impl == "metal":
        y = _iir_cols_metal(mx.contiguous(x.T), sigma).T          # 横向 = 转置后按列
        return _iir_cols_metal(mx.contiguous(y), sigma)
    if impl == "cuda":
        y = kernels.iir_cols_cuda(mx.contiguous(x.T), sigma).T
        return kernels.iir_cols_cuda(mx.contiguous(y), sigma)
    xn = mx.to_numpy(x, dtype=np.float64)
    if impl == "modal_np":
        y = kernels.iir_cols_numpy(xn.T, sigma).T
        return f32(kernels.iir_cols_numpy(np.ascontiguousarray(y), sigma))
    from spektrafilm.utils.fast_gaussian_filter import _gaussian_filter_2d_large
    return f32(_gaussian_filter_2d_large(np.ascontiguousarray(xn), float(sigma)))


def gauss_plane(x: mx.array, sigma: float, truncate: float = 3.0) -> mx.array:
    """_dispatch_2d：σ ≤ 0 原样返回，σ ≥ 3 走 IIR，否则 FIR。"""
    s = float(sigma)
    if s <= 0.0:
        return x
    if s >= SMALL_SIGMA_MAX:
        return iir_plane(x, s)
    return fir_plane(x, s, truncate)


def gauss3(img: mx.array, sigma, truncate: float = 3.0) -> mx.array:
    """fast_gaussian_filter 用于 H×W×3：每个通道一个 σ（标量则三个通道相同）。img 是平面布局 (3,H,W)。"""
    sig = np.broadcast_to(np.asarray(sigma, dtype=np.float64), (img.shape[0],))
    planes = []
    for c in range(img.shape[0]):
        p = gauss_plane(img[c], float(sig[c]), truncate)
        mx.eval(p)                                      # 逐通道求值，临时数组（补边、累加）及时释放
        planes.append(p)
    return mx.stack(planes)


_EXP_FITS = {2: ((0.6235, 0.9401), (0.3765, 2.5177)),
             3: ((0.1633, 0.5360), (0.6496, 1.5236), (0.1870, 2.7684))}


def exp_filter3(img: mx.array, decay, n_gaussians: int = 3, truncate: float = 3.0) -> mx.array:
    """fast_exponential_filter：指数核 = 几个高斯的加权和（系数和 spektrafilm 的 _EXPONENTIAL_GAUSSIAN_FITS 相同）。"""
    from spektrafilm.utils.fast_gaussian_filter import _EXPONENTIAL_GAUSSIAN_FITS
    fit = _EXPONENTIAL_GAUSSIAN_FITS[n_gaussians]
    decay = np.asarray(decay, dtype=np.float64)
    out = None
    for amp, ratio in fit:
        comp = gauss3(img, ratio * decay, truncate) * float(amp)
        out = comp if out is None else out + comp
        mx.eval(out)
    return out


# ───────────────────────── 插值（对应 spektrafilm.utils.fast_interp.fast_interp） ─────────────────────────

class UniformAxis:
    """每个通道一条等间距横轴（spektrafilm 的 log_exposure 全是 256 点等间距；log_exposure/γ 仍等间距）。

    语义和 fast_interp 一致：x ≤ xa[0] 取 y[0]；x ≥ xa[K-1] 取 y[K-1]；否则在 searchsorted(side='right') 找到的区间里线性插值。
    等间距时区间下标可以直接算出来（再按真实节点校正一次，和二分查找结果相同）。
    """

    def __init__(self, xa: np.ndarray, y: np.ndarray):
        xa = np.asarray(xa, dtype=np.float64)
        if xa.ndim == 1:
            xa = np.repeat(xa[:, None], y.shape[1], axis=1)
        y = np.asarray(y, dtype=np.float64)
        self.K = xa.shape[0]
        self.C = y.shape[1]
        dx = np.diff(xa, axis=0)
        if not np.allclose(dx, dx[:1], rtol=1e-9, atol=1e-12):
            raise ValueError("axis is not uniform")
        with np.errstate(divide="ignore"):
            inv = np.where(dx != 0, 1.0 / np.where(dx != 0, dx, 1.0), 0.0)
        self.x0 = xa[0].copy()
        self.step = (xa[-1] - xa[0]) / (self.K - 1)
        self.xa = [mx.array(xa[:, c].astype(np.float32)) for c in range(self.C)]
        self.inv = [mx.array(inv[:, c].astype(np.float32)) for c in range(self.C)]
        self.y = [mx.array(y[:, c].astype(np.float32)) for c in range(self.C)]
        self.dy = [mx.array(np.diff(y[:, c]).astype(np.float32)) for c in range(self.C)]
        self.first = [float(xa[0, c]) for c in range(self.C)]
        self.last = [float(xa[-1, c]) for c in range(self.C)]
        self.y0 = [float(y[0, c]) for c in range(self.C)]
        self.yK = [float(y[-1, c]) for c in range(self.C)]
        self._fns = [_cmp(lambda x, c=c: self._channel(x, c)) for c in range(self.C)]

    def channel(self, x: mx.array, c: int) -> mx.array:
        return self._fns[c](x)

    def _channel(self, x: mx.array, c: int) -> mx.array:
        K = self.K
        xa = self.xa[c]
        low = mx.floor((x - float(self.x0[c])) * float(1.0 / self.step[c])).astype(mx.int32)
        low = mx.clip(low, 0, K - 2)
        low = mx.where(x < mx.take(xa, low), low - 1, low)
        low = mx.clip(low, 0, K - 2)
        low = mx.where(x >= mx.take(xa, low + 1), low + 1, low)
        low = mx.clip(low, 0, K - 2)
        t = (x - mx.take(xa, low)) * mx.take(self.inv[c], low)
        out = mx.take(self.y[c], low) + t * mx.take(self.dy[c], low)
        out = mx.where(x >= self.last[c], self.yK[c], out)
        return mx.where(x <= self.first[c], self.y0[c], out)

    def __call__(self, img: mx.array) -> mx.array:
        """img 平面布局 (C, ...)：第 c 个平面用第 c 条曲线。"""
        return mx.stack([self.channel(img[c], c) for c in range(self.C)])


class SearchAxis:
    """一条任意（不一定单调）横轴 + 多条纵轴，严格复刻 numba 版 np.searchsorted(side='right') 的二分查找。
    用于颗粒子层：fast_interp(density, density_curves[:, ch], density_curves_layers[:, :, ch])。"""

    def __init__(self, xa: np.ndarray, ys: np.ndarray):
        xa = np.asarray(xa, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)              # (K, M)
        self.K = xa.shape[0]
        dx = np.diff(xa)
        with np.errstate(divide="ignore"):
            inv = np.where(dx != 0, 1.0 / np.where(dx != 0, dx, 1.0), 0.0)
        self.xa = mx.array(xa.astype(np.float32))
        self.inv = mx.array(inv.astype(np.float32))
        self.ys = [mx.array(ys[:, m].astype(np.float32)) for m in range(ys.shape[1])]
        self.dys = [mx.array(np.diff(ys[:, m]).astype(np.float32)) for m in range(ys.shape[1])]
        self.first, self.last = float(xa[0]), float(xa[-1])
        self.y0 = [float(ys[0, m]) for m in range(ys.shape[1])]
        self.yK = [float(ys[-1, m]) for m in range(ys.shape[1])]
        self.steps = int(math.ceil(math.log2(self.K + 1))) + 1
        self._fn = _cmp(self._impl)

    def __call__(self, x: mx.array) -> list[mx.array]:
        return list(self._fn(x))

    def _impl(self, x: mx.array):
        K = self.K
        lo = mx.zeros(x.shape, dtype=mx.int32)
        hi = mx.full(x.shape, K, dtype=mx.int32)
        for _ in range(self.steps):
            active = lo < hi
            mid = (lo + hi) // 2
            go = mx.take(self.xa, mx.clip(mid, 0, K - 1)) <= x
            lo = mx.where(active & go, mid + 1, lo)
            hi = mx.where(active & mx.logical_not(go), mid, hi)
        low = mx.clip(lo - 1, 0, K - 2)
        t = (x - mx.take(self.xa, low)) * mx.take(self.inv, low)
        lo_mask, hi_mask = x <= self.first, x >= self.last
        outs = []
        for m in range(len(self.ys)):
            o = mx.take(self.ys[m], low) + t * mx.take(self.dys[m], low)
            o = mx.where(hi_mask, self.yK[m], o)
            outs.append(mx.where(lo_mask, self.y0[m], o))
        return outs


# ───────────────────────── 2D 三次 LUT（对应 fast_interp_lut._cubic_interp_lut_at_2d） ─────────────────────────

def _mitchell(t: mx.array) -> mx.array:
    B = C = 1.0 / 3.0
    x = mx.abs(t)
    w1 = (1 / 6) * ((12 - 9 * B - 6 * C) * x ** 3 + (-18 + 12 * B + 6 * C) * x ** 2 + (6 - 2 * B))
    w2 = (1 / 6) * ((-B - 6 * C) * x ** 3 + (6 * B + 30 * C) * x ** 2 + (-12 * B - 48 * C) * x + (8 * B + 24 * C))
    return mx.where(x < 1, w1, mx.where(x < 2, w2, 0.0))


class CubicLut2D:
    """Mitchell–Netravali（B=C=1/3）4×4 采样，坐标先夹到 [0, L-1]，越界下标对称反射，权重和归一化。"""

    def __init__(self, lut: np.ndarray):
        lut = np.asarray(lut, dtype=np.float64)
        self.L = lut.shape[0]
        self.C = lut.shape[2]
        if self.L < 2:
            raise ValueError("LUT too small")
        flat = lut.reshape(self.L * self.L, self.C)
        self.planes = [mx.array(flat[:, c].astype(np.float32)) for c in range(self.C)]
        self._fn = _cmp(self._impl)

    def _base_frac(self, coord: mx.array):
        L = self.L
        coord = mx.clip(coord, 0.0, float(L - 1))
        base = mx.floor(coord)
        frac = coord - base
        at_end = coord >= float(L - 1)
        base = mx.where(at_end, float(L - 2), base).astype(mx.int32)
        frac = mx.where(at_end, 1.0, frac)
        return base, frac

    def _safe(self, idx: mx.array) -> mx.array:
        L = self.L
        idx = mx.where(idx < 0, -idx, idx)
        return mx.where(idx >= L, 2 * (L - 1) - idx, idx)

    def __call__(self, tx: mx.array, ty: mx.array) -> list[mx.array]:
        return list(self._fn(tx, ty))

    def _impl(self, tx: mx.array, ty: mx.array):
        s = float(self.L - 1)
        xb, xf = self._base_frac(tx * s)
        yb, yf = self._base_frac(ty * s)
        wx = [_mitchell(xf + 1), _mitchell(xf), _mitchell(xf - 1), _mitchell(xf - 2)]
        wy = [_mitchell(yf + 1), _mitchell(yf), _mitchell(yf - 1), _mitchell(yf - 2)]
        xi = [self._safe(xb - 1 + i) for i in range(4)]
        yj = [self._safe(yb - 1 + j) for j in range(4)]
        out = [None] * self.C
        wsum = None
        for i in range(4):
            for j in range(4):
                w = wx[i] * wy[j]
                wsum = w if wsum is None else wsum + w
                idx = xi[i] * self.L + yj[j]
                for c in range(self.C):
                    v = w * mx.take(self.planes[c], idx)
                    out[c] = v if out[c] is None else out[c] + v
        nz = wsum != 0
        return [mx.where(nz, o / mx.where(nz, wsum, 1.0), o) for o in out]


# ───────────────────────── 矩阵、sRGB ─────────────────────────

def matmul3(M: np.ndarray, img: mx.array) -> mx.array:
    """out[i] = Σ_j M[i, j]·img[j]（img 平面布局）。用标量乘加，避免 3×3 矩阵乘的额外开销。"""
    M = np.asarray(M, dtype=np.float64)
    return mx.stack([img[0] * float(M[i, 0]) + img[1] * float(M[i, 1]) + img[2] * float(M[i, 2])
                     for i in range(M.shape[0])])


def srgb_encode(x: mx.array) -> mx.array:
    """colour 的 eotf_inverse_sRGB：L ≤ 0.0031308 → 12.92·L，否则 1.055·L^(1/2.4) − 0.055。"""
    return mx.where(x <= 0.0031308, x * 12.92, 1.055 * mx.power(mx.maximum(x, 0.0), 1 / 2.4) - 0.055)


def spow(a: mx.array, p: float) -> mx.array:
    """colour.algebra.spow：sign(a)·|a|^p。"""
    return mx.sign(a) * mx.power(mx.abs(a), p)


def sdiv(a: mx.array, b: mx.array) -> mx.array:
    """colour 默认的 sdiv（ignore zero conversion）：a/b，NaN、±inf 变成 0。"""
    c = a / b
    return mx.where(mx.isnan(c) | mx.isinf(c), 0.0, c)


# ───────────────────────── 输出色域压缩：CAM16-UCS（对应 gamut_compression.compress_rgb_cam16ucs_chroma） ─────────────────────────

def reinhard_knee(d: mx.array, threshold: float, limit: float, power: float) -> mx.array:
    scale = limit - threshold
    x = mx.maximum((d - threshold) / scale, 0.0)
    y = x / mx.power(1.0 + mx.power(x, power), 1.0 / power)
    return mx.where(d > threshold, threshold + scale * y, d)


class Cam16UcsCompressor:
    """逐像素做 CAM16 正变换 → CAM16-UCS → 色度膝 → 逆变换，公式逐步照 colour-science 0.4.x 的实现。
    常数（观察条件、C_max 表、白点 J′）都在 CPU 上用 colour／spektrafilm 算好。"""

    C1, C2 = 0.007, 0.0228                                 # COEFFICIENTS_UCS_LUO2006["CAM02-UCS"]

    def __init__(self, spec, output_color_space: str):
        import colour
        from colour.appearance.ciecam02 import (
            achromatic_response_forward,
            degree_of_adaptation,
            post_adaptation_non_linear_response_compression_forward,
            viewing_conditions_dependent_parameters,
        )
        from colour.appearance.cam16 import MATRIX_16, MATRIX_INVERSE_16
        from spektrafilm.utils import gamut_compression as gc

        cs = colour.RGB_COLOURSPACES[output_color_space]
        white = np.asarray(cs.whitepoint, dtype=float)
        eye = np.eye(3)
        # colour.RGB_to_XYZ / XYZ_to_RGB 在不做 cctf 时是线性的：对单位向量求值得到矩阵
        self.M_rgb2xyz = np.asarray(colour.RGB_to_XYZ(eye, colourspace=output_color_space, illuminant=white,
                                                      apply_cctf_decoding=False)).T
        self.M_xyz2rgb = np.asarray(colour.XYZ_to_RGB(eye, colourspace=output_color_space, illuminant=white,
                                                      apply_cctf_encoding=False)).T
        xyz_w = gc._output_cs_whitepoint_xyz(output_color_space) * 100.0
        L_A, Y_b = gc._CAM16UCS_L_A, gc._CAM16UCS_Y_B
        surround = colour.VIEWING_CONDITIONS_CAM16["Average"]
        Y_w = xyz_w[1]
        RGB_w = MATRIX_16 @ xyz_w
        D = float(np.clip(degree_of_adaptation(surround.F, L_A), 0, 1))
        n, F_L, N_bb, N_cb, z = (float(v) for v in viewing_conditions_dependent_parameters(Y_b, Y_w, L_A))
        D_RGB = D * Y_w / RGB_w + 1 - D
        RGB_aw = post_adaptation_non_linear_response_compression_forward(D_RGB * RGB_w, F_L)
        A_w = float(achromatic_response_forward(RGB_aw, N_bb))
        self.c, self.N_c = float(surround.c), float(surround.N_c)
        self.n, self.F_L, self.N_bb, self.N_cb, self.z = n, F_L, N_bb, N_cb, z
        self.D_RGB, self.A_w = D_RGB, A_w
        self.M16 = MATRIX_16 @ (self.M_rgb2xyz * 100.0)              # 输出 RGB → 锐化 RGB（含 ×100）
        self.M16inv = self.M_xyz2rgb @ (MATRIX_INVERSE_16 / 100.0)  # 锐化 RGB → 输出 RGB（含 /100）
        self.FL025 = F_L ** 0.25
        self.nfac = (1.64 - 0.29 ** n) ** 0.73
        self.knee = tuple(float(v) for v in spec.knee)
        self.lightness = None if spec.lightness_compression is None else tuple(float(v) for v in spec.lightness_compression)
        self.J_white = float(gc._cam16ucs_white_Jp(output_color_space)) if self.lightness else 1.0
        Lg, hg, tab = gc._get_output_c_max_table("cam16ucs", output_color_space)
        self.L0, self.L1, self.nL = float(Lg[0]), float(Lg[-1]), len(Lg)
        self.h0, self.hstep, self.nh = float(hg[0]), float(hg[1] - hg[0]), len(hg)
        self._fn = None
        self.table_np = np.asarray(tab, dtype=np.float64).ravel()
        self.table = mx.array(self.table_np.astype(np.float32))

    def _cmax(self, xp, L, h):
        L = xp.clip(L, self.L0, self.L1)
        h_idx = (h - self.h0) / self.hstep
        h_fl = xp.floor(h_idx)
        h_lo = xp.remainder(h_fl.astype(np.int32 if xp is np else mx.int32), self.nh)
        h_hi = xp.remainder(h_lo + 1, self.nh)
        h_frac = h_idx - h_fl
        L_idx = (L - self.L0) / (self.L1 - self.L0) * (self.nL - 1)
        L_lo = xp.clip(xp.floor(L_idx).astype(np.int32 if xp is np else mx.int32), 0, self.nL - 2)
        L_frac = L_idx - L_lo.astype(L_idx.dtype)
        t = self.table if xp is mx else self.table_np
        v00 = xp.take(t, L_lo * self.nh + h_lo)
        v01 = xp.take(t, L_lo * self.nh + h_hi)
        v10 = xp.take(t, (L_lo + 1) * self.nh + h_lo)
        v11 = xp.take(t, (L_lo + 1) * self.nh + h_hi)
        return (v00 * (1 - L_frac) * (1 - h_frac) + v01 * (1 - L_frac) * h_frac
                + v10 * L_frac * (1 - h_frac) + v11 * L_frac * h_frac)

    def __call__(self, rgb: mx.array) -> mx.array:
        if self._fn is None:
            self._fn = _cmp(lambda v: self.run(mx, v))
        return self._fn(rgb)

    def run(self, xp, rgb, trace=None):
        """xp = mlx.core（GPU）或 numpy（测试：同一套公式在 float64/float32 下验证）。"""
        _spow = lambda a, p: xp.sign(a) * xp.power(xp.abs(a), p)

        def _sdiv(a, b):
            with np.errstate(all="ignore"):
                c = a / b
            return xp.where(xp.isnan(c) | xp.isinf(c), 0.0, c)

        def _knee(d, threshold, limit, power):
            scale = limit - threshold
            x = xp.maximum((d - threshold) / scale, 0.0)
            y = x / xp.power(1.0 + xp.power(x, power), 1.0 / power)
            return xp.where(d > threshold, threshold + scale * y, d)

        def _mm(M, v):
            return xp.stack([v[0] * float(M[i, 0]) + v[1] * float(M[i, 1]) + v[2] * float(M[i, 2]) for i in range(3)])
        F_L, N_bb, c, z = self.F_L, self.N_bb, self.c, self.z
        # ── 正变换：输出 RGB → XYZ(×100) → 锐化 RGB → 适应 → 非线性压缩
        R = _mm(self.M16, rgb)
        R = xp.stack([R[i] * float(self.D_RGB[i]) for i in range(3)])
        FR = xp.power(F_L * xp.abs(R) / 100.0, 0.42)
        Ra = (400.0 * xp.sign(R) * FR) / (27.13 + FR) + 0.1
        a = Ra[0] - 12.0 * Ra[1] / 11.0 + Ra[2] / 11.0
        b = (Ra[0] + Ra[1] - 2.0 * Ra[2]) / 9.0
        h_deg = xp.remainder(xp.arctan2(b, a) * (180.0 / math.pi), 360.0)
        e_t = 0.25 * (xp.cos(2.0 + h_deg * (math.pi / 180.0)) + 3.8)
        A = (2.0 * Ra[0] + Ra[1] + Ra[2] / 20.0 - 0.305) * N_bb
        J = 100.0 * _spow(_sdiv(A, self.A_w), c * z)
        t = ((50000.0 / 13.0) * self.N_c * self.N_cb) * _sdiv(e_t * xp.sqrt(a * a + b * b), Ra[0] + Ra[1] + 21.0 * Ra[2] / 20.0)
        C = _spow(t, 0.9) * _spow(J / 100.0, 0.5) * self.nfac
        M = C * self.FL025
        # ── CAM16-UCS
        Jp = ((1.0 + 100.0 * self.C1) * J) / (1.0 + self.C1 * J)
        Mp = xp.log1p(self.C2 * M) / self.C2
        hr = h_deg * (math.pi / 180.0)
        ap, bp = Mp * xp.cos(hr), Mp * xp.sin(hr)
        # ── 压缩
        if self.lightness:
            lt, ll, lp = self.lightness
            Jp = _knee(Jp / self.J_white, lt, ll, lp) * self.J_white
        Cp = xp.sqrt(ap * ap + bp * bp)
        hp = xp.arctan2(bp, ap)
        cmax = xp.maximum(self._cmax(xp, Jp, hp), 1e-9)
        if trace is not None:
            trace.update(R=R, Ra=Ra, J=J, M=M, Jp=Jp, Cp=Cp, hp=hp, cmax=cmax)
        Cp_new = _knee(Cp / cmax, *self.knee) * cmax
        ap, bp = Cp_new * xp.cos(hp), Cp_new * xp.sin(hp)
        # ── 逆 UCS
        J = -Jp / (self.C1 * Jp - 1.0 - 100.0 * self.C1)
        Mp = xp.sqrt(ap * ap + bp * bp)
        h_deg = xp.remainder(xp.arctan2(bp, ap) * (180.0 / math.pi), 360.0)
        M = xp.expm1(Mp * self.C2) / self.C2
        # ── CAM16 逆变换
        C = M / self.FL025
        Jprime = xp.maximum(J, 2.220446049250313e-16)
        t = _spow(C / (xp.sqrt(Jprime / 100.0) * self.nfac), 1.0 / 0.9)
        e_t = 0.25 * (xp.cos(2.0 + h_deg * (math.pi / 180.0)) + 3.8)
        A = self.A_w * _spow(J / 100.0, 1.0 / (c * z))
        P1 = _sdiv((50000.0 / 13.0) * self.N_c * self.N_cb * e_t, t)
        P2 = A / N_bb + 0.305
        P3 = 21.0 / 20.0
        hr = h_deg * (math.pi / 180.0)
        sin_h, cos_h = xp.sin(hr), xp.cos(hr)
        cos_sin, sin_cos = _sdiv(cos_h, sin_h), _sdiv(sin_h, cos_h)
        P4, P5 = _sdiv(P1, sin_h), _sdiv(P1, cos_h)
        nn = P2 * (2.0 + P3) * (460.0 / 1403.0)
        # 原版先把 a、b 置 0，再分别在 |sin| ≥ |cos|、|sin| < |cos| 处赋值；色相为 NaN 时两个条件都不成立，a = b = 0（中性灰）。
        # 暗部 J < 0 时原版 M 为负、log1p 得 NaN，就走到这里，所以必须照这个逻辑。
        big_sin = xp.abs(sin_h) >= xp.abs(cos_h)
        small_sin = xp.abs(sin_h) < xp.abs(cos_h)
        b1 = nn / (P4 + (2.0 + P3) * (220.0 / 1403.0) * cos_sin - (27.0 / 1403.0) + P3 * (6300.0 / 1403.0))
        a1 = b1 * cos_sin
        a2 = nn / (P5 + (2.0 + P3) * (220.0 / 1403.0) - ((27.0 / 1403.0) - P3 * (6300.0 / 1403.0)) * sin_cos)
        b2 = a2 * sin_cos
        a = xp.where(big_sin, a1, xp.where(small_sin, a2, 0.0))
        b = xp.where(big_sin, b1, xp.where(small_sin, b2, 0.0))
        tz = t == 0
        a, b = xp.where(tz, 0.0, a), xp.where(tz, 0.0, b)
        Ra = xp.stack([(460.0 * P2 + 451.0 * a + 288.0 * b) / 1403.0,
                       (460.0 * P2 - 891.0 * a - 261.0 * b) / 1403.0,
                       (460.0 * P2 - 220.0 * a - 6300.0 * b) / 1403.0])
        d = Ra - 0.1
        ad = xp.abs(d)
        Rc = xp.sign(d) * 100.0 / F_L * _spow((27.13 * ad) / (400.0 - ad), 1.0 / 0.42)
        Rc = xp.stack([Rc[i] / float(self.D_RGB[i]) for i in range(3)])
        if trace is not None:
            trace.update(J2=J, M2=M, P1=P1, P2=P2, a2=a, b2=b, Ra2=Ra, Rc=Rc)
        return _mm(self.M16inv, Rc)


# ───────────────────────── 计数器随机数（MLX 运算版，和 kernels 里的 Metal/numba 版同一个哈希） ─────────────────────────

def _h32(x: mx.array) -> mx.array:
    x = mx.bitwise_xor(x, mx.right_shift(x, 16))
    x = x * mx.array(0x7feb352d, dtype=mx.uint32)
    x = mx.bitwise_xor(x, mx.right_shift(x, 15))
    x = x * mx.array(0x846ca68b, dtype=mx.uint32)
    return mx.bitwise_xor(x, mx.right_shift(x, 16))


def _global_index(shape, origin) -> mx.array:
    """h×w 区域里每个元素的全图序号：(y0 + 行) × 全图宽 + x0 + 列。origin = (y0, x0, 全图宽)，全图宽为 None 时取 w。"""
    h, w = (int(shape[0]), int(shape[1])) if len(shape) >= 2 else (1, int(shape[0]))
    y0, x0, wf = int(origin[0]), int(origin[1]), int(origin[2] or w)
    rows = mx.arange(h, dtype=mx.uint32) + mx.array(y0, dtype=mx.uint32)
    cols = mx.arange(w, dtype=mx.uint32) + mx.array(x0, dtype=mx.uint32)
    return (rows[:, None] * mx.array(wf, dtype=mx.uint32) + cols[None, :]).reshape(-1)


def uniforms(shape, key: int, origin=(0, 0, None), count: int = 1) -> list[mx.array]:
    """count 个 (0,1) 均匀随机数平面。随机数只由 种子、全图坐标、序号 决定：局部渲染和整图里的同一块完全相同。"""
    idx = _global_index(shape, origin)
    base = _h32(mx.bitwise_xor(idx, mx.array(key & 0xFFFFFFFF, dtype=mx.uint32)))
    out = []
    for n in range(count):
        h = _h32(base + mx.array((n * kernels.GOLDEN) & 0xFFFFFFFF, dtype=mx.uint32))
        u = (mx.right_shift(h, 8).astype(F32) + 0.5) * (1.0 / 16777216.0)
        out.append(u.reshape(shape))
    return out


def lognormal_mean_std(shape, mean: float, std: float, key: int, origin=(0, 0, None)) -> mx.array:
    """fast_lognormal_from_mean_std 的同分布版本（常数均值、常数标准差）：σ² = ln(1 + s²/m²)，μ = ln m − σ²/2。
    原版用 numba 内部未设种子的随机数，每次运行都不同；这里用计数器随机数（Box–Muller），分块无关、可复现。"""
    if mean <= 0:
        return mx.ones(shape, dtype=F32)
    sigma2 = math.log(1.0 + (std * std) / (mean * mean))
    sigma, mu = math.sqrt(sigma2), math.log(mean) - sigma2 / 2.0
    if sigma < 1e-6:
        return mx.full(shape, math.exp(mu), dtype=F32)
    u1, u2 = uniforms(shape, key, origin, 2)
    z = mx.sqrt(-2.0 * mx.log(u1)) * mx.cos((2.0 * math.pi) * u2)
    return mx.exp(mu + sigma * z)


_POISSON_KERNELS: dict = {}


def poisson(lam: mx.array, key: int, origin=(0, 0, None), model: str = "emulsion") -> mx.array:
    """计数器式泊松抽样（lam 是 h×w）：Metal / CUDA 内核；无 GPU 时用 numba 版（同一算法、同一随机数）。
    model："emulsion" 乳剂固定（默认）／"classic" 经典随机。随机数按全图坐标取。"""
    shape = lam.shape
    h, w = (int(shape[0]), int(shape[1])) if len(shape) >= 2 else (1, int(shape[0]))
    if has_metal() and os.environ.get("PCF_POISSON", "") != "numba":
        k = _POISSON_KERNELS.get(model)
        if k is None:
            k = _POISSON_KERNELS[model] = mx.fast.metal_kernel(
                name="pcf_emulsion" if model == "emulsion" else "pcf_poisson", input_names=["lam", "meta"],
                output_names=["out"], source=kernels.EMULSION_SOURCE if model == "emulsion" else kernels.POISSON_SOURCE,
                header=kernels.POISSON_HEADER, ensure_row_contiguous=True)
        y0, x0, wf = int(origin[0]), int(origin[1]), int(origin[2] or w)
        meta = mx.array(np.array([key & 0xFFFFFFFF, y0, x0, w, wf], dtype=np.uint32))
        flat = lam.reshape(-1)
        N = flat.shape[0]
        out = k(inputs=[flat, meta], grid=(N, 1, 1), threadgroup=(256, 1, 1),
                output_shapes=[(N,)], output_dtypes=[F32])[0]
        return out.reshape(shape)
    if has_cuda() and os.environ.get("PCF_POISSON", "") != "numba":
        return kernels.poisson_cuda(lam, key, origin, model)
    return mx.array(kernels.poisson_numba(mx.to_numpy(lam).reshape(h, w), key, origin, model)).reshape(shape)
