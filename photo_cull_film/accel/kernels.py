# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""Metal 内核源码（经 mlx.core.fast.metal_kernel 编译），以及和内核逐行对应的 numba 版本。

numba 版本有两个用途：没有 Metal 时（Intel Mac、Linux、测试）当 CPU 后备；在 Mac 上和 Metal 版逐项比对，
验证内核写得对。两边的算法、常数、随机数完全相同，只是一个在 GPU 上、一个在 CPU 上。

1. IIR 高斯（Young–van Vliet 2002，spektrafilm 的 σ ≥ 3 用的就是它）
   原版用 float64 直接递归 y[n] = B·x[n] + b1·y[n-1] + b2·y[n-2] + b3·y[n-3]。Metal 没有 float64，
   而 float32 直接递归在 σ 大时误差按 σ³ 放大（σ=82 时 9%、σ=150 时 24%，实测），不能用。
   这里把它拆成三个一阶模态（一个实极点 + 一对复极点）并行递归：
       y[n] = Re Σ_k s_k[n],   s_k[n] = r_k·x[n] + p_k·s_k[n-1]
   数学上和原递归完全相同；边界条件也照原版（前向：过去三个输出都等于 x[0]；反向：都等于前向的最后一个输出），
   换算成模态初值 s_k[-1] = g_k·v。float32 误差只随 σ 线性增长，实测和原版 float64 相差 1e-6～2e-5（相对），
   比原版 IIR 本身对真高斯的约 1e-3 误差小两个数量级。
   每列一个线程（相邻线程读相邻地址）；横向先转置再按列做。

2. 泊松抽样（颗粒）：「乳剂固定」（默认，见 EMULSION_SOURCE）和「经典随机」（下面这段）
   原版每层先抽泊松再抽二项：binom(Poisson(λ), p)。按泊松稀疏化定理它和 Poisson(λ·p) 的分布完全相同，
   所以每层只抽一次泊松。λ < 10 用乘法法（Knuth），λ ≥ 10 用 PTRS（Hörmann 1993，numpy 也用它）。
   随机数是「计数器式」的：只由 种子、层号、全图像素序号、抽取序号 决定，和分块方式、线程调度无关，
   所以分块与否结果完全一致，同一张图每次导出也一样。
"""
from __future__ import annotations

import math

import numpy as np

GOLDEN = 0x9E3779B9

# ───────────────────────── 计数器随机数（lowbias32 混合） ─────────────────────────
# hash(x) = lowbias32(x)；第 n 个随机数 = hash(base + n·GOLDEN)，base = hash(全局序号 ^ 层密钥)

_HASH_METAL = """
inline uint pcf_hash(uint x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}
inline float pcf_uniform(uint base, uint n) {          // (0, 1)，不含 0 和 1
    uint h = pcf_hash(base + n * 0x9E3779B9U);
    return (float(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}
inline float pcf_loggam(float x) {                      // ln Γ(x)，numpy random_loggam 的同一公式
    if (x == 1.0f || x == 2.0f) return 0.0f;
    float x0 = x; int n = 0;
    if (x <= 7.0f) { n = int(7.0f - x); x0 = x + float(n); }
    float x2 = 1.0f / (x0 * x0);
    float gl0 = -1.39243221690590f;
    gl0 = gl0 * x2 + 1.796443723688307e-01f;
    gl0 = gl0 * x2 - 2.955065359477124e-02f;
    gl0 = gl0 * x2 + 6.410256410256410e-03f;
    gl0 = gl0 * x2 - 1.917526917526918e-03f;
    gl0 = gl0 * x2 + 8.417508417508418e-04f;
    gl0 = gl0 * x2 - 5.952380952380952e-04f;
    gl0 = gl0 * x2 + 7.936507936507937e-04f;
    gl0 = gl0 * x2 - 2.777777777777778e-03f;
    gl0 = gl0 * x2 + 8.333333333333333e-02f;
    float gl = gl0 / x0 + 0.9189385332046727f + (x0 - 0.5f) * log(x0) - x0;
    for (int k = 1; k <= n; k++) { gl -= log(x0 - 1.0f); x0 -= 1.0f; }
    return gl;
}
// PTRS（Hörmann 1993，numpy 的 random_poisson_ptrs），λ ≥ 10；随机数从 base 的第 n0 个开始取
inline float pcf_ptrs(float L, uint base, uint n0) {
    uint n = n0;
    float slam = sqrt(L), loglam = log(L);
    float b = 0.931f + 2.53f * slam;
    float a = -0.059f + 0.02483f * b;
    float invalpha = 1.1239f + 1.1328f / (b - 3.4f);
    float vr = 0.9277f - 3.6224f / (b - 2.0f);
    float k = floor(L);                                   // 万一 64 轮都没接受（概率可以忽略）
    for (int it = 0; it < 64; it++) {
        float U = pcf_uniform(base, n++) - 0.5f;
        float V = pcf_uniform(base, n++);
        float us = 0.5f - fabs(U);
        float kk = floor((2.0f * a / us + b) * U + L + 0.43f);
        if (us >= 0.07f && V <= vr) { k = kk; break; }
        if (kk < 0.0f || (us < 0.013f && V > us)) continue;
        if ((log(V) + log(invalpha) - log(a / (us * us) + b)) <= (-L + kk * loglam - pcf_loggam(kk + 1.0f))) { k = kk; break; }
    }
    return k;
}
"""

IIR_COLS_SOURCE = """
    // 每个线程处理一列：前向递归写 out，再在 out 上原地反向递归（和 spektrafilm 的 _iir_vertical 相同顺序）
    uint j = thread_position_in_grid.x;
    int H = x_shape[0];
    int W = x_shape[1];
    if ((int)j >= W) return;
    // c: p0r p0i p1r p1i p2r p2i | r0r r0i r1r r1i r2r r2i | g0r g0i g1r g1i g2r g2i
    float p0r=c[0],p0i=c[1],p1r=c[2],p1i=c[3],p2r=c[4],p2i=c[5];
    float r0r=c[6],r0i=c[7],r1r=c[8],r1i=c[9],r2r=c[10],r2i=c[11];
    float g0r=c[12],g0i=c[13],g1r=c[14],g1i=c[15],g2r=c[16],g2i=c[17];
    float v = x[j];
    float a0=g0r*v, b0=g0i*v, a1=g1r*v, b1=g1i*v, a2=g2r*v, b2=g2i*v;
    for (int i = 0; i < H; i++) {
        float xv = x[i * W + j];
        float t0 = r0r*xv + (p0r*a0 - p0i*b0); b0 = r0i*xv + (p0r*b0 + p0i*a0); a0 = t0;
        float t1 = r1r*xv + (p1r*a1 - p1i*b1); b1 = r1i*xv + (p1r*b1 + p1i*a1); a1 = t1;
        float t2 = r2r*xv + (p2r*a2 - p2i*b2); b2 = r2i*xv + (p2r*b2 + p2i*a2); a2 = t2;
        out[i * W + j] = a0 + a1 + a2;
    }
    v = out[(H - 1) * W + j];
    a0=g0r*v; b0=g0i*v; a1=g1r*v; b1=g1i*v; a2=g2r*v; b2=g2i*v;
    for (int i = H - 1; i >= 0; i--) {
        float xv = out[i * W + j];
        float t0 = r0r*xv + (p0r*a0 - p0i*b0); b0 = r0i*xv + (p0r*b0 + p0i*a0); a0 = t0;
        float t1 = r1r*xv + (p1r*a1 - p1i*b1); b1 = r1i*xv + (p1r*b1 + p1i*a1); a1 = t1;
        float t2 = r2r*xv + (p2r*a2 - p2i*b2); b2 = r2i*xv + (p2r*b2 + p2i*a2); a2 = t2;
        out[i * W + j] = a0 + a1 + a2;
    }
"""

POISSON_SOURCE = """
    // 每个元素一个线程。lam: λ（按行展平的 h×w 区域）
    // meta = [层密钥, 区域左上角行 y0, 列 x0, 区域宽 w, 全图宽 Wf]；随机数按「全图坐标」取，所以局部渲染 = 整图里的同一块
    uint i = thread_position_in_grid.x;
    uint N = (uint)lam_shape[0];
    if (i >= N) return;
    float L = lam[i];
    uint gidx = (meta[1] + i / meta[3]) * meta[4] + meta[2] + i % meta[3];
    uint base = pcf_hash(gidx ^ meta[0]);
    uint n = 0;
    float k;
    if (!(L > 0.0f)) {
        k = 0.0f;
    } else if (L < 10.0f) {                              // 乘法法
        float e = exp(-L), prod = 1.0f;
        k = -1.0f;
        do { k += 1.0f; prod *= pcf_uniform(base, n++); } while (prod > e && k < 1000.0f);
    } else {                                             // PTRS
        k = pcf_ptrs(L, base, 0u);
    }
    out[i] = k;
"""

# 「乳剂固定」的泊松抽样（颗粒默认模型）
# Poisson(λ) 拆成按 λ 固定分段的独立泊松之和：第 j 段 μ_j = clamp(λ − 10j, 0, 10)。每段用一个固定的随机数 u_j
# （只由 种子、层、全图坐标、段号 决定）做分位数反变换。
#   · 分布：独立泊松之和仍是泊松，μ_j 之和 = λ，反变换是精确抽样 → 和原版同分布。
#   · 单调：λ 变大时每段 μ_j 只增不减，固定 u_j 的分位数只增不减 → 粒子数只增不减。物理意义：乳剂里的晶体位置固定，
#     曝光只决定其中多少显影。（经典 PTRS 也用固定随机数，结构同样基本稳定，但约 2% 的样本不单调。）
#     舍入差异只在恰好落在分位边界时才差一个粒子：实测翻转率约为经典的一半，不能完全消除。
#   · 累积概率在 float32 下最多到 1 − 1e-7 左右：每段在当前项 p < 1e-9 时停止，避免极少数 u≈1 的样本跑到上限。
#   · 计算量和 λ 成正比。λ > EMULSION_MAX（160）时改用 PTRS（计算量和 λ 无关，同样用按坐标固定的随机数，分布精确）：
#     图很小（预览含颗粒、小尺寸导出）时每像素粒子数上千，单个粒子的涨落 < 8%，单调性的差别看不出；
#     60MP、135 画幅时 λ ≤ 30，完全走乳剂固定。
EMULSION_MAX = 160.0
EMULSION_SOURCE = """
    uint i = thread_position_in_grid.x;
    uint N = (uint)lam_shape[0];
    if (i >= N) return;
    float L = lam[i];
    uint gidx = (meta[1] + i / meta[3]) * meta[4] + meta[2] + i % meta[3];
    uint base = pcf_hash(gidx ^ meta[0]);
    float total = 0.0f;
    if (L > 160.0f) {
        total = pcf_ptrs(L, base, 1000000u);          // 大 λ：PTRS（随机数序号和分段错开）
    } else if (L > 0.0f) {
        int nseg = (int)ceil(L * 0.1f);
        for (int j = 0; j < nseg; j++) {
            float mu = min(10.0f, L - 10.0f * (float)j);
            if (!(mu > 0.0f)) break;
            float u = pcf_uniform(base, (uint)j);
            float p = exp(-mu), F = p;
            int k = 0;
            while (u > F && p > 1e-9f && k < 80) { k += 1; p *= mu / (float)k; F += p; }
            total += (float)k;
        }
    }
    out[i] = total;
"""

IIR_HEADER = ""
POISSON_HEADER = _HASH_METAL


# ───────────────────────── IIR：模态系数 ─────────────────────────

def yvv_coeffs(sigma: float):
    """和 spektrafilm.utils.fast_gaussian_filter._yvv_coeffs 一字不差（从那里导入，避免抄错）。"""
    from spektrafilm.utils.fast_gaussian_filter import _yvv_coeffs
    return _yvv_coeffs(float(sigma))


_MODAL_CACHE: dict = {}


def modal_coeffs(sigma: float) -> np.ndarray:
    """三阶递归 → 三个一阶模态。返回 18 个 float64：极点 p_k、留数 r_k、单位边界值对应的模态初值 g_k（各为复数实部、虚部）。"""
    key = float(sigma)
    hit = _MODAL_CACHE.get(key)
    if hit is not None:
        return hit
    B, B1, B2, B3 = yvv_coeffs(key)
    p = np.roots([1.0, -B1, -B2, -B3]).astype(complex)
    p = p[np.argsort(np.abs(p.imag))]                    # 实极点放第一个（顺序不影响结果，只为稳定）
    r = np.array([B / np.prod([1 - p[j] / p[k] for j in range(3) if j != k]) for k in range(3)])
    V = np.array([[p[k] ** (-j) for k in range(3)] for j in range(3)])
    g = np.linalg.solve(V, np.ones(3, complex))           # Σ_k g_k p_k^(-j) = 1，j = 0,1,2
    out = np.empty(18)
    out[0:6] = np.column_stack([p.real, p.imag]).ravel()
    out[6:12] = np.column_stack([r.real, r.imag]).ravel()
    out[12:18] = np.column_stack([g.real, g.imag]).ravel()
    _MODAL_CACHE[key] = out
    return out


def iir_cols_numpy(x: np.ndarray, sigma: float, dtype=np.float32) -> np.ndarray:
    """模态 IIR 的 numpy 版（按列，逐行向量化）。和 Metal 内核同一算法，用于测试；dtype=float32 时模拟 GPU 精度。"""
    c = modal_coeffs(sigma)
    ct = np.complex64 if dtype == np.float32 else np.complex128
    p = (c[0:6:2] + 1j * c[1:6:2]).astype(ct)
    r = (c[6:12:2] + 1j * c[7:12:2]).astype(ct)
    g = (c[12:18:2] + 1j * c[13:18:2]).astype(ct)
    x = np.asarray(x, dtype=dtype)
    n = x.shape[0]
    out = np.empty_like(x)

    def run(order, src, v):
        s = [g[k] * v.astype(ct) for k in range(3)]
        for i in order:
            acc = np.zeros(src.shape[1], dtype)
            for k in range(3):
                s[k] = r[k] * src[i] + p[k] * s[k]
                acc = acc + s[k].real
            out[i] = acc

    run(range(n), x, x[0].copy())
    run(range(n - 1, -1, -1), out, out[n - 1].copy())
    return out


# ───────────────────────── numba 版（CPU 后备 / 内核比对） ─────────────────────────

_NB = {}


def _numba():
    if _NB:
        return _NB
    from numba import njit, prange

    @njit(cache=True, inline="always")
    def h32(x):
        x = np.uint32(x)
        x ^= x >> np.uint32(16)
        x = np.uint32(x * np.uint32(0x7feb352d))
        x ^= x >> np.uint32(15)
        x = np.uint32(x * np.uint32(0x846ca68b))
        x ^= x >> np.uint32(16)
        return x

    @njit(cache=True, inline="always")
    def unif(base, n):
        h = h32(np.uint32(base + np.uint32(n) * np.uint32(GOLDEN)))
        return (np.float32(h >> np.uint32(8)) + np.float32(0.5)) * np.float32(1.0 / 16777216.0)

    @njit(cache=True)
    def loggam(x):
        if x == 1.0 or x == 2.0:
            return np.float32(0.0)
        x0 = x
        n = 0
        if x <= 7.0:
            n = int(7.0 - x)
            x0 = x + n
        x2 = np.float32(1.0) / (x0 * x0)
        a = (8.333333333333333e-02, -2.777777777777778e-03, 7.936507936507937e-04, -5.952380952380952e-04,
             8.417508417508418e-04, -1.917526917526918e-03, 6.410256410256410e-03, -2.955065359477124e-02,
             1.796443723688307e-01, -1.39243221690590e+00)
        gl0 = np.float32(a[9])
        for k in range(8, -1, -1):
            gl0 = gl0 * x2 + np.float32(a[k])
        gl = gl0 / x0 + np.float32(0.9189385332046727) + (x0 - np.float32(0.5)) * np.float32(math.log(x0)) - x0
        for k in range(1, n + 1):
            gl -= np.float32(math.log(x0 - 1.0))
            x0 -= np.float32(1.0)
        return gl

    @njit(cache=True, inline="always")
    def gindex(i, y0, x0, w, wf):
        return np.uint32((np.uint32(y0) + np.uint32(i) // np.uint32(w)) * np.uint32(wf) + np.uint32(x0) + np.uint32(i) % np.uint32(w))

    @njit(cache=True)
    def ptrs(L, base, n0):
        n = n0
        slam = np.float32(math.sqrt(L))
        loglam = np.float32(math.log(L))
        b = np.float32(0.931) + np.float32(2.53) * slam
        a = np.float32(-0.059) + np.float32(0.02483) * b
        invalpha = np.float32(1.1239) + np.float32(1.1328) / (b - np.float32(3.4))
        vr = np.float32(0.9277) - np.float32(3.6224) / (b - np.float32(2.0))
        k = np.float32(math.floor(L))
        for _ in range(64):
            U = unif(base, n) - np.float32(0.5)
            n += 1
            V = unif(base, n)
            n += 1
            us = np.float32(0.5) - abs(U)
            kk = np.float32(math.floor((np.float32(2.0) * a / us + b) * U + L + np.float32(0.43)))
            if us >= 0.07 and V <= vr:
                return kk
            if kk < 0.0 or (us < 0.013 and V > us):
                continue
            lhs = np.float32(math.log(V)) + np.float32(math.log(invalpha)) - np.float32(math.log(a / (us * us) + b))
            rhs = -L + kk * loglam - loggam(kk + np.float32(1.0))
            if lhs <= rhs:
                return kk
        return k

    @njit(parallel=True, cache=True)
    def emulsion(lam, key, y0, x0, w, wf):
        N = lam.shape[0]
        out = np.empty(N, np.float32)
        for i in prange(N):
            L = np.float32(lam[i])
            base = h32(gindex(i, y0, x0, w, wf) ^ np.uint32(key))
            total = np.float32(0.0)
            if L > 160.0:
                total = ptrs(L, base, 1000000)
            elif L > 0.0:
                nseg = int(math.ceil(L * np.float32(0.1)))
                for j in range(nseg):
                    mu = min(np.float32(10.0), L - np.float32(10.0) * np.float32(j))
                    if not (mu > 0.0):
                        break
                    u = unif(base, j)
                    p = np.float32(math.exp(-mu))
                    F = p
                    k = 0
                    while u > F and p > 1e-9 and k < 80:
                        k += 1
                        p = np.float32(p * (mu / np.float32(k)))
                        F = np.float32(F + p)
                    total += np.float32(k)
            out[i] = total
        return out

    @njit(parallel=True, cache=True)
    def poisson(lam, key, y0, x0, w, wf):
        N = lam.shape[0]
        out = np.empty(N, np.float32)
        for i in prange(N):
            L = np.float32(lam[i])
            base = h32(gindex(i, y0, x0, w, wf) ^ np.uint32(key))
            n = 0
            if not (L > 0.0):
                k = np.float32(0.0)
            elif L < 10.0:
                e = np.float32(math.exp(-L))
                prod = np.float32(1.0)
                k = np.float32(-1.0)
                while True:
                    k += np.float32(1.0)
                    prod *= unif(base, n)
                    n += 1
                    if not (prod > e and k < 1000.0):
                        break
            else:
                k = ptrs(L, base, 0)
            out[i] = k
        return out

    _NB.update(h32=h32, poisson=poisson, emulsion=emulsion, ptrs=ptrs)
    return _NB


def poisson_numba(lam: np.ndarray, key: int, origin=(0, 0, None), model: str = "emulsion") -> np.ndarray:
    """计数器式泊松抽样（CPU）。lam 是 h×w 的 float32；origin = (区域左上角行, 列, 全图宽)，全图宽为 None 时取 w。
    model："emulsion"（乳剂固定，默认）或 "classic"（每次重新随机，PTRS）。"""
    lam = np.ascontiguousarray(lam, dtype=np.float32)
    w = lam.shape[-1] if lam.ndim >= 2 else lam.shape[0]
    y0, x0, wf = origin[0], origin[1], origin[2] or w
    fn = _numba()["emulsion" if model == "emulsion" else "poisson"]
    return fn(lam.ravel(), np.uint32(key), np.uint32(y0), np.uint32(x0), np.uint32(w), np.uint32(wf)).reshape(lam.shape)


def hash32_numpy(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.uint32).copy()
    with np.errstate(over="ignore"):
        x ^= x >> np.uint32(16)
        x *= np.uint32(0x7feb352d)
        x ^= x >> np.uint32(15)
        x *= np.uint32(0x846ca68b)
        x ^= x >> np.uint32(16)
    return x


def layer_key(seed: int, layer: int) -> int:
    """层密钥：种子 × 层号 → 32 位。不同层、不同用途（颗粒、团聚、眩光）互不相关。"""
    v = np.uint32((int(seed) * 0x85EBCA6B + int(layer) * 0xC2B2AE35 + 0x27D4EB2F) & 0xFFFFFFFF)
    return int(hash32_numpy(np.array([v]))[0])


# ───────────────────────── CUDA 内核（NVIDIA GPU，与 Metal / numba 逐行同算法） ─────────────────────────

_HASH_CUDA = r"""
__device__ __forceinline__ unsigned int pcf_hash(unsigned int x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    x ^= x >> 16; return x;
}
__device__ __forceinline__ float pcf_uniform(unsigned int base, unsigned int n) {
    unsigned int h = pcf_hash(base + n * 0x9E3779B9U);
    return ((float)(h >> 8) + 0.5f) * (1.0f / 16777216.0f);
}
__device__ __forceinline__ float pcf_loggam(float x) {
    if (x == 1.0f || x == 2.0f) return 0.0f;
    float x0 = x; int n = 0;
    if (x <= 7.0f) { n = (int)(7.0f - x); x0 = x + (float)n; }
    float x2 = 1.0f / (x0 * x0);
    float gl0 = -1.39243221690590f;
    gl0 = gl0 * x2 + 1.796443723688307e-01f;
    gl0 = gl0 * x2 - 2.955065359477124e-02f;
    gl0 = gl0 * x2 + 6.410256410256410e-03f;
    gl0 = gl0 * x2 - 1.917526917526918e-03f;
    gl0 = gl0 * x2 + 8.417508417508418e-04f;
    gl0 = gl0 * x2 - 5.952380952380952e-04f;
    gl0 = gl0 * x2 + 7.936507936507937e-04f;
    gl0 = gl0 * x2 - 2.777777777777778e-03f;
    gl0 = gl0 * x2 + 8.333333333333333e-02f;
    float gl = gl0 / x0 + 0.9189385332046727f + (x0 - 0.5f) * logf(x0) - x0;
    for (int k = 1; k <= n; k++) { gl -= logf(x0 - 1.0f); x0 -= 1.0f; }
    return gl;
}
__device__ __forceinline__ float pcf_ptrs(float L, unsigned int base, unsigned int n0) {
    unsigned int n = n0;
    float slam = sqrtf(L), loglam = logf(L);
    float b = 0.931f + 2.53f * slam;
    float a = -0.059f + 0.02483f * b;
    float invalpha = 1.1239f + 1.1328f / (b - 3.4f);
    float vr = 0.9277f - 3.6224f / (b - 2.0f);
    float k = floorf(L);
    for (int it = 0; it < 64; it++) {
        float U = pcf_uniform(base, n++) - 0.5f;
        float V = pcf_uniform(base, n++);
        float us = 0.5f - fabsf(U);
        float kk = floorf((2.0f * a / us + b) * U + L + 0.43f);
        if (us >= 0.07f && V <= vr) { k = kk; break; }
        if (kk < 0.0f || (us < 0.013f && V > us)) continue;
        if ((logf(V) + logf(invalpha) - logf(a / (us * us) + b)) <= (-L + kk * loglam - pcf_loggam(kk + 1.0f))) { k = kk; break; }
    }
    return k;
}
"""

IIR_COLS_CUDA = r"""
extern "C" __global__
void pcf_iir_cols(const float* __restrict__ x, const float* __restrict__ c,
                  float* __restrict__ out, int H, int W) {
    int j = blockDim.x * blockIdx.x + threadIdx.x;
    if (j >= W) return;
    float p0r=c[0],p0i=c[1],p1r=c[2],p1i=c[3],p2r=c[4],p2i=c[5];
    float r0r=c[6],r0i=c[7],r1r=c[8],r1i=c[9],r2r=c[10],r2i=c[11];
    float g0r=c[12],g0i=c[13],g1r=c[14],g1i=c[15],g2r=c[16],g2i=c[17];
    float v = x[j];
    float a0=g0r*v, b0=g0i*v, a1=g1r*v, b1=g1i*v, a2=g2r*v, b2=g2i*v;
    for (int i = 0; i < H; i++) {
        float xv = x[(long long)i * W + j];
        float t0 = r0r*xv + (p0r*a0 - p0i*b0); b0 = r0i*xv + (p0r*b0 + p0i*a0); a0 = t0;
        float t1 = r1r*xv + (p1r*a1 - p1i*b1); b1 = r1i*xv + (p1r*b1 + p1i*a1); a1 = t1;
        float t2 = r2r*xv + (p2r*a2 - p2i*b2); b2 = r2i*xv + (p2r*b2 + p2i*a2); a2 = t2;
        out[(long long)i * W + j] = a0 + a1 + a2;
    }
    v = out[(long long)(H - 1) * W + j];
    a0=g0r*v; b0=g0i*v; a1=g1r*v; b1=g1i*v; a2=g2r*v; b2=g2i*v;
    for (int i = H - 1; i >= 0; i--) {
        float xv = out[(long long)i * W + j];
        float t0 = r0r*xv + (p0r*a0 - p0i*b0); b0 = r0i*xv + (p0r*b0 + p0i*a0); a0 = t0;
        float t1 = r1r*xv + (p1r*a1 - p1i*b1); b1 = r1i*xv + (p1r*b1 + p1i*a1); a1 = t1;
        float t2 = r2r*xv + (p2r*a2 - p2i*b2); b2 = r2i*xv + (p2r*b2 + p2i*a2); a2 = t2;
        out[(long long)i * W + j] = a0 + a1 + a2;
    }
}
"""

POISSON_CUDA = _HASH_CUDA + r"""
extern "C" __global__
void pcf_poisson(const float* __restrict__ lam, const unsigned int* __restrict__ meta,
                 float* __restrict__ out, unsigned int N) {
    unsigned int i = (unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (i >= N) return;
    float L = lam[i];
    unsigned int gidx = (meta[1] + i / meta[3]) * meta[4] + meta[2] + i % meta[3];
    unsigned int base = pcf_hash(gidx ^ meta[0]);
    unsigned int n = 0;
    float k;
    if (!(L > 0.0f)) {
        k = 0.0f;
    } else if (L < 10.0f) {
        float e = expf(-L), prod = 1.0f;
        k = -1.0f;
        do { k += 1.0f; prod *= pcf_uniform(base, n++); } while (prod > e && k < 1000.0f);
    } else {
        k = pcf_ptrs(L, base, 0u);
    }
    out[i] = k;
}
"""

EMULSION_CUDA = _HASH_CUDA + r"""
extern "C" __global__
void pcf_emulsion(const float* __restrict__ lam, const unsigned int* __restrict__ meta,
                  float* __restrict__ out, unsigned int N) {
    unsigned int i = (unsigned int)(blockDim.x * blockIdx.x + threadIdx.x);
    if (i >= N) return;
    float L = lam[i];
    unsigned int gidx = (meta[1] + i / meta[3]) * meta[4] + meta[2] + i % meta[3];
    unsigned int base = pcf_hash(gidx ^ meta[0]);
    float total = 0.0f;
    if (L > 160.0f) {
        total = pcf_ptrs(L, base, 1000000u);
    } else if (L > 0.0f) {
        int nseg = (int)ceilf(L * 0.1f);
        for (int j = 0; j < nseg; j++) {
            float mu = fminf(10.0f, L - 10.0f * (float)j);
            if (!(mu > 0.0f)) break;
            float u = pcf_uniform(base, (unsigned int)j);
            float p = expf(-mu), F = p;
            int k = 0;
            while (u > F && p > 1e-9f && k < 80) { k += 1; p *= mu / (float)k; F += p; }
            total += (float)k;
        }
    }
    out[i] = total;
}
"""

_CUDA_KERNELS: dict = {}


def iir_cols_cuda(x, sigma: float):
    import cupy as cp
    k = _CUDA_KERNELS.get("iir")
    if k is None:
        k = _CUDA_KERNELS["iir"] = cp.RawKernel(IIR_COLS_CUDA, "pcf_iir_cols")
    x = cp.ascontiguousarray(x, dtype=cp.float32)
    c = cp.asarray(modal_coeffs(sigma), dtype=cp.float32)
    H, W = int(x.shape[0]), int(x.shape[1])
    out = cp.empty((H, W), dtype=cp.float32)
    tpb = 256
    blocks = (W + tpb - 1) // tpb
    k((blocks,), (tpb,), (x, c, out, H, W))
    return out


def poisson_cuda(lam, key: int, origin=(0, 0, None), model: str = "emulsion"):
    import cupy as cp
    name = "pcf_emulsion" if model == "emulsion" else "pcf_poisson"
    k = _CUDA_KERNELS.get(name)
    if k is None:
        src = EMULSION_CUDA if model == "emulsion" else POISSON_CUDA
        k = _CUDA_KERNELS[name] = cp.RawKernel(src, name)
    shape = lam.shape
    h, w = (int(shape[0]), int(shape[1])) if len(shape) >= 2 else (1, int(shape[0]))
    y0, x0, wf = int(origin[0]), int(origin[1]), int(origin[2] or w)
    flat = cp.ascontiguousarray(lam.reshape(-1), dtype=cp.float32)
    meta = cp.asarray(np.array([key & 0xFFFFFFFF, y0, x0, w, wf], dtype=np.uint32))
    N = int(flat.size)
    out = cp.empty((N,), dtype=cp.float32)
    tpb = 256
    blocks = (N + tpb - 1) // tpb
    k((blocks,), (tpb,), (flat, meta, out, np.uint32(N)))
    return out.reshape(shape)

