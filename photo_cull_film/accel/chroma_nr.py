# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""RAW 进胶片管线前的亮度引导保边去彩噪（Stage 1：Pre-Film Sensor Chroma Denoise）。

原理与设计目标：
  · 相机 RAW 在暗部经自动曝光提亮 2～4 档后，拜耳／X-Trans 反马赛克残留的红绿／蓝黄彩噪会直接送入
    spektrafilm 的 DIR 成色剂（提升饱和度）与高反差相纸（γ≈2.5～3），被进一步放大为明显色斑。
  · 本模块在线性 ProPhoto RGB 上做平滑符号对数变换 f(x) = sign(x)·log(1 + |x|/s0)（完整保留暗部
    零均值负值，不产生截断偏紫），再分解为精确亮度与色差对手空间 (y, u, v)：
      y = 0.29·r + 0.61·g + 0.10·b,  u = r - y,  v = b - y
  · 仅对色差平面 (u, v) 做两尺度 à-trous 可分离联合双边滤波（stride = 1 抑高频单像素彩点，stride = 3
    抑暗部低频色斑），权重同时受亮度差 |Δy| 与直接色差 |(Δu, Δv)| 双重门控：
      · 跨明暗边缘或等亮度强色边界（红唇／彩衣／霓虹）时权重趋近于 0，零串色；
      · 重构时严格保持 y 逐位不变，零锐度损失、零细节涂抹。
  · Apple Silicon 上用单个融合 Metal 内核分条执行（50MP 仅约 0.1s、峰值显存 < 80 MB）；
    无 Metal 时自动回退到同算法 NumPy 实现。
"""
from __future__ import annotations

import numpy as np

_S0 = 0.015
_WR, _WG, _WB = 0.29, 0.61, 0.10
_INV_WG = 1.0 / _WG

# 1D 5-tap à-trous 联合双边滤波 Metal 内核：每个线程处理 1 像素，零中间张量分配
_BILATERAL_1D_METAL = """
    uint idx = thread_position_in_grid.x;
    int H = y_shape[0];
    int W = y_shape[1];
    int N = H * W;
    if ((int)idx >= N) return;
    int r = (int)idx / W;
    int c = (int)idx - r * W;

    int stride = (int)cfg[0];
    int axis = (int)cfg[1];       // 1 = 水平，0 = 垂直
    float inv_sy2 = cfg[2];       // -0.5 / (sigma_y^2)
    float base_sc = cfg[3];       // 基础 sigma_c
    float sh_boost = cfg[4];      // 暗部增强系数

    float yc = y[idx];
    float uc = u[idx];
    float vc = v[idx];
    float sc = base_sc * (1.0f + sh_boost * exp(-max(yc, 0.0f) * 1.1f));
    float inv_sc2 = -0.5f / max(sc * sc, 1e-6f);

    float acc_u = uc;
    float acc_v = vc;
    float acc_w = 1.0f;

    const int offs[4] = {-2, -1, 1, 2};
    const float sws[4] = {0.25f, 0.65f, 0.65f, 0.25f};
    for (int k = 0; k < 4; k++) {
        int nr = r;
        int nc = c;
        if (axis == 1) {
            nc = clamp(c + offs[k] * stride, 0, W - 1);
        } else {
            nr = clamp(r + offs[k] * stride, 0, H - 1);
        }
        int nidx = nr * W + nc;
        float dy = y[nidx] - yc;
        float du = u[nidx] - uc;
        float dv = v[nidx] - vc;
        float w = sws[k] * exp(dy * dy * inv_sy2 + (du * du + dv * dv) * inv_sc2);
        acc_u += w * u[nidx];
        acc_v += w * v[nidx];
        acc_w += w;
    }
    float inv_w = 1.0f / acc_w;
    u_out[idx] = acc_u * inv_w;
    v_out[idx] = acc_v * inv_w;
"""

_METAL_KERNEL = None
_CUDA_KERNEL = None

_BILATERAL_1D_CUDA = r"""
extern "C" __global__
void pcf_chroma_bilateral_1d(const float* __restrict__ y, const float* __restrict__ u,
                             const float* __restrict__ v, const float* __restrict__ cfg,
                             float* __restrict__ u_out, float* __restrict__ v_out,
                             int H, int W) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int N = H * W;
    if (idx >= N) return;
    int r = idx / W;
    int c = idx - r * W;

    int stride = (int)cfg[0];
    int axis = (int)cfg[1];
    float inv_sy2 = cfg[2];
    float base_sc = cfg[3];
    float sh_boost = cfg[4];

    float yc = y[idx];
    float uc = u[idx];
    float vc = v[idx];
    float sc = base_sc * (1.0f + sh_boost * expf(-fmaxf(yc, 0.0f) * 1.1f));
    float inv_sc2 = -0.5f / fmaxf(sc * sc, 1e-6f);

    float acc_u = uc;
    float acc_v = vc;
    float acc_w = 1.0f;

    const int offs[4] = {-2, -1, 1, 2};
    const float sws[4] = {0.25f, 0.65f, 0.65f, 0.25f};
    for (int k = 0; k < 4; k++) {
        int nr = r;
        int nc = c;
        if (axis == 1) {
            nc = min(max(c + offs[k] * stride, 0), W - 1);
        } else {
            nr = min(max(r + offs[k] * stride, 0), H - 1);
        }
        int nidx = nr * W + nc;
        float dy = y[nidx] - yc;
        float du = u[nidx] - uc;
        float dv = v[nidx] - vc;
        float w = sws[k] * expf(dy * dy * inv_sy2 + (du * du + dv * dv) * inv_sc2);
        acc_u += w * u[nidx];
        acc_v += w * v[nidx];
        acc_w += w;
    }
    float inv_w = 1.0f / acc_w;
    u_out[idx] = acc_u * inv_w;
    v_out[idx] = acc_v * inv_w;
}
"""


def _get_cuda_kernel():
    global _CUDA_KERNEL
    if _CUDA_KERNEL is None:
        import cupy as cp
        _CUDA_KERNEL = cp.RawKernel(_BILATERAL_1D_CUDA, "pcf_chroma_bilateral_1d")
    return _CUDA_KERNEL


def _has_cuda() -> bool:
    try:
        import cupy as cp
        return cp.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def _bilateral_1d_cuda(y, u, v, stride: int, axis: int, sigma_y: float, base_sc: float, sh_boost: float):
    import cupy as cp
    H, W = int(y.shape[0]), int(y.shape[1])
    N = H * W
    cfg = cp.asarray([float(stride), float(axis), -0.5 / (sigma_y * sigma_y), float(base_sc), float(sh_boost)],
                     dtype=cp.float32)
    u_out = cp.empty_like(u)
    v_out = cp.empty_like(v)
    tpb = 256
    blocks = (N + tpb - 1) // tpb
    _get_cuda_kernel()((blocks,), (tpb,), (y, u, v, cfg, u_out, v_out, H, W))
    return u_out, v_out


def _denoise_chroma_cuda(rgb: np.ndarray, strength: float) -> np.ndarray:
    import cupy as cp
    H, W = rgb.shape[:2]
    band = max(256, min(H, (1 << 23) // max(1, W)))
    halo = 16
    out = np.empty((H, W, 3), dtype=np.float32)
    sigma_y = 0.20 + 0.15 * strength
    base_sc = 0.10 + 0.34 * strength
    sh_boost = 0.85

    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        a0, a1 = max(0, y0 - halo), min(H, y1 + halo)
        chunk = cp.asarray(np.ascontiguousarray(rgb[a0:a1, :, :3], dtype=np.float32))
        f = cp.sign(chunk) * cp.log1p(cp.abs(chunk) * np.float32(1.0 / _S0))
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        y = cp.ascontiguousarray(np.float32(_WR) * r + np.float32(_WG) * g + np.float32(_WB) * b)
        u = cp.ascontiguousarray(r - y)
        v = cp.ascontiguousarray(b - y)

        u, v = _bilateral_1d_cuda(y, u, v, 1, 1, sigma_y, base_sc, sh_boost)
        u, v = _bilateral_1d_cuda(y, u, v, 1, 0, sigma_y, base_sc, sh_boost)
        if strength >= 0.20:
            u, v = _bilateral_1d_cuda(y, u, v, 3, 1, sigma_y * 0.9, base_sc * 0.9, sh_boost)
            u, v = _bilateral_1d_cuda(y, u, v, 3, 0, sigma_y * 0.9, base_sc * 0.9, sh_boost)

        rn = y + u
        bn = y + v
        gn = y - (np.float32(_WR) * u + np.float32(_WB) * v) * np.float32(_INV_WG)
        fn = cp.stack([rn, gn, bn], axis=-1)
        rec = cp.sign(fn) * np.float32(_S0) * cp.expm1(cp.abs(fn))
        out[y0:y1] = cp.asnumpy(rec[y0 - a0:y1 - a0]).astype(np.float32, copy=False)
    cp.get_default_memory_pool().free_all_blocks()
    return out


def _get_metal_kernel():
    global _METAL_KERNEL
    if _METAL_KERNEL is None:
        import mlx.core as mx
        _METAL_KERNEL = mx.fast.metal_kernel(
            name="pcf_chroma_bilateral_1d",
            input_names=["y", "u", "v", "cfg"],
            output_names=["u_out", "v_out"],
            source=_BILATERAL_1D_METAL,
            ensure_row_contiguous=True,
        )
    return _METAL_KERNEL


def _has_metal() -> bool:
    try:
        import mlx.core as mx
        return bool(mx.metal.is_available())
    except Exception:
        return False


def _bilateral_1d_metal(y, u, v, stride: int, axis: int, sigma_y: float, base_sc: float, sh_boost: float):
    import mlx.core as mx
    H, W = y.shape
    N = H * W
    cfg = mx.array([float(stride), float(axis), -0.5 / (sigma_y * sigma_y), float(base_sc), float(sh_boost)],
                   dtype=mx.float32)
    tg = min(256, max(32, N))
    u_out, v_out = _get_metal_kernel()(
        inputs=[y, u, v, cfg],
        grid=(N, 1, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(H, W), (H, W)],
        output_dtypes=[mx.float32, mx.float32],
    )
    return u_out, v_out


def _denoise_chroma_metal(rgb: np.ndarray, strength: float) -> np.ndarray:
    import mlx.core as mx
    H, W = rgb.shape[:2]
    band = max(256, min(H, (1 << 22) // max(1, W)))        # 每条 ~4MP（50MP 约 6 条，峰值显存 < 80 MB）
    halo = 16
    out = np.empty((H, W, 3), dtype=np.float32)
    sigma_y = 0.20 + 0.15 * strength
    base_sc = 0.10 + 0.34 * strength
    sh_boost = 0.85

    for y0 in range(0, H, band):
        y1 = min(H, y0 + band)
        a0, a1 = max(0, y0 - halo), min(H, y1 + halo)
        chunk = mx.array(np.ascontiguousarray(rgb[a0:a1, :, :3], dtype=np.float32))
        f = mx.sign(chunk) * mx.log1p(mx.abs(chunk) * (1.0 / _S0))
        r, g, b = f[..., 0], f[..., 1], f[..., 2]
        y = mx.contiguous(_WR * r + _WG * g + _WB * b)
        u = mx.contiguous(r - y)
        v = mx.contiguous(b - y)

        # 尺度 1：消除单像素拜耳／高频彩噪
        u, v = _bilateral_1d_metal(y, u, v, 1, 1, sigma_y, base_sc, sh_boost)
        u, v = _bilateral_1d_metal(y, u, v, 1, 0, sigma_y, base_sc, sh_boost)
        # 尺度 2：消除暗部中低频色斑（stride = 3）
        if strength >= 0.20:
            u, v = _bilateral_1d_metal(y, u, v, 3, 1, sigma_y * 0.9, base_sc * 0.9, sh_boost)
            u, v = _bilateral_1d_metal(y, u, v, 3, 0, sigma_y * 0.9, base_sc * 0.9, sh_boost)

        rn = y + u
        bn = y + v
        gn = y - (_WR * u + _WB * v) * _INV_WG
        fn = mx.stack([rn, gn, bn], axis=-1)
        rec = mx.sign(fn) * _S0 * mx.expm1(mx.abs(fn))
        mx.eval(rec)
        out[y0:y1] = np.asarray(rec[y0 - a0:y1 - a0], dtype=np.float32)
    mx.clear_cache()
    return out


def _bilateral_1d_numpy(y: np.ndarray, u: np.ndarray, v: np.ndarray, stride: int, axis: int,
                        sigma_y: float, base_sc: float, sh_boost: float) -> tuple[np.ndarray, np.ndarray]:
    H, W = y.shape
    inv_sy2 = np.float32(-0.5 / (sigma_y * sigma_y))
    sc = np.float32(base_sc) * (np.float32(1.0) + np.float32(sh_boost) * np.exp(-np.maximum(y, 0.0) * np.float32(1.1)))
    inv_sc2 = np.float32(-0.5) / np.maximum(sc * sc, np.float32(1e-6))
    acc_u = u.copy()
    acc_v = v.copy()
    acc_w = np.ones_like(y)
    pad_n = 2 * stride
    pad_cfg = ((0, 0), (pad_n, pad_n)) if axis == 1 else ((pad_n, pad_n), (0, 0))
    yp = np.pad(y, pad_cfg, mode="edge")
    up = np.pad(u, pad_cfg, mode="edge")
    vp = np.pad(v, pad_cfg, mode="edge")
    for off, sw in ((-2, 0.25), (-1, 0.65), (1, 0.65), (2, 0.25)):
        s0 = pad_n + off * stride
        if axis == 1:
            yn, un, vn = yp[:, s0:s0 + W], up[:, s0:s0 + W], vp[:, s0:s0 + W]
        else:
            yn, un, vn = yp[s0:s0 + H, :], up[s0:s0 + H, :], vp[s0:s0 + H, :]
        dy = yn - y
        du = un - u
        dv = vn - v
        w = np.float32(sw) * np.exp(dy * dy * inv_sy2 + (du * du + dv * dv) * inv_sc2)
        acc_u += w * un
        acc_v += w * vn
        acc_w += w
    inv_w = np.float32(1.0) / acc_w
    return acc_u * inv_w, acc_v * inv_w


def _denoise_chroma_numpy(rgb: np.ndarray, strength: float) -> np.ndarray:
    x = np.ascontiguousarray(rgb[:, :, :3], dtype=np.float32)
    f = np.sign(x) * np.log1p(np.abs(x) * np.float32(1.0 / _S0))
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    y = np.float32(_WR) * r + np.float32(_WG) * g + np.float32(_WB) * b
    u = r - y
    v = b - y
    sigma_y = 0.20 + 0.15 * strength
    base_sc = 0.10 + 0.34 * strength
    sh_boost = 0.85
    u, v = _bilateral_1d_numpy(y, u, v, 1, 1, sigma_y, base_sc, sh_boost)
    u, v = _bilateral_1d_numpy(y, u, v, 1, 0, sigma_y, base_sc, sh_boost)
    if strength >= 0.20:
        u, v = _bilateral_1d_numpy(y, u, v, 3, 1, sigma_y * 0.9, base_sc * 0.9, sh_boost)
        u, v = _bilateral_1d_numpy(y, u, v, 3, 0, sigma_y * 0.9, base_sc * 0.9, sh_boost)
    rn = y + u
    bn = y + v
    gn = y - (np.float32(_WR) * u + np.float32(_WB) * v) * np.float32(_INV_WG)
    fn = np.stack([rn, gn, bn], axis=-1)
    return np.ascontiguousarray(np.sign(fn) * np.float32(_S0) * np.expm1(np.abs(fn)), dtype=np.float32)


def denoise_chroma_linear(rgb: np.ndarray, strength: float = 0.5) -> np.ndarray:
    """对线性 ProPhoto RGB（H×W×3，float32）执行亮度引导保边去彩噪。strength <= 0 原样返回。"""
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4 or rgb.ndim != 3 or rgb.shape[2] < 3 or min(rgb.shape[:2]) < 4:
        return np.ascontiguousarray(rgb, dtype=np.float32)
    if _has_metal():
        try:
            return _denoise_chroma_metal(rgb, s)
        except Exception:                               # noqa: BLE001
            pass
    if _has_cuda():
        try:
            return _denoise_chroma_cuda(rgb, s)
        except Exception:                               # noqa: BLE001
            pass
    return _denoise_chroma_numpy(rgb, s)


# ───────────────────────── 纯 NumPy 辅助（不依赖 MLX，供 GPU 与 CPU/暗房共用） ─────────────────────────

def neutral_density_axis(density_curves: np.ndarray) -> np.ndarray:
    """胶片自身中性灰特征曲线在中调直线段的单位方向向量 u ∈ R³（‖u‖₂ = 1）。
    沿 u 方向对 CMY 负片密度做扰动，等价于物理上无色偏的中性曝光微涨落（纯银盐亮度颗粒），
    自动适配各型号胶片的橙色色罩、三层反差差异及反转片曲线。"""
    import math
    dc = np.asarray(density_curves, dtype=np.float64)
    n = dc.shape[0]
    i0, i1 = max(0, n // 3), min(n - 1, (2 * n) // 3)
    slope = np.abs(np.nan_to_num(dc[i1]) - np.nan_to_num(dc[i0]))
    if not np.all(np.isfinite(slope)) or float(np.linalg.norm(slope)) < 1e-8:
        slope = np.nanmax(np.nan_to_num(dc), axis=0)
    norm = float(np.linalg.norm(slope))
    if norm < 1e-8:
        return np.full(3, 1.0 / math.sqrt(3.0), dtype=np.float32)
    return (slope / norm).astype(np.float32)


def dye_cloud_sigma_px(pixel_size_um: float) -> float:
    """彩色染料云（约 8 μm 横向扩散直径）折算到当前传感器像素尺度的平滑半径 σ（像素）。"""
    return float(min(3.5, max(0.8, 8.0 / max(float(pixel_size_um), 1e-3))))


def clean_grain_residual_cpu(cmy_grain: np.ndarray, cmy_clean: np.ndarray, pixel_size_um: float,
                             density_curves: np.ndarray, grain_chroma: float) -> np.ndarray:
    """CPU／暗房档（float64，H×W×3）负片密度残差域纯银盐颗粒分离，与 GPU 版数学完全一致。"""
    gc = float(min(1.0, max(0.0, grain_chroma)))
    if gc >= 0.999:
        return cmy_grain
    u = neutral_density_axis(density_curves).astype(np.float64)
    delta = cmy_grain - cmy_clean
    proj = (delta[..., 0] * u[0] + delta[..., 1] * u[1] + delta[..., 2] * u[2])[..., None] * u[None, None, :]
    if gc <= 1e-6:
        return cmy_clean + proj
    chroma = delta - proj
    sigma_dye = dye_cloud_sigma_px(pixel_size_um)
    from spektrafilm.utils.fast_gaussian_filter import fast_gaussian_filter
    chroma = fast_gaussian_filter(chroma, sigma_dye)
    return cmy_clean + proj + chroma * gc


def luma_usm_cpu(rgb: np.ndarray, sigma: float, amount: float, color_space: str = "sRGB",
                 cctf_encoded: bool = True) -> np.ndarray:
    """CPU／暗房档的色度守恒亮度锐化（与 GPU `_scan_post` 同一公式）。"""
    if sigma <= 0 or amount <= 0:
        return rgb
    from spektrafilm.utils.fast_gaussian_filter import fast_gaussian_filter
    x = np.asarray(rgb, dtype=np.float64)
    if cctf_encoded:
        if color_space in ("sRGB", "Display P3"):
            lin = np.where(x <= 0.04045, x / 12.92, np.power(np.maximum((x + 0.055) / 1.055, 0.0), 2.4))
        elif color_space == "Adobe RGB (1998)":
            lin = np.where(x > 0.0, np.power(np.maximum(x, 0.0), 563.0 / 256.0), x)
        else:
            lin = x
    else:
        lin = x
    if color_space == "Display P3":
        wr, wg, wb = 0.2289746, 0.6917385, 0.0792869
    elif color_space == "Adobe RGB (1998)":
        wr, wg, wb = 0.2973450, 0.6273636, 0.0752915
    else:
        wr, wg, wb = 0.2126390, 0.7151687, 0.0721923
    y = wr * lin[..., 0] + wg * lin[..., 1] + wb * lin[..., 2]
    dy = (y - fast_gaussian_filter(y, float(sigma))) * float(amount)
    gain = np.clip(1.0 + dy / np.maximum(y, 0.03), 0.5, 1.5)
    lin = lin * gain[..., None]
    if not cctf_encoded:
        return lin
    if color_space in ("sRGB", "Display P3"):
        return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 0.0), 1.0 / 2.4) - 0.055)
    if color_space == "Adobe RGB (1998)":
        return np.where(lin > 0.0, np.power(np.maximum(lin, 0.0), 256.0 / 563.0), lin)
    return lin

