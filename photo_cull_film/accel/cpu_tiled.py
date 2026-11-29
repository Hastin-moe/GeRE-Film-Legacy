# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""没有 MLX 时的后备：仍然是 spektrafilm 原版，只是把后半段分给多个进程。

原版各段的耗时（1.5MP 实测）：拍摄 9%、冲洗 29%、印放 20%、扫描 40%。冲洗里的颗粒用 numpy 的全局随机序列，
拍摄和冲洗里的大半径模糊已经是 numba 多线程，所以前两段在主进程里整图跑（结果与原版完全相同）；
印放、扫描是逐像素的光谱计算和 CAM16 色域压缩（单线程的 numpy／colour），按横条分给 N 个进程：
  印放：逐像素，不需要重叠；扫描：炫光模糊和锐化需要几行重叠，按它们的有效半径加上。
大数组用 multiprocessing.shared_memory 传，不经过 pickle；每个进程的 numba 线程数 = 核数 ÷ 进程数，避免超额订阅。
"""
from __future__ import annotations

import copy
import hashlib
import os
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context, shared_memory

import numpy as np

from .chroma_nr import clean_grain_residual_cpu, luma_usm_cpu
from .support import support_radius

_POOL = None
_POOL_N = 0
_W_SIM = {}                 # 进程内：参数哈希 → Simulator


def _init_worker(threads: int):
    os.environ["NUMBA_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"


def _pool(n: int):
    global _POOL, _POOL_N
    if _POOL is None or _POOL_N != n:
        if _POOL is not None:
            _POOL.shutdown(cancel_futures=True)
        threads = max(1, (os.cpu_count() or 2) // n)
        _POOL = ProcessPoolExecutor(n, mp_context=get_context("spawn"), initializer=_init_worker, initargs=(threads,))
        _POOL_N = n
    return _POOL


def _worker(key: str, params_blob: bytes, shm_in: str, shm_out: str, shape, a: int, b: int, r0: int, r1: int,
            usm_luma: tuple[float, float] = (0.0, 0.0)):
    from spektrafilm.runtime.process import Simulator
    from spektrafilm.runtime.topology import Tap
    sim = _W_SIM.get(key)
    if sim is None:
        _W_SIM.clear()
        sim = _W_SIM[key] = Simulator(pickle.loads(params_blob))
    si = shared_memory.SharedMemory(name=shm_in)
    so = shared_memory.SharedMemory(name=shm_out)
    try:
        src = np.ndarray(shape, dtype=np.float64, buffer=si.buf)
        dst = np.ndarray(shape, dtype=np.float64, buffer=so.buf)
        pp = sim._pipeline
        out = pp.process(np.array(src[a:b]), inject=Tap.CMY_FILM, collect=Tap.RGB_OUT)
        if usm_luma[0] > 0 and usm_luma[1] > 0:
            out = luma_usm_cpu(out, usm_luma[0], usm_luma[1], pp.io.output_color_space, pp.io.output_cctf_encoding)
        dst[r0:r1] = out[r0 - a:r1 - a]
    finally:
        si.close()
        so.close()
    return r1 - r0


def _filming_cmy_cpu(pp, image: np.ndarray, grain_chroma: float) -> np.ndarray:
    """CPU／暗房档前半段：当 grain_chroma < 1 且开启颗粒时，在 CMY 密度残差域做纯银盐分离（零图像边缘串色），
    曝光与 DIR 成色剂仍只算一次；grain_chroma = 1 或关颗粒时走原版逐位一致路径。"""
    from spektrafilm.runtime.topology import Tap
    img64 = np.asarray(image, dtype=np.float64)
    if float(grain_chroma) >= 0.999 or not pp.film_render.grain.active:
        return pp.process(img64, collect=Tap.CMY_FILM)
    log_raw = pp.process(img64, collect=Tap.LOG_E_FILM)
    fs = pp._filming_stage
    grain_cfg = fs._film_render.grain
    grain_cfg.active = False
    try:
        cmy_clean = fs.develop(log_raw)
    finally:
        grain_cfg.active = True
    from spektrafilm.model.grain import apply_grain as sf_apply_grain
    dc = np.asarray(pp.film.data.density_curves, dtype=np.float64)
    dc_norm = dc - np.nanmin(dc, axis=0)
    px_um = float(pp._resize_service.pixel_size_um)
    cmy_grain = sf_apply_grain(cmy_clean, px_um, grain_cfg, dc_norm, pp.film.data.density_curves_layers,
                               profile_type=pp.film.info.type, use_fast_stats=pp.settings.use_fast_stats)
    return clean_grain_residual_cpu(cmy_grain, cmy_clean, px_um, dc_norm, grain_chroma)


class CpuCleanSimulator:
    """单进程 CPU 模拟器包装：支持 grain_chroma < 1 纯银盐颗粒与亮度锐化（用于小图或单核暗房档）。"""
    def __init__(self, params, grain_chroma: float = 1.0, luma_sharpen: bool = False):
        from spektrafilm.runtime.process import Simulator
        from spektrafilm.runtime.topology import Tap  # noqa: F401
        self.grain_chroma = float(min(1.0, max(0.0, grain_chroma)))
        self.luma_sharpen = bool(luma_sharpen)
        self._usm = tuple(float(v) for v in params.scanner.unsharp_mask)
        work_params = copy.deepcopy(params) if (self.luma_sharpen and self._usm[0] > 0 and self._usm[1] > 0) else params
        if self.luma_sharpen and self._usm[0] > 0 and self._usm[1] > 0:
            work_params.scanner.unsharp_mask = (0.0, 0.0)
        self.sim = Simulator(work_params)
        _ = self.sim._pipeline
        self.timings: dict[str, float] = {}

    def process(self, image: np.ndarray) -> np.ndarray:
        from spektrafilm.runtime.topology import Tap
        pp = self.sim._pipeline
        cmy = _filming_cmy_cpu(pp, image, self.grain_chroma)
        out = pp.process(cmy, inject=Tap.CMY_FILM, collect=Tap.RGB_OUT)
        if self.luma_sharpen and self._usm[0] > 0 and self._usm[1] > 0:
            out = luma_usm_cpu(out, self._usm[0], self._usm[1], pp.io.output_color_space, pp.io.output_cctf_encoding)
        return out


class CpuTiledPipeline:
    def __init__(self, params, plan: dict | None = None, grain_chroma: float = 1.0, luma_sharpen: bool = False):
        from spektrafilm.runtime.process import Simulator
        from spektrafilm.runtime.topology import Tap  # noqa: F401  （没有就抛 ImportError，调用方退回原版）
        self.params = params
        self.plan = plan or {}
        self.grain_chroma = float(min(1.0, max(0.0, grain_chroma)))
        self.luma_sharpen = bool(luma_sharpen)
        self._usm = tuple(float(v) for v in params.scanner.unsharp_mask)
        self._use_luma_usm = bool(self.luma_sharpen and self._usm[0] > 0 and self._usm[1] > 0)
        work_params = copy.deepcopy(params) if self._use_luma_usm else params
        if self._use_luma_usm:
            work_params.scanner.unsharp_mask = (0.0, 0.0)
        self.sim = Simulator(work_params)
        _ = self.sim._pipeline
        self.blob = pickle.dumps(work_params)
        self.key = hashlib.sha1(self.blob).hexdigest()
        self.timings: dict[str, float] = {}

    def _scan_halo(self) -> int:
        p = self.sim._pipeline
        h = 0
        g = p.print_render.glare
        if not p.io.scan_film and g.active and g.percent > 0:
            h += support_radius(float(g.blur))
        usm_sigma = self._usm[0] if self._use_luma_usm else float(p.scanner.unsharp_mask[0])
        h += support_radius(float(p.scanner.lens_blur)) + support_radius(usm_sigma)
        return h + 2

    def process(self, image: np.ndarray) -> np.ndarray:
        from spektrafilm.runtime.topology import Tap
        self.timings = {}
        t0 = time.perf_counter()
        pp = self.sim._pipeline
        cmy = _filming_cmy_cpu(pp, image, self.grain_chroma)    # 拍摄＋冲洗（支持纯银盐残差分离）
        self.timings["filming"] = time.perf_counter() - t0
        usm_luma = self._usm if self._use_luma_usm else (0.0, 0.0)
        n = int(self.plan.get("cpu_workers") or max(1, (os.cpu_count() or 2) - 2))
        H = cmy.shape[0]
        if n <= 1 or H < 256:
            out = pp.process(cmy, inject=Tap.CMY_FILM, collect=Tap.RGB_OUT)
            if self._use_luma_usm:
                out = luma_usm_cpu(out, usm_luma[0], usm_luma[1], pp.io.output_color_space, pp.io.output_cctf_encoding)
            self.timings["print_scan"] = time.perf_counter() - t0 - self.timings["filming"]
            return out
        # 印放 → 扫描用的参考值（黑白点）在 printing.expose 里设置，worker 自己会算；这里只分条
        halo = self._scan_halo()
        shm_in = shared_memory.SharedMemory(create=True, size=cmy.nbytes)
        shm_out = shared_memory.SharedMemory(create=True, size=cmy.nbytes)
        try:
            np.ndarray(cmy.shape, dtype=np.float64, buffer=shm_in.buf)[:] = cmy
            # 条的大小：至少每个进程两条（负载均匀），同时按像素数封顶——原版印放、扫描每像素要 81 个波长的 float64 临时数组
            # （约 2 KB/像素），不封顶的话 60MP、8 个进程会同时占用约 20 GB
            W = cmy.shape[1]
            max_rows = max(16, int(self.plan.get("cpu_band_px") or (1 << 19)) // max(1, W))
            band = max(16, min(-(-H // (n * 2)), max_rows))
            jobs = []
            pool = _pool(n)
            for r0 in range(0, H, band):
                r1 = min(H, r0 + band)
                a, b = max(0, r0 - halo), min(H, r1 + halo)
                jobs.append(pool.submit(_worker, self.key, self.blob, shm_in.name, shm_out.name, cmy.shape, a, b, r0, r1, usm_luma))
            for j in jobs:
                j.result()
            out = np.array(np.ndarray(cmy.shape, dtype=np.float64, buffer=shm_out.buf))
        finally:
            shm_in.close(); shm_in.unlink()
            shm_out.close(); shm_out.unlink()
        self.timings["print_scan"] = time.perf_counter() - t0 - self.timings["filming"]
        self.timings["total"] = time.perf_counter() - t0
        return out
