# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""GPU 版 spektrafilm 管线。

做法：照常建 spektrafilm 的 SimulationPipeline（拿到全部常数：曲线、光谱、滤色后的光源、中灰归一化、预闪、tc_lut、
黑白点参数……，这些都和图像大小无关、算一次就行），然后按同样的拓扑逐阶段在 GPU 上做每张图的计算：

  预处理（自动曝光）→ 负片曝光 → 负片冲洗（成色剂、颗粒）→ 印放曝光 → 相纸冲洗 → 扫描（眩光、色域压缩、锐化、sRGB）
  反转片：负片冲洗 → 扫描

逐像素的阶段按行分块（块大小由硬件配置决定），这样光谱计算的 81 个波长的临时数组不会撑爆内存；
模糊（按行/列可分离）在整个平面上做，没有接缝问题。分块只是为了内存，结果和不分块完全一样（测试里会检查）。

本程序界面用不到、默认也关闭的几项（裁切/放大、sRGB／Display P3／Adobe RGB 以外的输出、非 CAM16/off 的色域压缩算法）
遇到时自动在那一步退回 spektrafilm 原版的 CPU 实现，结果不受影响，只是那一步慢。
"""
from __future__ import annotations

import threading
import time
from contextlib import contextmanager

import mlx.core as mx
import numpy as np

from . import mx_ops as O
from .diffusion import apply as apply_diffusion
from .fastlut import DEFAULT_SIZE as LUT_SIZE
from .fastlut import Lut3D
from .fastlut import domain as lut_domain
from .grain import apply_grain

LN10 = float(np.log(10.0))
_GPU_LOCK = threading.Lock()     # 预览、导出、校准可能在不同线程：同一时间只让一张图用 GPU


class Unsupported(Exception):
    """这组参数 GPU 版没有实现，调用方应改用原版 Simulator。"""


class GpuSimulator:
    def __init__(self, params, band_px: int = 1 << 20, grain_model: str = "emulsion", fast_lut: bool = False,
                 grain_chroma: float = 1.0, luma_sharpen: bool = False):
        from spektrafilm.runtime.pipeline import SimulationPipeline
        self.params = params
        self.fast_lut = bool(fast_lut)  # 体育纪实档「极速近似」：后半段逐像素部分用 3D 查找表（accel/fastlut.py）
        self._lut = None                # Lut3D：第一次用时建，之后这个模拟器一直复用
        self.grain_model = "classic" if grain_model == "classic" else "emulsion"
        self.grain_chroma = float(min(1.0, max(0.0, grain_chroma)))
        self.luma_sharpen = bool(luma_sharpen)
        self.origin = None            # 放大查看（局部渲染）时：(y0, x0, 全图宽)，随机数按全图坐标取
        self.pipe = SimulationPipeline(params)
        self.band_px = int(max(1 << 16, band_px))
        self.timings: dict = {}
        self.fallbacks: list[str] = []
        pp = self.pipe
        if pp.io.crop or pp.io.upscale_factor != 1.0:
            raise Unsupported("crop/upscale")
        if pp.io.input_cctf_decoding:
            raise Unsupported("input cctf decoding")
        if pp.settings.rgb_to_raw_method != "hanatos2025":
            raise Unsupported("rgb_to_raw_method")
        self._prep_filming()
        self._prep_develop()
        if not pp.io.scan_film:
            self._prep_printing()
        self._prep_scanning()

    # ───────────────────────── 常数 ─────────────────────────

    def _prep_filming(self):
        import colour
        from spektrafilm.model.color_filters import compute_band_pass_filter
        from spektrafilm.model.illuminants import standard_illuminant
        from spektrafilm.utils.spectral_upsampling import _illuminant_to_xy
        pp = self.pipe
        film, cam = pp.film, pp.camera
        # 和 FilmingStage._rgb_to_film_raw 相同的感光度（含 UV/IR 滤镜）
        sens = np.nan_to_num(10 ** film.data.log_sensitivity)
        if cam.filter_uv[0] > 0 or cam.filter_ir[0] > 0:
            illuminant = standard_illuminant(film.info.reference_illuminant)
            bp = np.tile(compute_band_pass_filter(cam.filter_uv, cam.filter_ir)[:, None], (1, 3))
            norm = np.sum(sens * bp * illuminant[:, None], axis=0) / np.sum(sens * illuminant[:, None], axis=0)
            sens = sens * (bp / norm)
        self.tc_lut = O.CubicLut2D(pp._lut_service.get_filming_tc_lut(sens))
        illu_xy = _illuminant_to_xy(film.info.reference_illuminant)
        # _rgb_to_tc_b：RGB → XYZ（CAT16 适应到参考光源），不做 cctf 时是线性的
        self.M_in = np.asarray(colour.RGB_to_XYZ(np.eye(3), colourspace=pp.io.input_color_space, apply_cctf_decoding=False,
                                                 illuminant=illu_xy, chromatic_adaptation_transform="CAT16")).T
        self.bw_film = np.asarray(pp._color_reference_service.black_white_filming_exposure_correction(), dtype=np.float64)

    def _prep_develop(self):
        from spektrafilm.model.couplers import compute_density_curves_before_dir_couplers, compute_dir_couplers_matrix
        pp = self.pipe
        film, fr = pp.film, pp.film_render
        dc = np.asarray(film.data.density_curves, dtype=np.float64)
        self.dc_norm = dc - np.nanmin(dc, axis=0)
        gamma = np.broadcast_to(np.asarray(fr.density_curve_gamma, dtype=np.float64), (3,))
        self.le_axis = np.asarray(film.data.log_exposure, dtype=np.float64)[:, None] / gamma[None, :]
        self.develop_axis = O.UniformAxis(self.le_axis, self.dc_norm)
        self.positive = film.info.type == "positive"
        dirc = fr.dir_couplers
        if dirc.active:
            M = compute_dir_couplers_matrix(dirc) * dirc.amount
            self.couplers_M = M
            dc0 = compute_density_curves_before_dir_couplers(self.dc_norm, film.data.log_exposure, M, positive=self.positive)
            self.couplers_axis = O.UniformAxis(self.le_axis, dc0)
            self.couplers_dmax = np.nanmax(self.dc_norm, axis=0)

    def _prep_printing(self):
        from spektrafilm.model.develop import compute_density_spectral  # noqa: F401  (文档：下面是它的逐像素版)
        from spektrafilm.model.illuminants import standard_illuminant
        from spektrafilm.utils.morph_curves import apply_print_curves_morph
        pp = self.pipe
        ps = pp._printing_stage
        film, prt, enl = pp.film, pp.print, pp.enlarger
        # 和 PrintingStage.expose 一样，先算相纸黑、白参考（黑白点校正会用到）
        cmy_black = np.zeros((1, 1, 3)) - np.array(pp.film_render.grain.density_min)
        cmy_white = np.nanmax(film.data.density_curves, axis=0)[None, None, :]
        crs = pp._color_reference_service
        crs.log_raw_print_black = ps._film_cmy_to_print_log_raw(cmy_black)
        crs.log_raw_print_white = ps._film_cmy_to_print_log_raw(cmy_white)
        # _film_cmy_to_print_log_raw 的常数
        sens = np.nan_to_num(10 ** prt.data.log_sensitivity)
        light_source = standard_illuminant(enl.illuminant)
        illum = pp._enlarger_service.enlarger_filtered_illuminant(light_source)
        factor = np.asarray(ps._compute_exposure_factor_midgray(sens, illum), dtype=np.float64).reshape(-1)
        preflash = np.asarray(ps._compute_raw_preflash(light_source, sens), dtype=np.float64).reshape(-1)
        self.print_spec = _Spectral(film.data.channel_density, film.data.base_density, illum[:, None] * sens)
        self.print_factor = np.broadcast_to(factor, (3,)).copy()
        self.print_preflash = np.broadcast_to(preflash, (3,)).copy()
        bwp = crs.black_white_printing_exposure_correction()          # 原版在某些分支返回 None（等于不校正）
        bwp = 1.0 if bwp is None else float(np.asarray(bwp, dtype=np.float64).reshape(-1)[0])
        self.print_scale = float(enl.print_exposure) * bwp
        dcm = apply_print_curves_morph(prt.data.log_exposure, prt.data.density_curves_model,
                                       pp.print_render.density_curves_morph, profile_type=prt.info.type)
        self.print_axis = O.UniformAxis(np.asarray(prt.data.log_exposure, dtype=np.float64), np.asarray(dcm, dtype=np.float64))

    def _prep_scanning(self):
        import colour
        from opt_einsum import contract
        from spektrafilm.config import STANDARD_OBSERVER_CMFS
        from spektrafilm.model.illuminants import standard_illuminant
        pp = self.pipe
        io = pp.io
        if io.scan_film:
            prof, glare = pp.film, None
        else:
            prof, glare = pp.print, pp.print_render.glare
        scan_illum = standard_illuminant(prof.info.viewing_illuminant)
        cmfs = np.asarray(STANDARD_OBSERVER_CMFS[:], dtype=np.float64)
        normalization = np.sum(scan_illum * cmfs[:, 1], axis=0)
        self.scan_spec = _Spectral(prof.data.channel_density, prof.data.base_density,
                                   scan_illum[:, None] * cmfs / normalization)
        illuminant_xyz = contract("k,kl->l", scan_illum, cmfs) / normalization
        self.illuminant_xyz = illuminant_xyz
        illuminant_xy = colour.XYZ_to_xy(illuminant_xyz)
        self.M_out = np.asarray(colour.XYZ_to_RGB(np.eye(3), colourspace=io.output_color_space,
                                                  apply_cctf_encoding=False, illuminant=illuminant_xy)).T
        self.glare = glare if (glare is not None and glare.active and glare.percent > 0) else None
        # 黑白点校正：y → clip(m·y + q, 0, 1)
        crs = pp._color_reference_service
        self.bw_xyz = None
        if (crs._black_correction or crs._white_correction) and not (io.scan_film and pp.film.info.type == "negative"):
            if not io.scan_film:
                crs.black_white_printing_exposure_correction()       # 更新黑白参考（原版在印放曝光时做）
            f, _ = crs._correction_fucntion()
            cells = dict(zip(f.__code__.co_freevars, (c.cell_contents for c in f.__closure__ or ())))
            self.bw_xyz = (float(np.asarray(cells["m"]).reshape(-1)[0]), float(np.asarray(cells["q"]).reshape(-1)[0]))
        spec = io.output_gamut_compress
        self.compress_algo = spec.algorithm
        self.compressor = O.Cam16UcsCompressor(spec, io.output_color_space) if spec.algorithm == "cam16ucs" else None

    # ───────────────────────── 运行 ─────────────────────────

    @contextmanager
    def _t(self, name):
        t0 = time.perf_counter()
        yield
        self.timings[name] = self.timings.get(name, 0.0) + time.perf_counter() - t0

    def _banded(self, fn, *planes: mx.array) -> mx.array:
        """把逐像素函数 fn 分块做，结果拼回整图。planes 都是 (C, H, W)。

        先把每个平面展平成 (C, H·W)，再切成固定长度 band_px 的块（最后一块补零到同样长度，算完丢掉补的部分）。
        这样不管图多大，fn 里的函数看到的都是同一种形状——编译过的函数（mx.compile）整个运行期间只需编译一次。
        fn 必须是逐像素的（输出第 i 个像素只取决于输入第 i 个像素），所以分块不改变结果。"""
        C0, H, W = planes[0].shape
        N = H * W
        L = int(self.band_px)
        flats = [p.reshape(p.shape[0], N) for p in planes]
        outs = []
        for a in range(0, N, L):
            b = min(N, a + L)
            chunk = [f[:, a:b] for f in flats]
            if b - a < L and N > L:                       # 只有一块时不补（小图，形状本来就各不相同）
                chunk = [mx.pad(c, [(0, 0), (0, L - (b - a))]) for c in chunk]
            o = fn(*chunk)
            if o.shape[1] != b - a:
                o = o[:, : b - a]
            mx.eval(o)
            outs.append(o)
        out = outs[0] if len(outs) == 1 else mx.concatenate(outs, axis=1)
        return out.reshape(out.shape[0], H, W)

    def process(self, image) -> np.ndarray:
        """和 spektrafilm Simulator.process 一样：线性输入 H×W×3 → 输出 H×W×3（float32）。"""
        with _GPU_LOCK:
            try:
                return self._process(image)
            finally:
                mx.clear_cache()                       # 大图算完把 MLX 的缓存还给系统（照片工具主程序也要内存）

    def _process(self, image) -> np.ndarray:
        self.timings.clear()
        self.fallbacks = []
        t_all = time.perf_counter()
        cmy = self._film_half(image)
        out = self._print_half(cmy)
        self.timings["total"] = time.perf_counter() - t_all
        return out

    def process_film(self, image) -> mx.array:
        """只做前半段（预处理 → 负片曝光 → 冲洗，含颗粒），返回负片 CMY 密度（GPU 上的平面数组）。预览缓存用。"""
        with _GPU_LOCK:
            self.timings.clear()
            self.fallbacks = []
            return self._film_half(image)

    def process_film_clean(self, image) -> mx.array:
        """前半段，但不加颗粒：预处理 → 负片曝光 → 冲洗（特性曲线、DIR 成色剂）。
        颗粒拆成单独一步（apply_grain_stage），只改颗粒设置时可以复用这一步的结果。"""
        with _GPU_LOCK:
            self.timings.clear()
            self.fallbacks = []
            return self._film_half(image, grain=False)

    def apply_grain_stage(self, cmy_clean: mx.array, shape_hw: tuple[int, int]) -> mx.array:
        """在不含颗粒的负片密度上加颗粒（和整条做时的结果逐位相同）。shape_hw 是整张图的尺寸（决定像素大小）。"""
        with _GPU_LOCK:
            pp = self.pipe
            H, W = shape_hw
            pixel_size_um = pp.camera.film_format_mm * 1000 / max(H, W)
            pp._resize_service.pixel_size_um = pixel_size_um
            with self._t("filming.grain"):
                out = apply_grain(cmy_clean, pixel_size_um, pp.film_render.grain, self.dc_norm,
                                  pp.film.data.density_curves_layers, self.positive, self.grain_model,
                                  self.origin, grain_chroma=self.grain_chroma)
                mx.eval(out)
            return out

    def process_from_film(self, cmy: mx.array, shape_hw: tuple[int, int]) -> np.ndarray:
        """从负片 CMY 密度接着做后半段（印放 → 相纸冲洗 → 扫描）。只改了相纸、放大机、扫描设置时，预览用它跳过前半段。"""
        with _GPU_LOCK:
            try:
                self.timings.clear()
                self.fallbacks = []
                t_all = time.perf_counter()
                H, W = shape_hw
                self.pipe._resize_service.pixel_size_um = self.pipe.camera.film_format_mm * 1000 / max(H, W)
                out = self._print_half(cmy)
                self.timings["total"] = time.perf_counter() - t_all
                return out
            finally:
                mx.clear_cache()

    def _film_half(self, image, grain: bool = True, scale: float | None = None,
                   pixel_size_um: float | None = None) -> mx.array:
        """scale、pixel_size_um 不给时按这张图算（自动曝光、像素尺寸）；局部渲染时由调用方按整张图给出。"""
        pp = self.pipe
        img = np.asarray(image)[:, :, 0:3]
        if img.dtype != np.float32:
            img = img.astype(np.float32)
        H, W = img.shape[:2]
        with self._t("preprocess"):
            if scale is None:
                scale = self._auto_exposure(img)
            if pixel_size_um is None:
                pixel_size_um = pp.camera.film_format_mm * 1000 / max(H, W)
            pp._resize_service.pixel_size_um = pixel_size_um
            x = mx.contiguous(mx.transpose(mx.array(img), (2, 0, 1)))
            mx.eval(x)
        with self._t("filming.expose"):
            x = self._expose(x, scale, pixel_size_um)
            mx.eval(x)
        with self._t("filming.develop"):
            x = self._develop(x, pixel_size_um)
            mx.eval(x)
        if grain:
            with self._t("filming.grain"):
                x = apply_grain(x, pixel_size_um, pp.film_render.grain, self.dc_norm, pp.film.data.density_curves_layers,
                                self.positive, self.grain_model, self.origin, grain_chroma=self.grain_chroma)
                mx.eval(x)
        return x

    # ───────────────────────── 局部渲染（放大查看） ─────────────────────────

    def region_halo(self, H: int, W: int) -> int:
        """局部渲染要在四周多算的宽度（像素）：整条管线里所有空间运算的有效半径之和。
        每个模糊取「冲激响应尾部 < 1e-7」的半径（support.support_radius，FIR 就是核半径）；串联的模糊半径相加。"""
        from .support import support_radius
        from spektrafilm.utils.fast_gaussian_filter import _EXPONENTIAL_GAUSSIAN_FITS
        pp = self.pipe
        px = pp.camera.film_format_mm * 1000 / max(H, W)
        exp_max = max(r for _, r in _EXPONENTIAL_GAUSSIAN_FITS[3])
        if pp.camera.diffusion_filter.active:              # 柔光镜是整图 FFT（半径受短边限制）：局部渲染退回整张
            return max(H, W)
        r = 0
        hal = pp.film_render.halation
        if hal.active:
            sc = float(hal.scatter_spatial_scale) / px
            r += max(support_radius(float(max(hal.scatter_core_um)) * sc),
                     support_radius(float(max(hal.scatter_tail_um)) * sc * exp_max))
            sh = float(max(hal.halation_first_sigma_um)) * float(hal.halation_spatial_scale) / px
            r += support_radius(sh * np.sqrt(max(1, int(hal.halation_n_bounces))))
        if pp.camera.lens_blur_um > 0:
            r += support_radius(pp.camera.lens_blur_um / px)
        dirc = pp.film_render.dir_couplers
        if dirc.active and dirc.diffusion_size_um > 0:
            r += max(support_radius(dirc.diffusion_size_um / px), support_radius(dirc.diffusion_tail_um / px * exp_max))
        return int(r) + self.region_halo_back(H, W)

    def region_halo_back(self, H: int, W: int) -> int:
        """后半段（颗粒 → 印放 → 相纸 → 扫描）的重叠边：颗粒里的小模糊、眩光模糊、扫描模糊和锐化。通常十几像素。"""
        from .grain import grain_halo
        from .support import support_radius
        pp = self.pipe
        px = pp.camera.film_format_mm * 1000 / max(H, W)
        r = grain_halo(px, pp.film_render.grain, pp.film.data.density_curves_layers, grain_chroma=self.grain_chroma)
        if self.glare is not None:
            r += support_radius(float(self.glare.blur))
        if not pp.io.scan_film and pp.enlarger.diffusion_filter.active:
            return max(H, W)                               # 放大机漫射滤镜是整图 FFT：不分块
        r += support_radius(float(pp.scanner.lens_blur)) + support_radius(float(pp.scanner.unsharp_mask[0]))
        return int(r) + 4

    def process_region_from_clean(self, clean: mx.array, y0: int, y1: int, x0: int, x1: int,
                                  halo: int | None = None) -> np.ndarray:
        """放大查看的快速路径：clean 是整张图「不含颗粒的负片密度」（process_film_clean 的结果，调用方缓存；
        可以是 mx 数组，也可以是 numpy 数组／磁盘缓冲区的内存映射——那样只读视口需要的行），
        所有大半径模糊（光晕、DIR 成色剂拖尾）都已经在里面。这里只对视口这一块做 颗粒 → 印放 → 相纸 → 扫描，
        四周只多算 region_halo_back（十几像素）。结果等于整图渲染后裁出同一块（随机数按全图坐标取）。"""
        H, W = int(clean.shape[1]), int(clean.shape[2])
        halo = self.region_halo_back(H, W) if halo is None else int(halo)
        a0, a1, b0, b1 = max(0, y0 - halo), min(H, y1 + halo), max(0, x0 - halo), min(W, x1 + halo)
        with _GPU_LOCK:
            try:
                self.timings.clear()
                self.fallbacks = []
                self.origin = (a0, b0, W)
                pp = self.pipe
                px = pp.camera.film_format_mm * 1000 / max(H, W)
                pp._resize_service.pixel_size_um = px
                if isinstance(clean, mx.array):
                    part = mx.contiguous(clean[:, a0:a1, b0:b1])
                else:                                  # numpy／磁盘缓存的内存映射：只读视口这几行
                    part = mx.array(np.ascontiguousarray(clean[:, a0:a1, b0:b1], dtype=np.float32))
                with self._t("filming.grain"):
                    part = apply_grain(part, px, pp.film_render.grain, self.dc_norm, pp.film.data.density_curves_layers,
                                       self.positive, self.grain_model, self.origin, grain_chroma=self.grain_chroma)
                    mx.eval(part)
                out = self._print_half(part)
            finally:
                self.origin = None
        return out[y0 - a0:y1 - a0, x0 - b0:x1 - b0]

    def process_region(self, image, y0: int, y1: int, x0: int, x1: int, halo: int | None = None) -> np.ndarray:
        """只渲染整张图里 [y0:y1, x0:x1] 这一块（放大查看用），结果等于整图渲染后裁出同一块：
          · 自动曝光、像素尺寸（决定颗粒和光晕的物理大小）都按整张图算；
          · 随机数（颗粒、眩光）按全图坐标取；
          · 四周多算 region_halo 宽度，算完裁掉（贴着原图边缘的那一侧不需要，边界处理和整图相同）。"""
        img = np.asarray(image)
        H, W = img.shape[:2]
        if self.pipe.film_render.halation.boost_ev != 0:          # 高光增强要整图最大值：退回整图渲染再裁
            return self.process(img)[y0:y1, x0:x1]
        halo = self.region_halo(H, W) if halo is None else int(halo)
        a0, a1, b0, b1 = max(0, y0 - halo), min(H, y1 + halo), max(0, x0 - halo), min(W, x1 + halo)
        scale = self._auto_exposure(img if img.dtype == np.float32 else img.astype(np.float32))
        px = self.pipe.camera.film_format_mm * 1000 / max(H, W)
        with _GPU_LOCK:
            try:
                self.timings.clear()
                self.fallbacks = []
                self.origin = (a0, b0, W)
                cmy = self._film_half(img[a0:a1, b0:b1], scale=scale, pixel_size_um=px)
                out = self._print_half(cmy)
            finally:
                self.origin = None
                mx.clear_cache()
        return out[y0 - a0:y1 - a0, x0 - b0:x1 - b0]

    def _print_half(self, x: mx.array) -> np.ndarray:
        pp = self.pipe
        if self.fast_lut and not (not pp.io.scan_film and pp.enlarger.diffusion_filter.active):
            return self._print_half_lut(x)
        pixel_size_um = pp._resize_service.pixel_size_um
        if not pp.io.scan_film:
            with self._t("printing.expose"):
                x = self._print_expose(x, pixel_size_um)
                mx.eval(x)
            with self._t("printing.develop"):
                x = self._banded(lambda v: self.print_axis(v), x)
        with self._t("scanning"):
            x = self._scan(x)
            out = np.array(mx.transpose(x, (1, 2, 0)))
        return out

    # ── 极速近似（体育纪实档的内部设置，默认关）
    def _pixel_chain(self, c: mx.array) -> mx.array:
        """后半段里逐像素的部分，算法和 _print_expose（不含放大机柔光镜）→ print_axis → _scan 的 to_rgb 一样，
        到黑白点校正后的 XYZ 为止，返回 log10(XYZ)。
        11-05 Mac 实测：直接存色域压缩后的线性 RGB 时 16 位 p99 31～112 级；XYZ 大致是 10^(−相纸密度) 的加权和，
        取对数后随负片密度变化平缓得多，插值误差小（模型试验约降到 1/1.6），再配合 97³ 格点。"""
        pp = self.pipe
        if not pp.io.scan_film:
            fac, pre = O.f32(self.print_factor)[:, None], O.f32(self.print_preflash)[:, None]
            raw = mx.maximum(self.print_spec(c) * fac + pre, 0.0) + 1e-10
            raw = raw * self.print_scale
            c = self.print_axis(mx.log10(mx.maximum(raw, 0.0) + 1e-10))
        xyz = mx.maximum(self.scan_spec(c), 0.0) + 1e-10
        if self.bw_xyz is not None:
            m, q = self.bw_xyz
            y = xyz[1]
            xyz = xyz * (mx.clip(m * y + q, 0.0, 1.0) / (y + 1e-10))[None]
        return mx.log10(xyz)

    def _lut_for(self) -> Lut3D:
        if self._lut is None:
            pp = self.pipe
            dmax = np.nanmax(np.asarray(pp.film.data.density_curves, dtype=np.float64), axis=0)
            lo, hi = lut_domain(pp.film_render.grain.density_min, dmax)
            self._lut = Lut3D.build(self._pixel_chain, lo, hi, LUT_SIZE, xp=mx)
        return self._lut

    def _print_half_lut(self, x: mx.array) -> np.ndarray:
        with self._t("fast_lut.build"):
            lut = self._lut_for()
        ixyz = O.f32(self.illuminant_xyz)[:, None]

        def tail(v, g=None):                       # 查表得 log10(XYZ) → XYZ（＋眩光）→ 输出 RGB → 色域压缩，和 _scan 的 to_rgb 后半段一样
            xyz = mx.exp(lut.apply(v) * 2.302585092994046)       # 10^x
            if g is not None:
                xyz = xyz + g * ixyz
            return self._compress(O.matmul3(self.M_out, xyz))
        with self._t("fast_lut.apply"):
            if self.glare is not None:             # 眩光是空间上的（模糊过的随机图），查表之后照常精确加上
                gl = self._glare_amount(x.shape[1], x.shape[2])
                y = self._banded(tail, x, gl[None])
            else:
                y = self._banded(tail, x)
        with self._t("scanning"):
            rgb = self._scan_post(y)
            return np.array(mx.transpose(rgb, (1, 2, 0)))

    # 预处理
    def _auto_exposure(self, img: np.ndarray) -> float:
        pp = self.pipe
        if not pp.camera.auto_exposure:
            return 1.0
        from spektrafilm.utils.autoexposure import measure_autoexposure_ev
        small = small_preview(img)
        ev = measure_autoexposure_ev(np.asarray(small, dtype=np.float64), pp.io.input_color_space,
                                     pp.io.input_cctf_decoding, method=pp.camera.auto_exposure_method)
        return float(2 ** ev)

    # 负片曝光
    def _expose(self, x: mx.array, scale: float, pixel_size_um: float) -> mx.array:
        pp = self.pipe
        cam, hal = pp.camera, pp.film_render.halation
        ev_gain = float(2 ** cam.exposure_compensation_ev)

        def to_raw(rgb):
            rgb = rgb * scale
            xyz = O.matmul3(self.M_in, rgb)
            b = xyz[0] + xyz[1] + xyz[2]
            den = mx.maximum(b, 1e-10)
            xx, yy = xyz[0] / den, xyz[1] / den
            # _tri2quad
            ty = yy / mx.maximum(1.0 - xx, 1e-10)
            tx = (1.0 - xx) * (1.0 - xx)
            tx, ty = mx.clip(tx, 0, 1), mx.clip(ty, 0, 1)
            b = mx.where(mx.isnan(b), 0.0, b)                      # np.nan_to_num(b)
            b = mx.where(mx.isinf(b), mx.sign(b) * 3.4e38, b)
            raw = mx.stack(self.tc_lut(tx, ty)) * b[None]
            return raw * ev_gain

        raw = self._banded(to_raw, x)
        if hal.boost_ev != 0:
            raw = self._boost(raw, hal.boost_ev, hal.boost_range, hal.protect_ev)
        if cam.diffusion_filter.active:                            # 镜头前的柔光镜（GPU FFT，见 diffusion.py）
            with self._t("filming.diffusion"):
                raw = apply_diffusion(raw, cam.diffusion_filter, pixel_size_um)
        if cam.lens_blur_um > 0:
            raw = O.gauss3(raw, cam.lens_blur_um / pixel_size_um)
        raw = self._halation(raw, hal, pixel_size_um)
        bw = np.broadcast_to(self.bw_film.reshape(-1), (3,))
        return self._banded(lambda r: mx.log10(mx.maximum(r * O.f32(bw)[:, None], 0.0) + 1e-10), raw)

    def _boost(self, x, boost_ev, boost_range, protect_ev, midgray=0.184):
        """numba_boost_hightlights.boost_highlights（要整图最大值，所以整图做）。"""
        max_raw = float(mx.max(x).item())
        if max_raw == 0.0:
            return mx.zeros_like(x)
        raw_x0 = float(np.clip(midgray * (2.0 ** protect_ev), 0.0, max_raw))
        if raw_x0 == max_raw:
            return x
        a = 28.0 ** (1.0 - boost_range)
        x0 = raw_x0 / max_raw
        denom = np.exp(a * (1.0 - x0)) - a * (1.0 - x0) - 1.0
        if denom <= 0.0:
            raise ValueError("Invalid parameters: denominator for k is non-positive")
        k = (2.0 ** boost_ev - 1.0) / denom
        inv_max, bscale = 1.0 / max_raw, k * max_raw

        def f(v):
            dx = (v - raw_x0) * inv_max
            return mx.where(v <= raw_x0, v, v + bscale * (mx.exp(a * dx) - a * dx - 1.0))
        return self._banded(f, x)

    def _halation(self, raw, hal, pixel_size_um):
        """diffusion.apply_halation_um：散射（高斯核 + 指数拖尾）→ 多次反射光晕。"""
        if not hal.active:
            return raw
        s_amount = float(hal.scatter_amount)
        s_scale = float(hal.scatter_spatial_scale)
        w_s = np.asarray(hal.scatter_tail_weight, dtype=np.float64)
        sigma_c = np.asarray(hal.scatter_core_um, dtype=np.float64) * s_scale / pixel_size_um
        lambda_t = np.asarray(hal.scatter_tail_um, dtype=np.float64) * s_scale / pixel_size_um
        if s_amount > 0 and (np.any(sigma_c > 0) or np.any(lambda_t > 0)):
            core = O.gauss3(raw, np.maximum(sigma_c, 1e-6))
            acc = raw * (1.0 - s_amount) + core * (O.f32(1.0 - w_s)[:, None, None] * s_amount)
            mx.eval(acc)
            del core
            tail = O.exp_filter3(raw, np.maximum(lambda_t, 1e-6))
            raw = acc + tail * (O.f32(w_s)[:, None, None] * s_amount)
            mx.eval(raw)
            del tail, acc
        h_amount = float(hal.halation_amount)
        h_scale = float(hal.halation_spatial_scale)
        a_tot = np.asarray(hal.halation_strength, dtype=np.float64) * h_amount
        sigma_h = np.asarray(hal.halation_first_sigma_um, dtype=np.float64) * h_scale / pixel_size_um
        N = int(hal.halation_n_bounces)
        rho = float(hal.halation_bounce_decay)
        if N >= 1 and np.any(a_tot > 0) and np.any(sigma_h > 0):
            decay = np.array([rho ** (k - 1) for k in range(1, N + 1)], dtype=np.float64)
            decay /= decay.sum()
            blur = None
            for k, wk in zip(range(1, N + 1), decay):
                term = O.gauss3(raw, np.maximum(sigma_h * np.sqrt(k), 1e-6)) * float(wk)
                blur = term if blur is None else blur + term
                mx.eval(blur)
            raw = raw + blur * O.f32(a_tot)[:, None, None]
            if hal.halation_renormalize:
                raw = raw / O.f32(1.0 + a_tot)[:, None, None]
        return raw

    # 负片冲洗
    def _develop(self, log_raw: mx.array, pixel_size_um: float) -> mx.array:
        pp = self.pipe
        fr = pp.film_render
        d = self._banded(lambda v: self.develop_axis(v), log_raw)
        dirc = fr.dir_couplers
        if dirc.active:
            if dirc.diffusion_size_um > 0:
                size_px = dirc.diffusion_size_um / pixel_size_um
                tail_px = dirc.diffusion_tail_um / pixel_size_um
            else:
                size_px = tail_px = 0.0
            w = float(dirc.diffusion_tail_weight)
            dmax = self.couplers_dmax
            MT = self.couplers_M.T                                      # contract('ijk,km->ijm')：out[m] = Σ_k s[k]·M[k,m]

            def corr_fn(dd):
                silver = (O.f32(dmax)[:, None] - dd) if self.positive else dd
                return O.matmul3(MT, silver)
            corr = self._banded(corr_fn, d)
            if size_px > 0:
                corr = O.gauss3(corr, size_px) * (1.0 - w) + O.exp_filter3(corr, tail_px) * w
                mx.eval(corr)
            d = self._banded(lambda lr, c: self.couplers_axis(lr - c), log_raw, corr)
        return d                                        # 颗粒在 _film_half 里单独一步

    # 印放曝光
    def _print_expose(self, cmy: mx.array, pixel_size_um: float) -> mx.array:
        pp = self.pipe
        fac, pre, sc = O.f32(self.print_factor)[:, None], O.f32(self.print_preflash)[:, None], self.print_scale

        def f(c):
            raw = self.print_spec(c) * fac + pre
            # 原版：log_raw = log10(max(raw,0)+1e-10)；raw = 10**log_raw；×曝光×黑白校正
            return mx.maximum(raw, 0.0) + 1e-10
        raw = self._banded(f, cmy)
        raw = raw * sc
        if pp.enlarger.diffusion_filter.active:                    # 放大机镜头下的柔光镜
            with self._t("printing.diffusion"):
                raw = apply_diffusion(raw, pp.enlarger.diffusion_filter, pixel_size_um)
        return self._banded(lambda r: mx.log10(mx.maximum(r, 0.0) + 1e-10), raw)

    # 扫描
    def _scan(self, cmy: mx.array) -> mx.array:
        H, W = cmy.shape[1], cmy.shape[2]
        glare_amount = self._glare_amount(H, W) if self.glare is not None else None
        ixyz = O.f32(self.illuminant_xyz)[:, None]

        def to_rgb(c, *gl):
            xyz = mx.maximum(self.scan_spec(c), 0.0) + 1e-10             # 10**log10(max(xyz,0)+1e-10)
            if self.bw_xyz is not None:
                m, q = self.bw_xyz
                y = xyz[1]
                scale = mx.clip(m * y + q, 0.0, 1.0) / (y + 1e-10)
                xyz = xyz * scale[None]
            if gl:
                xyz = xyz + gl[0] * ixyz
            rgb = O.matmul3(self.M_out, xyz)
            return self._compress(rgb)
        planes = (cmy,) if glare_amount is None else (cmy, glare_amount[None])
        rgb = self._banded(to_rgb, *planes)
        return self._scan_post(rgb)

    def _glare_amount(self, H: int, W: int) -> mx.array:
        """相纸眩光：对数正态随机图（按全图坐标取随机数）再模糊，单位是百分比 → 比例。"""
        from .grain import _key
        g = O.lognormal_mean_std((H, W), self.glare.percent, self.glare.roughness * self.glare.percent, _key(400),
                                 self.origin or (0, 0, W))
        glare_amount = O.gauss_plane(g, self.glare.blur) / 100.0
        mx.eval(glare_amount)
        return glare_amount

    def _scan_post(self, rgb: mx.array) -> mx.array:
        """扫描的后处理：镜头模糊 → 锐化 → 输出曲线。"""
        pp = self.pipe
        io, sc = pp.io, pp.scanner
        if sc.lens_blur > 0:
            rgb = O.gauss3(rgb, sc.lens_blur)
        sigma, amount = sc.unsharp_mask
        if sigma > 0 and amount > 0:
            if self.luma_sharpen:
                # 仅锐化亮度平面并按比例调制三通道：色度比 (R/Y, G/Y, B/Y) 严格守恒，彻底杜绝 RGB 锐化放大 33% 彩噪
                if io.output_color_space == "Display P3":
                    wr, wg, wb = 0.2289746, 0.6917385, 0.0792869
                elif io.output_color_space == "Adobe RGB (1998)":
                    wr, wg, wb = 0.2973450, 0.6273636, 0.0752915
                else:
                    wr, wg, wb = 0.2126390, 0.7151687, 0.0721923
                y = wr * rgb[0] + wg * rgb[1] + wb * rgb[2]
                dy = (y - O.gauss_plane(y, sigma)) * float(amount)
                gain = mx.clip(1.0 + dy / mx.maximum(y, 0.03), 0.5, 1.5)
                rgb = rgb * gain[None]
            else:
                rgb = rgb + (rgb - O.gauss3(rgb, sigma)) * float(amount)
            mx.eval(rgb)
        if io.output_cctf_encoding:
            if io.output_color_space in ("sRGB", "Display P3"):          # 两者都用 sRGB 曲线（colour 的定义）
                rgb = self._banded(O.srgb_encode, rgb)
            elif io.output_color_space == "Adobe RGB (1998)":            # γ = 563/256；负数原版得 NaN，这里保持原值（之后被截到 0）
                rgb = self._banded(lambda x: mx.where(x > 0, mx.power(mx.maximum(x, 0.0), 256.0 / 563.0), x), rgb)
            else:
                import colour
                rgb = self._cpu_fallback("output cctf", rgb, lambda a: colour.RGB_to_RGB(
                    a, io.output_color_space, io.output_color_space, apply_cctf_decoding=False, apply_cctf_encoding=True))
        return rgb

    def _compress(self, rgb: mx.array) -> mx.array:
        if self.compress_algo == "off":
            return rgb
        if self.compressor is not None:
            return self.compressor(rgb.reshape(3, -1)).reshape(rgb.shape)
        from spektrafilm.utils.gamut_compression import compress_rgb
        a = np.moveaxis(np.asarray(rgb, dtype=np.float64), 0, -1)
        out = compress_rgb(a, self.pipe.io.output_gamut_compress, output_color_space=self.pipe.io.output_color_space)
        if "output gamut compress" not in self.fallbacks:
            self.fallbacks.append("output gamut compress")
        return O.f32(np.moveaxis(out, -1, 0))

    def _cpu_fallback(self, name, x: mx.array, fn) -> mx.array:
        self.fallbacks.append(name)
        a = np.moveaxis(np.asarray(x, dtype=np.float64), 0, -1)
        return O.f32(np.moveaxis(np.asarray(fn(np.ascontiguousarray(a))), -1, 0))


def _gauss_rows(n_in: int, n_out: int, sigma: float) -> tuple[np.ndarray, np.ndarray]:
    """一个轴上：ndi.zoom(order=0, grid_mode=True, mode='mirror') 取到的下标，以及这些位置上
    ndi.gaussian_filter(sigma, truncate=4, mode='mirror') 的权重矩阵 (n_out, n_in)。"""
    import scipy.ndimage as ndi
    idx = ndi.zoom(np.arange(n_in, dtype=np.float64), n_out / n_in, order=0, mode="mirror", grid_mode=True)
    idx = np.rint(idx).astype(np.int64)
    K = np.zeros((len(idx), n_in))
    if sigma <= 0:
        K[np.arange(len(idx)), idx] = 1.0
        return idx, K
    r = int(4.0 * sigma + 0.5)                        # scipy _gaussian_kernel1d
    x = np.arange(-r, r + 1, dtype=np.float64)
    w = np.exp(-0.5 / (sigma * sigma) * x ** 2)
    w /= w.sum()
    for o, c in enumerate(idx):
        j = c + np.arange(-r, r + 1)
        if n_in > 1:                                   # mode='mirror'：d c b | a b c d | c b a
            period = 2 * n_in - 2
            j = np.mod(j, period)
            j = np.where(j >= n_in, period - j, j)
        else:
            j = np.zeros_like(j)
        np.add.at(K[o], j, w)
    return idx, K


def small_preview(img: np.ndarray, max_size: int = 256) -> np.ndarray:
    """和 ResizingService.small_preview（skimage rescale，order=0）结果相同，但快得多。

    原版先对整张图做 σ =（缩小倍数 − 1）/ 2 的高斯抗锯齿（60MP 时 σ≈18，单线程，约 7 秒），再最近邻取样。
    自动曝光只用到取样点上的值，所以这里只算那些点：小图 = K_行 · 图 · K_列ᵀ（float64，和原版逐点同一组权重）。"""
    H, W = img.shape[:2]
    if max(H, W) <= max_size:
        return np.asarray(img, dtype=np.float64)
    scale = max_size / max(H, W)
    oh, ow = int(round(H * scale)), int(round(W * scale))   # skimage rescale 的输出尺寸
    import scipy.sparse as sp
    _, Ky = _gauss_rows(H, oh, max(0.0, (H / oh - 1) / 2))
    _, Kx = _gauss_rows(W, ow, max(0.0, (W / ow - 1) / 2))
    Ky, Kx = sp.csr_matrix(Ky), sp.csr_matrix(Kx)      # 每行只有 2·4σ+1 个非零权重：稀疏乘法少算几十倍
    out = np.empty((oh, ow, img.shape[2]))
    for c in range(img.shape[2]):
        cols = Kx @ np.asarray(img[:, :, c], dtype=np.float64).T     # (ow, H)：先在每一行上取列方向的加权和
        out[:, :, c] = (Ky @ cols.T)                                  # (oh, ow)
    return out


class _Spectral:
    """逐像素光谱积分：out[c] = Σ_λ 10^(−(Σ_k cmy_k·CD[λ,k] + base[λ])) · Wt[λ, c]。

    对应 compute_density_spectral → density_to_light → contract(…, sensitivity 或 CMF)。原版里 CD、base 在部分波长是 NaN，
    density_to_light 把 NaN 透射率置 0——也就是这些波长不贡献，这里直接去掉，结果完全等价。"""

    def __init__(self, channel_density, base_density, weights):
        CD = np.asarray(channel_density, dtype=np.float64)
        base = np.asarray(base_density, dtype=np.float64).reshape(-1)
        Wt = np.asarray(weights, dtype=np.float64)
        valid = np.all(np.isfinite(CD), axis=1) & np.isfinite(base) & np.all(np.isfinite(Wt), axis=1)
        self.CD = mx.array((-LN10 * CD[valid]).astype(np.float32))            # (Λ, 3)：直接得到 −ln10·D
        self.base = mx.array((-LN10 * base[valid]).astype(np.float32))[:, None]
        self.Wt = mx.array(Wt[valid].T.astype(np.float32))                    # (C, Λ)
        self.n = int(valid.sum())

    def __call__(self, cmy: mx.array) -> mx.array:
        shape = cmy.shape
        flat = cmy.reshape(shape[0], -1)
        T = mx.exp(mx.matmul(self.CD, flat) + self.base)                      # (Λ, N)
        return mx.matmul(self.Wt, T).reshape((-1,) + tuple(shape[1:]))
