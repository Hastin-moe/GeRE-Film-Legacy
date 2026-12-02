# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""和 spektrafilm 打交道的唯一模块：读图、把界面的设置换成 spektrafilm 的参数、跑模拟、存图。

spektrafilm 是光谱级的胶片模拟（GPLv3，作者 Andrea Volpato，https://github.com/andreavolpato/spektrafilm）。
这里只调用它公开的运行时接口（init_params / digest_params / Simulator），不改它的代码。

数据流：
  原图 ──读取──▶ 线性 ProPhoto RGB（float）──spektrafilm：负片 → 冲洗 → 放大机 → 相纸 → 扫描──▶ sRGB（0–1，已编码）
  RAW 由 spektrafilm 自带的 rawpy 流程解码（不自动提亮，白平衡可选）；
  JPEG／HEIC／PNG 这类显示用的图先去掉 sRGB 曲线再转 ProPhoto（宽容度有限，界面会提示）；
  16／32 位 TIFF、EXR 按「已经是线性 ProPhoto」读入（从照片编辑导出的中间图就是这样）。
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
try:
    from PIL import Image as _PilImage, ImageFile as _PilImageFile
    _PilImage.MAX_IMAGE_PIXELS = 500_000_000
    _PilImageFile.LOAD_TRUNCATED_IMAGES = True
except Exception:                                       # noqa: BLE001
    pass

from . import stocks

RAW_EXT = {".arw", ".srf", ".sr2", ".dng", ".cr2", ".cr3", ".nef", ".raf", ".orf", ".rw2", ".pef", ".3fr", ".iiq"}
DISPLAY_EXT = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".hif", ".webp"}
LINEAR_EXT = {".tif", ".tiff", ".exr"}
IMAGE_EXT = RAW_EXT | DISPLAY_EXT | LINEAR_EXT
FORMATS_MM = {"135": 35.0, "120": 60.0, "4x5": 120.0}     # 底片画幅（长边，毫米）：决定颗粒、光晕相对画面的大小
PREVIEW_SIDE = 2560       # 1440P (QHD 2560px 长边) 缩略渲染预览分辨率
FAST_PREVIEW_SIDE = 1280  # 滑块实时跟随时的快速预览分辨率

# 处理档位：决定「用哪条管线、算到多精细」，不改变胶片／相纸（那是预设的事）。
# 和性能档位（hw.PROFILES：只影响内存和速度、不影响像素）是两回事。
#   backend：gpu = GPU 全管线（没有 GPU 时自动用原版）；reference = spektrafilm 原版 float64（导出时多进程分条，和原版逐位相同）
#   decode：RAW 解码默认用哪种（设置里选「自动」时）
TIERS = {
    "sport":     {"label": "体育纪实大师", "backend": "gpu", "decode": "fast", "group": "效率",
                  "note": "最快。GPU 全管线，富士 X-Trans 用快速解码；14 套组合预设，滑块按档位调整。"},
    "street":    {"label": "人文速写大师", "backend": "gpu", "decode": "fast", "group": "效率",
                  "note": "日常。GPU 全管线（16 位误差 99% 像素 ≤ 4.5 级），X-Trans 快速解码。"},
    "portrait":  {"label": "人像胶片大师", "backend": "gpu", "decode": "fine", "group": "效率",
                  "note": "人像。GPU 全管线，RAW 精细解码；5 套人像预设，可加柔光镜（「柔光镜」一节）。"},
    "landscape": {"label": "风光胶片大师", "backend": "gpu", "decode": "fine", "group": "效率",
                  "note": "风光、大幅输出。GPU 全管线，RAW 精细解码（之后提高暗部精度）。"},
    "darkroom":  {"label": "暗房深处理大师", "backend": "reference", "decode": "fine", "group": "经典",
                  "note": "经典模式：导出用 spektrafilm 原版 float64（含原版颗粒算法），和原版逐位相同；很慢（60MP 约 2～3 分钟）。预览仍用 GPU。"},
}
DEFAULT_TIER = "street"
# RAW 解码：fine = LibRaw 默认（X-Trans 3-pass Markesteijn）；fast = X-Trans 改用 1-pass（拜耳不变，本来就快）；
#           apple = macOS 自带的 RAW 解码（Core Image，GPU），色彩和 LibRaw 不同，亮度对齐到 LibRaw；auto = 跟随档位
DECODE_LABELS = {"auto": "自动（跟随档位）", "fine": "精细（LibRaw 默认）", "fast": "快速（X-Trans 1-pass）", "apple": "Apple 系统解码"}

# 界面的设置（全部是简单的数字和开关）。默认值尽量和 spektrafilm 自己的默认一致。
DEFAULTS = {
    "tier": DEFAULT_TIER,
    "film": stocks.DEFAULT_FILM,
    "paper": stocks.DEFAULT_PAPER,
    # 拍摄
    "auto_exposure": True,
    "ae_method": "center_weighted",       # center_weighted / matrix / multi_zone
    "exposure_ev": 0.0,                   # 负片曝光补偿（档）
    "format": "135",
    # 负片冲洗
    "couplers": 1.0,                      # DIR 成色剂强度（饱和度、局部反差），0–2
    "grain": True,
    "grain_size": 1.0,                    # 颗粒大小倍数，0.5–2
    "grain_chroma": 0.0,                  # 颗粒彩噪（0 = 纯银盐亮度颗粒无彩噪，0.15～0.3 = 物理染料云，1 = 原版独立三通道彩粒）
    "grain_model": "emulsion",            # emulsion 乳剂固定（拖动滑块颗粒不乱跳）／classic 经典随机；暗房档导出用原版 float64
    "halation": True,
    "halation_amount": 1.0,               # 光晕强度倍数，0–3
    # 放大机
    "print_exposure": 1.0,                # 相纸曝光倍数（印深／印浅）
    "y_shift": 0.0,                       # 黄滤色片偏移（CC 值，直接加到 spektrafilm 的 y_filter_shift）
    "m_shift": 0.0,                       # 品红滤色片偏移（CC 值）
    "cct_shift": 0.0,                     # 色温（mired，正值更暖）：沿黑体色温方向同时改黄、品红滤色，见 color_filter_shift()
    "tint_shift": 0.0,                    # 色调（CC，正值偏品红、负值偏绿）：只改品红滤色
    "preflash": 0.0,                      # 预闪（保留高光细节）
    # 柔光镜（spektrafilm 的 diffusion filter；GPU 上用 FFT，见 accel/diffusion.py）
    "diffusion": "off",                   # off／camera 镜头前／enlarger 放大机镜头下（反转片没有放大机，按镜头前处理）
    "diff_family": "black_pro_mist",      # glimmerglass／black_pro_mist／pro_mist／cinebloom
    "diff_strength": 0.5,                 # 商品档位 1/8、1/4、1/2、1、2（中间插值）
    "diff_warmth": 0.0,                   # 光晕冷暖（在该型号自带的冷暖上加减）
    # 扫描
    "sharpen": True,
    # RAW 解码
    "wb": "as_shot",                      # as_shot / daylight / tungsten
    "lens_correction": False,
    "raw_chroma_nr": 0.5,                 # RAW 进胶片管线前的亮度引导保边去彩噪（0 = 关，0.5 = 推荐，1 = 强；不损亮度细节）
    "raw_decode": "auto",                 # auto / fine / fast / apple
    # 内部设置
    "fast_lut": False,                    # 体育纪实档「极速近似」：后半段逐像素部分用 3D 查找表（accel/fastlut.py），只在体育纪实档、GPU 上生效
}
RANGES = {"exposure_ev": (-5, 5), "couplers": (0, 2), "grain_size": (0.5, 2), "grain_chroma": (0.0, 1.0),
          "halation_amount": (0, 3), "raw_chroma_nr": (0.0, 1.0),
          "diff_strength": (0.125, 2), "diff_warmth": (-1.5, 1.5),
          "print_exposure": (0.25, 4), "y_shift": (-30, 30), "m_shift": (-30, 30), "preflash": (0, 0.2),
          "cct_shift": (-150, 150), "tint_shift": (-30, 30)}
CHOICES = {"ae_method": ("center_weighted", "matrix", "multi_zone"), "format": tuple(FORMATS_MM),
           "diffusion": ("off", "camera", "enlarger"),
           "diff_family": ("glimmerglass", "black_pro_mist", "pro_mist", "cinebloom"),
           "wb": ("as_shot", "daylight", "tungsten"), "tier": tuple(TIERS), "raw_decode": tuple(DECODE_LABELS),
           "grain_model": ("emulsion", "classic")}


def decode_mode(s: dict) -> str:
    """这组设置实际用哪种 RAW 解码（auto 时跟随档位）。"""
    s = normalize(s)
    return TIERS[s["tier"]]["decode"] if s["raw_decode"] == "auto" else s["raw_decode"]


# 色温／色调 → 放大机滤色（CC 值）。
# spektrafilm 的放大机滤色是减色法：加黄滤色 = 挡掉蓝光 = 相纸黄染料少 = 照片偏蓝；加品红滤色 = 照片偏绿。
# 「色温」沿黑体（普朗克）轨迹走：场景光每暖 1 mired，相纸三层（约 450／545／650 nm）的相对曝光按
# 普朗克公式变化，经负片反差（γ≈0.6）传到相纸，算得黄滤色 −0.25 CC、品红滤色 −0.107 CC（5500K 附近，
# 3000～8000K 内比例 m/y 恒为 0.43）。也就是暖 = 黄为主、带一点品红（琥珀色，像 81／85 系列暖色滤镜）。
# 方向在 Mac 上由 test_accel 的 --real 测试检查（cct_shift 为正时成片 R−B 变大）。
CCT_Y_PER_MIRED = -0.25
CCT_M_PER_MIRED = -0.107


def color_filter_shift(s: dict) -> tuple[float, float]:
    """(y_filter_shift, m_filter_shift)：手动黄／品红滤色 ＋ 色温 ＋ 色调。"""
    y = s.get("y_shift", 0.0) + CCT_Y_PER_MIRED * s.get("cct_shift", 0.0)
    m = s.get("m_shift", 0.0) + CCT_M_PER_MIRED * s.get("cct_shift", 0.0) - s.get("tint_shift", 0.0)
    return float(y), float(m)


def normalize(s: dict | None) -> dict:
    """界面传来的设置 → 完整、合法的设置（缺的补默认，越界的截断，未知的丢掉）。"""
    out = dict(DEFAULTS)
    for k, v in (s or {}).items():
        if k not in DEFAULTS:
            continue
        d = DEFAULTS[k]
        try:
            if isinstance(d, bool):
                out[k] = bool(v)
            elif isinstance(d, float):
                lo, hi = RANGES.get(k, (-1e9, 1e9))
                out[k] = float(min(hi, max(lo, float(v))))
            elif k in CHOICES:
                out[k] = v if v in CHOICES[k] else d
            else:
                out[k] = str(v)
        except (TypeError, ValueError):
            pass
    return out


def settings_key(s: dict) -> str:
    return hashlib.sha1(json.dumps(normalize(s), sort_keys=True).encode()).hexdigest()[:16]


# ───────────────────────── spektrafilm 是否装好 ─────────────────────────

_SF = {"ok": None, "error": "", "version": "", "profiles": set()}


def spektrafilm_status() -> dict:
    """导入一次 spektrafilm，记下结果；没装好时返回原因，界面据此提示去跑「安装环境」。"""
    if _SF["ok"] is None:
        try:
            import spektrafilm  # noqa: F401
            from spektrafilm.profiles.io import list_profiles
            _SF["profiles"] = set(list_profiles())
            try:
                from importlib.metadata import version
                _SF["version"] = version("spektrafilm")
            except Exception:
                _SF["version"] = ""
            _SF["ok"] = True
        except Exception as e:                          # noqa: BLE001
            _SF["ok"], _SF["error"] = False, f"{type(e).__name__}: {e}"
    return {"ok": _SF["ok"], "error": _SF["error"], "version": _SF["version"], "profiles": sorted(_SF["profiles"])}


# ───────────────────────── 读图 ─────────────────────────

@dataclass
class Source:
    path: str
    image: np.ndarray            # 线性 ProPhoto，float32，H×W×3
    kind: str                    # raw / display / linear
    note: str = ""

    @property
    def size(self) -> tuple[int, int]:
        return int(self.image.shape[1]), int(self.image.shape[0])


def _srgb_decode(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


# 线性 sRGB → 线性 ProPhoto（D65 → D50，Bradford）
_SRGB_TO_PROPHOTO = np.array([[0.5293, 0.3300, 0.1407],
                              [0.0984, 0.8734, 0.0282],
                              [0.0169, 0.1177, 0.8654]], dtype=np.float32)


_ACES_TO_PROPHOTO = None
_LENSFUN_DB = None
_LENS_GRID_CACHE: dict[tuple, tuple[np.ndarray, np.ndarray | None]] = {}
_RAW_SIZE_CACHE: dict[str, tuple[int, int]] = {}
_EXIF_META_CACHE: dict[tuple, object] = {}
_PREVIEW_ACES_CACHE: dict[tuple, np.ndarray] = {}
_CACHE_LOCK = threading.Lock()


def _aces_to_prophoto() -> np.ndarray:
    """colour.RGB_to_RGB(ACES2065-1 → ProPhoto RGB) 在不做 cctf 时是一个 3×3 矩阵（含白点适应），对单位向量求值得到。"""
    global _ACES_TO_PROPHOTO
    if _ACES_TO_PROPHOTO is None:
        import colour
        from spektrafilm.utils.raw_file_processor import _ACES_COLOURSPACE
        _ACES_TO_PROPHOTO = np.asarray(colour.RGB_to_RGB(np.eye(3), input_colourspace=_ACES_COLOURSPACE,
                                                         output_colourspace=colour.RGB_COLOURSPACES["ProPhoto RGB"],
                                                         apply_cctf_decoding=False, apply_cctf_encoding=False)).T
    return _ACES_TO_PROPHOTO


def _fused_aces_to_prophoto(rfp, adaptation, tint) -> np.ndarray:
    """将线性 ACES 下的 Von Kries 白平衡适应 + 绿品红色调微调 + ACES→ProPhoto 合并为单个 float32 3×3 矩阵。
    对 3×3 单位阵求值替代整图 3 次 float64 转换，50MP 耗时从 ~2.6s 降至 <0.5ms，误差 < 5e-7。"""
    M_ap = _aces_to_prophoto().astype(np.float32)
    if adaptation is None and (tint is None or np.isclose(tint, 1.0)):
        return M_ap
    eye = np.eye(3, dtype=np.float32)
    if adaptation is not None:
        eye = rfp._apply_white_balance_adaptation(eye, *adaptation)
    eye = rfp._apply_tint_adjustment(eye, tint)
    return np.ascontiguousarray((M_ap @ eye.T).astype(np.float32))


def _file_sig(path: str) -> tuple | None:
    try:
        st = os.stat(path)
        if st.st_size > 0:
            return (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    except OSError:
        pass
    return None


def _cached_exif_meta(rfp, path: str):
    sig = _file_sig(path)
    if sig is not None:
        with _CACHE_LOCK:
            hit = _EXIF_META_CACHE.get(sig)
        if hit is not None:
            return hit
    meta = rfp._read_exif_metadata(path)
    if sig is not None:
        with _CACHE_LOCK:
            _EXIF_META_CACHE[sig] = meta
            while len(_EXIF_META_CACHE) > 64:
                _EXIF_META_CACHE.pop(next(iter(_EXIF_META_CACHE)))
    return meta


def _fast_lens_correction(rfp, rgb: np.ndarray, exif_metadata) -> np.ndarray:
    """复用单例 lensfunpy 数据库 + MLX Metal GPU 双线性重采样（支持三通道亚像素色散校正）。
    1600px 预览约 10ms（原版在 50MP CPU map_coordinates 上需 ~9.5s），大图按条分块防显存峰值；无 Metal 时回退原版。"""
    global _LENSFUN_DB
    if not getattr(exif_metadata, "lens_model", "").strip():
        return rgb
    if not is_gpu_backend(backend_choice()):
        out, _ = rfp._apply_lens_correction(rgb, exif_metadata)
        return out
    try:
        import lensfunpy
        from .accel import xp as mx
        with _CACHE_LOCK:
            if _LENSFUN_DB is None:
                _LENSFUN_DB = lensfunpy.Database()
            db = _LENSFUN_DB
        cameras = db.find_cameras(exif_metadata.make, exif_metadata.model, loose_search=True)
        if not cameras:
            return rgb
        camera = cameras[0]
        lenses = rfp._find_lens_candidates(db, camera, exif_metadata)
        if not lenses:
            return rgb
        lens = rfp._select_lens_candidate(lenses, exif_metadata)
        H, W = rgb.shape[:2]
        grid_key = None
        if max(H, W) <= PREVIEW_SIDE:
            grid_key = (
                str(getattr(camera, "maker", "")),
                str(getattr(camera, "model", "")),
                str(getattr(lens, "model", "")),
                round(float(getattr(exif_metadata, "focal_length", 0.0) or 0.0), 2),
                round(float(getattr(exif_metadata, "f_number", 0.0) or 0.0), 2),
                W,
                H,
            )
        vig_gain, undist = None, None
        if grid_key is not None:
            with _CACHE_LOCK:
                hit = _LENS_GRID_CACHE.pop(grid_key, None)
                if hit is not None:
                    _LENS_GRID_CACHE[grid_key] = hit
                    vig_gain, undist = hit
        if vig_gain is None:
            mod = lensfunpy.Modifier(lens, camera.crop_factor, W, H)
            mod.initialize(exif_metadata.focal_length, exif_metadata.f_number,
                           pixel_format=np.float32, flags=lensfunpy.ModifyFlags.ALL)
            if grid_key is not None:
                ones = np.ones((H, W, 3), dtype=np.float32)
                mod.apply_color_modification(ones)
                vig_gain = ones
                undist = mod.apply_subpixel_geometry_distortion()
                with _CACHE_LOCK:
                    _LENS_GRID_CACHE[grid_key] = (vig_gain, undist)
                    while len(_LENS_GRID_CACHE) > 3:
                        _LENS_GRID_CACHE.pop(next(iter(_LENS_GRID_CACHE)))
            else:
                rgb = np.array(rgb, dtype=np.float32, copy=True)
                mod.apply_color_modification(rgb)
                undist = mod.apply_subpixel_geometry_distortion()
        if undist is None:
            return (rgb * vig_gain) if vig_gain is not None else rgb
        # GPU 分条双线性采样（与 scipy map_coordinates(order=1, mode='nearest') 误差 < 2e-7）
        g_src = mx.array(np.ascontiguousarray(rgb, dtype=np.float32))
        if vig_gain is not None:
            g_src = g_src * mx.array(vig_gain)
            mx.eval(g_src)
        flat = g_src.reshape(-1, 3)
        out = np.empty_like(rgb)
        step = max(256, min(H, (1 << 21) // max(1, W)))
        for y_start in range(0, H, step):
            y_end = min(H, y_start + step)
            u_band = mx.array(np.ascontiguousarray(undist[y_start:y_end], dtype=np.float32))
            ch_list = []
            for c in range(3):
                xs = mx.clip(u_band[..., c, 0], 0.0, float(W - 1))
                ys = mx.clip(u_band[..., c, 1], 0.0, float(H - 1))
                x0 = mx.floor(xs).astype(mx.int32)
                y0 = mx.floor(ys).astype(mx.int32)
                x1 = mx.minimum(x0 + 1, W - 1)
                y1 = mx.minimum(y0 + 1, H - 1)
                wx = xs - x0.astype(mx.float32)
                wy = ys - y0.astype(mx.float32)
                p00 = flat[y0 * W + x0, c]
                p01 = flat[y0 * W + x1, c]
                p10 = flat[y1 * W + x0, c]
                p11 = flat[y1 * W + x1, c]
                val = (p00 * (1.0 - wx) + p01 * wx) * (1.0 - wy) + (p10 * (1.0 - wx) + p11 * wx) * wy
                ch_list.append(val)
            band_out = mx.stack(ch_list, axis=-1)
            mx.eval(band_out)
            out[y_start:y_end] = mx.to_numpy(band_out)
        del g_src, flat
        return out
    except Exception:                                   # noqa: BLE001
        out, _ = rfp._apply_lens_correction(rgb, exif_metadata)
        return out


def load_raw(path: str, wb: str = "as_shot", lens_correction: bool = False, half_size: bool = False,
             decode: str = "fine", raw_chroma_nr: float = 0.0) -> np.ndarray:
    """和 spektrafilm 的 load_and_process_raw_file(output_colorspace="ProPhoto RGB") 同一流程（同一组 rawpy 参数、
    同样的白平衡适应和色调调整），针对 Apple Silicon 与外置盘响应速度做零精度损失加速：
      · 白平衡适应 + 色调 + ACES→ProPhoto 融合为单个 float32 3×3 矩阵（省掉 50MP 整图 3 次 float64 转换）；
      · half_size=True（预览）时始终开启半尺寸解码，并在缩小到 PREVIEW_SIDE 后再执行 GPU 加速的 lensfun 镜头校正
        （lensfun 坐标按当前宽高归一化，缩小后做与原图做再缩小的视觉预览一致，耗时从 ~15s 降至 ~0.25s）；
      · raw_chroma_nr > 0 时在送入胶片模拟前执行亮度引导保边去彩噪（Apple RAW 走 CIRAWFilter 原生色彩降噪，
        LibRaw 走 Metal 融合双边色差降噪，严格保持亮度细节与锐利色边不串色）；
      · 缓存最近打开照片的 2560px ACES 底图，切换镜头校正、去彩噪或日光/钨丝灯白平衡时零磁盘读取、毫秒级响应。
    任何一步出问题都退回原版函数。"""
    from spektrafilm.utils import raw_file_processor as rfp
    cnr = float(min(1.0, max(0.0, raw_chroma_nr)))
    if decode == "apple" and not half_size and wb == "as_shot":
        try:
            from .accel import apple_raw
            out = apple_raw.decode_prophoto(str(path), chroma_nr=cnr)
            if lens_correction:
                out = _fast_lens_correction(rfp, out, _cached_exif_meta(rfp, str(path)))
            return out
        except Exception as e:                          # noqa: BLE001
            print("Apple RAW 解码失败，改用 LibRaw：", e, flush=True)
    try:
        import rawpy
        params, adaptation, tint = rfp._postprocess_params(wb, None, None)
        sig = _file_sig(str(path)) if half_size else None
        cache_key = (sig, wb == "as_shot") if sig is not None else None
        rgb = None
        if cache_key is not None:
            with _CACHE_LOCK:
                hit = _PREVIEW_ACES_CACHE.get(cache_key)
                if hit is not None:
                    # LRU 刷新
                    _PREVIEW_ACES_CACHE[cache_key] = _PREVIEW_ACES_CACHE.pop(cache_key)
                    rgb = hit
        if rgb is None:
            if half_size:
                params = dict(params, half_size=True)
            with rawpy.imread(str(path)) as raw:
                sz = getattr(raw, "sizes", None)
                if sz is not None and hasattr(sz, "width") and hasattr(sz, "height"):
                    rw, rh = int(sz.width), int(sz.height)
                    if getattr(sz, "flip", 0) in (5, 6):
                        rw, rh = rh, rw
                    with _CACHE_LOCK:
                        _RAW_SIZE_CACHE[os.path.abspath(str(path))] = (rw, rh)
                if decode == "fast" and is_xtrans(raw):
                    params = dict(params, demosaic_algorithm=rawpy.DemosaicAlgorithm.PPG)   # user_qual=2 → X-Trans 1-pass
                rgb = raw.postprocess(**params).astype(np.float32) / np.float32(65535.0)
            if half_size:
                rgb = downsize(rgb, PREVIEW_SIDE)
                if cache_key is not None:
                    with _CACHE_LOCK:
                        _PREVIEW_ACES_CACHE[cache_key] = rgb
                        while len(_PREVIEW_ACES_CACHE) > 4:
                            _PREVIEW_ACES_CACHE.pop(next(iter(_PREVIEW_ACES_CACHE)))
        if lens_correction:
            rgb = _fast_lens_correction(rfp, rgb, _cached_exif_meta(rfp, str(path)))
        M = _fused_aces_to_prophoto(rfp, adaptation, tint)
        out = np.ascontiguousarray(np.asarray(rgb, dtype=np.float32).reshape(-1, 3) @ M.T).reshape(rgb.shape)
        if cnr > 1e-4:
            from .accel import chroma_nr
            out = chroma_nr.denoise_chroma_linear(out, strength=cnr)
        return out
    except Exception:                                   # noqa: BLE001  （spektrafilm 内部函数变了、替身环境……）
        img = rfp.load_and_process_raw_file(str(path), white_balance=wb, lens_correction=lens_correction,
                                            output_colorspace="ProPhoto RGB", output_cctf_encoding=False)
        out = np.ascontiguousarray(img, dtype=np.float32)
        if cnr > 1e-4:
            try:
                from .accel import chroma_nr
                out = chroma_nr.denoise_chroma_linear(out, strength=cnr)
            except Exception:                           # noqa: BLE001
                pass
        return out


def is_xtrans(raw) -> bool:
    """富士 X-Trans：彩色滤镜是 6×6 的排列（拜耳是 2×2）。"""
    try:
        pat = raw.raw_pattern
        return pat is not None and tuple(pat.shape) == (6, 6)
    except Exception:                                   # noqa: BLE001
        return False


def load_source(path: str, wb: str = "as_shot", lens_correction: bool = False, preview: bool = False,
                decode: str = "fine", raw_chroma_nr: float = 0.0) -> Source:
    """preview=True：只用于预览（RAW 半尺寸解码，忽略 decode）。导出一律完整解码，decode 选择解码方式。"""
    p = Path(path)
    ext = p.suffix.lower()
    if ext in RAW_EXT:
        img = load_raw(str(p), wb, lens_correction, half_size=preview, decode="fine" if preview else decode,
                       raw_chroma_nr=raw_chroma_nr)
        return Source(str(p), img, "raw")
    if ext in LINEAR_EXT:
        from spektrafilm.utils.io import load_image_oiio
        img = np.asarray(load_image_oiio(str(p)), dtype=np.float32)[..., :3]
        return Source(str(p), img, "linear", "按线性 ProPhoto RGB 读入（照片编辑导出的胶片冲印中间图就是这种格式）")
    if ext in DISPLAY_EXT:
        from PIL import Image, ImageOps
        if ext in (".heic", ".heif", ".hif"):
            try:
                import pillow_heif
                pillow_heif.register_heif_opener()
            except ImportError:
                raise RuntimeError("读取 HEIC 需要 pillow-heif：请重新运行「安装环境」")
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        a = _srgb_decode(np.asarray(im, dtype=np.float32) / 255.0)
        img = np.einsum("hwc,dc->hwd", a, _SRGB_TO_PROPHOTO).astype(np.float32)
        return Source(str(p), img, "display", "这是相机直出的 JPEG 等显示用图片：高光、暗部的余量有限，效果不如 RAW")
    raise ValueError(f"不支持的文件类型：{p.suffix}")


def full_size(path: str, src: Source) -> tuple[int, int]:
    """原图尺寸（预览用半尺寸解码时，src 比原图小，界面要显示完整尺寸；优先命中解码阶段已记下的尺寸，免二次读盘）。"""
    if Path(path).suffix.lower() in RAW_EXT:
        ap = os.path.abspath(str(path))
        with _CACHE_LOCK:
            hit = _RAW_SIZE_CACHE.get(ap)
        if hit is not None:
            return hit
        try:
            import rawpy
            with rawpy.imread(str(path)) as raw:
                s = raw.sizes
                w, h = int(s.width), int(s.height)
                if getattr(s, "flip", 0) in (5, 6):
                    w, h = h, w
                with _CACHE_LOCK:
                    _RAW_SIZE_CACHE[ap] = (w, h)
                return w, h
        except Exception:                               # noqa: BLE001
            pass
    return src.size


def downsize(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= side:
        return img
    if is_gpu_backend(backend_choice()) and img.ndim == 3 and img.shape[2] == 3:
        try:
            from .accel import xp as mx
            s = side / max(h, w)
            nh, nw = max(1, int(h * s)), max(1, int(w * s))
            g = mx.array(np.ascontiguousarray(img, dtype=np.float32))
            k = max(1, min(h // nh, w // nw))
            if k > 1:
                ph, pw = (h // k) * k, (w // k) * k
                g = g[:ph, :pw].reshape(ph // k, k, pw // k, k, 3).mean(axis=(1, 3))
                h, w = g.shape[:2]
            ys = mx.clip((mx.arange(nh, dtype=mx.float32) + 0.5) * (h / nh) - 0.5, 0.0, float(h - 1))
            xs = mx.clip((mx.arange(nw, dtype=mx.float32) + 0.5) * (w / nw) - 0.5, 0.0, float(w - 1))
            y0, x0 = mx.floor(ys).astype(mx.int32), mx.floor(xs).astype(mx.int32)
            y1, x1 = mx.minimum(y0 + 1, h - 1), mx.minimum(x0 + 1, w - 1)
            wy, wx = (ys - y0.astype(mx.float32))[:, None, None], (xs - x0.astype(mx.float32))[None, :, None]
            flat = g.reshape(-1, 3)
            out = ((flat[y0[:, None] * w + x0[None, :]] * (1.0 - wx) + flat[y0[:, None] * w + x1[None, :]] * wx) * (1.0 - wy)
                   + (flat[y1[:, None] * w + x0[None, :]] * (1.0 - wx) + flat[y1[:, None] * w + x1[None, :]] * wx) * wy)
            mx.eval(out)
            return mx.to_numpy(out, dtype=np.float32)
        except Exception:                               # noqa: BLE001
            pass
    from spektrafilm.utils.preview import resize_for_preview
    return resize_for_preview(img, side).astype(np.float32)


# ───────────────────────── 参数 ─────────────────────────

def build_params(s: dict, preview: bool = False, preview_grain: bool = False, out_space: str = "srgb"):
    """界面设置 → spektrafilm 的 RuntimePhotoParams（已 digest，可以直接给 Simulator）。
    out_space：输出色彩空间（srgb／p3／adobe，见 icc.SPACES）。预览、放大查看用 sRGB（网页显示）；导出按用户选择。"""
    from spektrafilm.runtime.params_builder import digest_params, init_params
    s = normalize(s)
    p = init_params(film_profile=s["film"], print_profile=s["paper"])
    p.io.input_color_space, p.io.input_cctf_decoding = "ProPhoto RGB", False
    from .icc import SPACES
    p.io.output_color_space, p.io.output_cctf_encoding = SPACES.get(out_space, SPACES["srgb"])[0], True
    p.camera.auto_exposure = s["auto_exposure"]
    p.camera.auto_exposure_method = s["ae_method"]
    p.camera.exposure_compensation_ev = s["exposure_ev"]
    p.camera.film_format_mm = FORMATS_MM[s["format"]]
    p.film_render.dir_couplers.amount = s["couplers"]
    p.film_render.grain.active = s["grain"]
    p.film_render.grain.particle_area_um2 *= s["grain_size"] ** 2
    p.film_render.halation.active = s["halation"]
    p.film_render.halation.halation_amount = s["halation_amount"]
    p.enlarger.print_exposure = s["print_exposure"]
    p.enlarger.y_filter_shift, p.enlarger.m_filter_shift = color_filter_shift(s)
    p.enlarger.preflash_exposure = s["preflash"]
    if not s["sharpen"]:
        p.scanner.unsharp_mask = (0.0, 0.0)
    # 快速预览：关掉颗粒和各种模糊（和 spektrafilm 自己界面的预览一样）；想在预览里看颗粒时保留
    p.settings.preview_mode = bool(preview and not preview_grain)
    d = digest_params(p)
    d.io.scan_film = stocks.is_positive(s["film"])        # 反转片直接扫描胶片，不经过相纸
    # 柔光镜在 digest 之后设（预览模式会关掉所有模糊，但柔光镜是看得见的效果，预览里也要有）
    pos = diffusion_position(s)
    if pos:
        f = d.camera.diffusion_filter if pos == "camera" else d.enlarger.diffusion_filter
        f.active, f.filter_family = True, s["diff_family"]
        f.strength, f.halo_warmth = s["diff_strength"], s["diff_warmth"]
    return d


def diffusion_position(s: dict) -> str:
    """柔光镜实际加在哪里：""（不加）／camera／enlarger。反转片没有放大机：选放大机时按镜头前处理。"""
    s = normalize(s)
    pos = s["diffusion"]
    if pos == "off":
        return ""
    if pos == "enlarger" and stocks.is_positive(s["film"]):
        return "camera"
    return pos


DIFFUSION_LABELS = {"glimmerglass": "Glimmerglass（细腻，几乎不损失清晰度）", "black_pro_mist": "Black Pro-Mist（光晕集中，暗部不发灰）",
                    "pro_mist": "Pro-Mist（柔和朦胧，粉彩感）", "cinebloom": "CineBloom（大范围光晕，复古）"}


# ───────────────────────── 渲染 ─────────────────────────

_GPU_BROKEN = {"error": ""}       # GPU 出过错（例如 Metal 内核编译失败）就在本次运行里改用 CPU，避免反复失败


def is_gpu_backend(name: str) -> bool:
    return name in ("metal", "cuda")


def backend_choice() -> str:
    """当前要用的后端：metal / cuda / cpu。环境变量 PHOTO_CULL_FILM_BACKEND 可强制（测试、排查问题用）。"""
    env = os.environ.get("PHOTO_CULL_FILM_BACKEND", "").strip().lower()
    if env in ("cpu", "metal", "cuda"):
        return env
    if _GPU_BROKEN["error"]:
        return "cpu"
    try:
        from .accel import hw
        return hw.config()["derived"]["backend"]
    except Exception:                                  # 没装 GPU 运行时（测试替身等）
        return "cpu"


def band_px() -> int:
    try:
        from .accel import hw
        return int(hw.config()["derived"]["band_px"])
    except Exception:
        return 1 << 20


def _derived() -> dict:
    try:
        from .accel import hw
        return hw.config()["derived"]
    except Exception:
        return {}


def fast_lut_on(s: dict) -> bool:
    """「极速近似」只在体育纪实档生效（其它档位勾了也不用）。"""
    ns = normalize(s)
    return bool(ns["fast_lut"]) and ns["tier"] == "sport"


def make_simulator(params, big: bool = False, tier_backend: str = "gpu", grain_model: str = "emulsion",
                   fast_lut: bool = False, grain_chroma: float = 1.0, luma_sharpen: bool = False):
    """按硬件配置建模拟器，返回 (sim, 后端名)：
      metal  GPU 版（accel.gpu_sim.GpuSimulator）
      cpu    spektrafilm 原版；导出大图时（big）用多进程分条版 accel.cpu_tiled（结果和原版逐位相同）
    tier_backend="reference"（暗房档）导出时一律用原版 float64，不用 GPU。"""
    be = backend_choice()
    if is_gpu_backend(be) and not (tier_backend == "reference" and big):
        try:
            from .accel.gpu_sim import GpuSimulator, Unsupported
            try:
                return GpuSimulator(params, band_px=band_px(), grain_model=grain_model, fast_lut=fast_lut,
                                    grain_chroma=grain_chroma, luma_sharpen=luma_sharpen), be
            except Unsupported:
                pass
        except Exception as e:                         # noqa: BLE001
            _GPU_BROKEN["error"] = f"{type(e).__name__}: {e}"
    d = _derived()
    if big and int(d.get("cpu_workers") or 1) > 1:
        try:
            from .accel.cpu_tiled import CpuTiledPipeline
            return CpuTiledPipeline(params, d, grain_chroma=grain_chroma, luma_sharpen=luma_sharpen), "cpu"
        except Exception:                              # noqa: BLE001  （测试替身等环境）
            pass
    if float(grain_chroma) < 0.999 or luma_sharpen:
        try:
            from .accel.cpu_tiled import CpuCleanSimulator
            return CpuCleanSimulator(params, grain_chroma=grain_chroma, luma_sharpen=luma_sharpen), "cpu"
        except Exception:                              # noqa: BLE001  （测试替身等环境）
            pass
    from spektrafilm.runtime.process import Simulator
    return Simulator(params), "cpu"


# 只影响「拍摄 + 负片冲洗」前半段的设置。其余（相纸、放大机、扫描）只影响后半段：
# 预览时只改了后者，就复用缓存的负片密度，只算后半段（测试里检查：负片结果不受后者影响，分段算 = 整条算，逐位相同）。
# 前半段再拆两级：CLEAN_KEYS 决定「不含颗粒的负片密度」，GRAIN_KEYS 只影响颗粒这一步。
CLEAN_KEYS = ("film", "auto_exposure", "ae_method", "exposure_ev", "format", "couplers", "halation", "halation_amount",
              "wb", "lens_correction", "raw_chroma_nr")
GRAIN_KEYS = ("grain", "grain_size", "grain_chroma", "grain_model")
FILM_KEYS = CLEAN_KEYS + GRAIN_KEYS


def _keyhash(s: dict, keys) -> str:
    s = normalize(s)
    return hashlib.sha1(json.dumps({k: s[k] for k in keys}, sort_keys=True).encode()).hexdigest()[:16]


def film_key(s: dict) -> str:
    return _keyhash(s, FILM_KEYS + (DIFF_KEYS if diffusion_position(s) == "camera" else ()))


DIFF_KEYS = ("diffusion", "diff_family", "diff_strength", "diff_warmth")


def clean_key(s: dict) -> str:
    """不含颗粒的负片由 CLEAN_KEYS 决定；柔光镜在镜头前时也影响负片。"""
    return _keyhash(s, CLEAN_KEYS + (DIFF_KEYS if diffusion_position(s) == "camera" else ()))


class Renderer:
    """缓存最近一次的模拟器：设置一样就复用（建模拟器要算光谱查找表等常数，比较慢）。
    后端按硬件配置选：Apple GPU 上用 GPU 版，否则用 spektrafilm 原版；GPU 运行出错时这一张自动改用原版重算。"""

    def __init__(self):
        self._lock = threading.Lock()
        self._key = None
        self._sim = None
        self._sim_lru: dict = {}      # 最近 8 组模拟器缓存（切换预设/参数往返时零重建）
        self.backend = ""
        self.last_ms = 0
        self.last_timings: dict = {}
        self.last_staged = False      # 上次预览复用到哪一级："" 整条重算／"grain" 复用不含颗粒的负片／"film" 复用含颗粒的负片
        self._film = None             # 兼容旧字段
        self._clean = None
        self._film_by_hw: dict = {}   # hw_ (如 960px / 1600px) → (fk, cmy)，快慢两档互不驱逐
        self._clean_by_hw: dict = {}  # hw_ → (ck, clean)

    def reset(self):
        with self._lock:
            self._key, self._sim, self._film, self._clean = None, None, None, None
            self._sim_lru.clear()
            self._film_by_hw.clear()
            self._clean_by_hw.clear()

    def render(self, img: np.ndarray, s: dict, preview: bool = False, preview_grain: bool = False,
               src_token=None, out_space: str = "srgb") -> np.ndarray:
        """src_token：源图的标记（换了照片或重新读取就变）。给了它且是 GPU 预览时，启用前半段缓存。"""
        ns = normalize(s)
        tb, gm = TIERS[ns["tier"]]["backend"], ns["grain_model"]
        gc = ns["grain_chroma"] if ns["grain"] else 1.0
        ls = bool(ns["grain"] and ns["grain_chroma"] < 0.999)
        key = (settings_key(s), preview, preview_grain, backend_choice(), band_px(), out_space)
        with self._lock:
            t0 = time.time()
            if key != self._key or self._sim is None:
                hit = self._sim_lru.pop(key, None) if preview else None
                if hit is not None:
                    self._sim, self.backend = hit
                else:
                    self._sim, self.backend = make_simulator(build_params(s, preview, preview_grain, out_space), big=not preview,
                                                             tier_backend=tb, grain_model=gm, fast_lut=fast_lut_on(ns),
                                                             grain_chroma=gc, luma_sharpen=ls)
                if preview:
                    self._sim_lru[key] = (self._sim, self.backend)
                    while len(self._sim_lru) > 8:
                        self._sim_lru.pop(next(iter(self._sim_lru)))
                self._key = key
            try:
                out = self._run_staged(img, s, preview_grain, src_token) if (preview and src_token is not None
                                                                               and is_gpu_backend(self.backend)) else self._run(img)
            except Exception as e:                     # noqa: BLE001
                if not is_gpu_backend(self.backend):
                    raise
                _GPU_BROKEN["error"] = f"{type(e).__name__}: {e}"
                print("GPU 渲染出错，改用 CPU（spektrafilm 原版）：", _GPU_BROKEN["error"], flush=True)
                self._sim, self.backend = make_simulator(build_params(s, preview, preview_grain, out_space), big=not preview,
                                                         tier_backend="reference", grain_chroma=gc, luma_sharpen=ls)
                self._key = (settings_key(s), preview, preview_grain, "cpu", band_px(), out_space)
                out = self._run(img)
            self.last_ms = int((time.time() - t0) * 1000)
            self.last_timings = dict(getattr(self._sim, "timings", {}) or {})
        return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)

    def _run_staged(self, img, s, preview_grain, src_token):
        """两级缓存（按 960px/1600px 分辨率分槽共存）：不含颗粒的负片（CLEAN_KEYS）→ 加颗粒（GRAIN_KEYS）→ 后半段。"""
        hw_ = tuple(img.shape[:2])
        ck = (clean_key(s), preview_grain, band_px(), src_token, hw_)
        fk = (ck, film_key(s))
        f_slot = self._film_by_hw.get(hw_)
        if f_slot is not None and f_slot[0] == fk:
            self.last_staged = "film"
            return self._sim.process_from_film(f_slot[1], hw_)
        c_slot = self._clean_by_hw.get(hw_)
        if c_slot is not None and c_slot[0] == ck:
            self.last_staged = "grain"
            clean = c_slot[1]
        else:
            self.last_staged = ""
            clean = self._sim.process_film_clean(np.asarray(img, dtype=np.float32))
            self._clean_by_hw[hw_] = (ck, clean)
            while len(self._clean_by_hw) > 2:
                self._clean_by_hw.pop(next(iter(self._clean_by_hw)))
            self._clean = (ck, clean)
        cmy = self._sim.apply_grain_stage(clean, hw_)
        self._film_by_hw[hw_] = (fk, cmy)
        while len(self._film_by_hw) > 2:
            self._film_by_hw.pop(next(iter(self._film_by_hw)))
        self._film = (fk, cmy)
        return self._sim.process_from_film(cmy, hw_)

    def _run(self, img):
        self.last_staged = False
        if is_gpu_backend(self.backend):
            return self._sim.process(np.asarray(img, dtype=np.float32))
        return self._sim.process(np.asarray(img, dtype=np.float64))


class Viewer:
    """放大查看（独立预览窗口）：按原图分辨率只渲染看得到的那一块，结果等于整张导出后裁出同一块。

    GPU 上的做法（v0.3）：
      · 原图完整解码一次，留在内存里（换照片 / 改白平衡、镜头校正、解码方式才重读）；
      · 第一次看某组「前半段设置」（CLEAN_KEYS）时，整张算一遍不含颗粒的负片密度并缓存（60MP 约 4 秒、0.7 GB）；
      · 之后每个视口只算 颗粒 → 印放 → 扫描，四周只多算十来个像素（region_halo_back），拖动、缩放、改相纸 / 放大机 /
        扫描 / 颗粒设置都不用重算负片。
      · 改的是 CLEAN_KEYS（胶片、曝光、DIR、光晕……）才重算负片。
    磁盘缓冲区（diskcache，v0.3）：解码慢的原图（auto：解码超过 2.5 秒，如 X-Trans）和算好的负片写到硬盘，
      换照片再回来、重启程序后直接读回（内存映射，视口只读需要的行）；「仅用内存」模式不写硬盘。
    CPU（没有 Metal）：整张渲染一次并缓存，按视口裁。
    暗房档在这里也用 GPU 效率模式查看（原版颗粒用全局随机数流，本来就无法逐像素复现；其余部分和原版差 ≤ 精度下限）。"""

    MAX_SIDE = 4096          # 单次视口最大边长（像素，原图分辨率）

    def __init__(self):
        self._lock = threading.Lock()
        self._src = None          # (源键, 完整解码的线性 ProPhoto)
        self._sim = None          # (设置键, sim, 后端)
        self._clean = None        # (源键, clean_key, 不含颗粒的负片密度：mx 数组，或磁盘缓冲区的内存映射)
        self._full = None         # CPU：(源键, settings_key, 整张渲染结果)
        self._dev = None          # 冲洗结果：(源键, settings_key, 整张成片 uint16 高×宽×3，sRGB 已编码)
        self.on_source = None     # 完整解码完成时的回调 (path, s, img)：主窗口用它重建小预览
        self.last = {}            # 最近一次的计时与复用情况

    def reset(self):
        with self._lock:
            self._src = self._sim = self._clean = self._full = self._dev = None

    source_from = ""

    @staticmethod
    def _src_key(path: str, s: dict) -> tuple:
        ns = normalize(s)
        return (path, ns["wb"], ns["lens_correction"], decode_mode(ns), round(float(ns["raw_chroma_nr"]), 3))

    @staticmethod
    def _disk_parts(path: str, s: dict):
        """磁盘缓存用的源身份（文件路径 + 大小 + 修改时间 + 解码设置）。文件不存在（测试替身）时返回 None：不用磁盘。"""
        from .diskcache import file_identity
        ident = file_identity(path)
        if not ident[1]:
            return None
        ns = normalize(s)
        return [ident, ns["wb"], ns["lens_correction"], decode_mode(ns), round(float(ns["raw_chroma_nr"]), 3)]

    def source(self, path: str, s: dict) -> np.ndarray:
        sk = self._src_key(path, s)
        if self._src is None or self._src[0] != sk:
            self._src = self._clean = self._full = self._dev = None   # 先放掉旧图再读新图（省内存）
            from . import diskcache
            dc = diskcache.get_cache()
            parts = self._disk_parts(path, s)
            key = diskcache.make_key("source", parts) if parts else None
            img = dc.get(key) if key else None
            self.source_from = "disk" if img is not None else "decode"
            if img is None:
                ns = normalize(s)
                t = time.time()
                src = load_source(path, ns["wb"], ns["lens_correction"], preview=False, decode=decode_mode(ns),
                                  raw_chroma_nr=ns["raw_chroma_nr"])
                img = np.ascontiguousarray(src.image, dtype=np.float32)
                del src
                slow = time.time() - t > diskcache.SLOW_DECODE_S
                if key and dc.enabled and (dc.mode == "all" or slow):
                    self._write_later(dc, key, img)
            self._src = (sk, img)
            if self.on_source is not None:
                try:
                    self.on_source(path, s, img)
                except Exception as e:                # noqa: BLE001
                    print("重建预览失败：", e, flush=True)
        return self._src[1]

    def _write_later(self, dc, key: str, arr):
        """后台写磁盘缓存（不耽误这次显示）。arr 可以是 numpy 或 GPU 数组：在这里（调用线程）先转成 numpy，
        后台线程只做写文件，不碰 GPU。"""
        from .accel import xp as mx
        data = mx.to_numpy(arr)
        if data.dtype != np.float32:
            data = data.astype(np.float32)

        def run():
            try:
                dc.put(key, data)
            except Exception as e:                    # noqa: BLE001  写缓存失败不影响使用
                print("写磁盘缓冲区失败：", e, flush=True)
        t = threading.Thread(target=run, daemon=True)
        t.start()
        self._writers = [w for w in getattr(self, "_writers", []) if w.is_alive()] + [t]

    def wait_writes(self, timeout: float = 30.0):
        for w in getattr(self, "_writers", []):
            w.join(timeout)

    def _clean_for(self, path: str, s: dict, sim, img):
        """不含颗粒的负片：内存里有就用；否则磁盘缓冲区有就读（内存映射）；都没有就算一次，并在后台写进缓冲区。
        返回 (负片, 来源 "memory"/"disk"/"computed")。"""
        sk, ck = self._src[0], clean_key(s)
        if self._clean is not None and self._clean[:2] == (sk, ck):
            return self._clean[2], "memory"
        self._clean = None
        from . import diskcache
        dc = diskcache.get_cache()
        parts = self._disk_parts(path, s)
        key = diskcache.make_key("clean", parts, ck, "metal") if parts else None
        clean = dc.get(key) if key else None
        if clean is not None and (clean.ndim != 3 or clean.shape[1:] != img.shape[:2]):
            clean = None
        how = "disk"
        if clean is None:
            clean = sim.process_film_clean(img)
            how = "computed"
            if key and dc.enabled:
                self._write_later(dc, key, clean)
        self._clean = (sk, ck, clean)
        return clean, how

    def size(self, path: str, s: dict) -> tuple[int, int]:
        with self._lock:
            img = self.source(path, s)
            return int(img.shape[1]), int(img.shape[0])       # (宽, 高)

    def _simulator(self, s: dict):
        ns = normalize(s)
        gc = ns["grain_chroma"] if ns["grain"] else 1.0
        ls = bool(ns["grain"] and ns["grain_chroma"] < 0.999)
        key = (settings_key(s), backend_choice(), band_px())
        if self._sim is None or self._sim[0] != key:
            sim, be = make_simulator(build_params(s), big=False, grain_model=ns["grain_model"], fast_lut=fast_lut_on(ns),
                                     grain_chroma=gc, luma_sharpen=ls)
            if not is_gpu_backend(be):
                sim, be = make_simulator(build_params(s), big=True, grain_model=ns["grain_model"],
                                         grain_chroma=gc, luma_sharpen=ls)
            self._sim = (key, sim, be)
        return self._sim[1], self._sim[2]

    def render(self, path: str, s: dict, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """返回原图坐标 [y0:y1, x0:x1] 的渲染结果（sRGB 0～1，float32，高×宽×3）。"""
        with self._lock:
            t0 = time.time()
            img = self.source(path, s)
            t_src = time.time() - t0
            H, W = img.shape[:2]
            y0, y1 = max(0, int(y0)), min(H, int(y1))
            x0, x1 = max(0, int(x0)), min(W, int(x1))
            if y1 <= y0 or x1 <= x0:
                raise ValueError("视口在图外")
            if max(y1 - y0, x1 - x0) > self.MAX_SIDE:
                raise ValueError(f"视口太大（最大边 {self.MAX_SIDE} 像素）")
            sk = self._src[0]
            sim, be = self._simulator(s)
            reused = "clean"
            t1 = time.time()
            try:
                if is_gpu_backend(be):
                    clean, how = self._clean_for(path, s, sim, img)
                    reused = {"memory": "clean", "disk": "disk", "computed": ""}[how]
                    t_clean = time.time() - t1
                    out = sim.process_region_from_clean(clean, y0, y1, x0, x1)
                else:
                    raise _UseFull
            except _UseFull:
                fk = settings_key(s)
                reused = "full"
                if self._full is None or self._full[:2] != (sk, fk):
                    self._full = None
                    self._full = (sk, fk, np.asarray(sim.process(img.astype(np.float64)), dtype=np.float32))
                    reused = ""
                t_clean = time.time() - t1
                out = self._full[2][y0:y1, x0:x1]
            except Exception as e:                    # noqa: BLE001  GPU 出错：这次运行改用 CPU 整张渲染
                if not is_gpu_backend(be):
                    raise
                _GPU_BROKEN["error"] = f"{type(e).__name__}: {e}"
                print("放大查看 GPU 出错，改用 CPU：", _GPU_BROKEN["error"], flush=True)
                self._sim = self._clean = None
                return self._render_unlocked_retry(path, s, y0, y1, x0, x1)
            self.last = {"backend": be, "reused": reused, "source_ms": int(t_src * 1000),
                         "source_from": getattr(self, "source_from", ""),
                         "clean_ms": int(t_clean * 1000) if reused != "clean" else 0,
                         "region_ms": int((time.time() - t1 - (0 if reused == "clean" else t_clean)) * 1000),
                         "total_ms": int((time.time() - t0) * 1000), "size": (W, H)}
        return np.clip(np.asarray(out, dtype=np.float32), 0.0, 1.0)

    # ───── 冲洗模式：整张按原图分辨率生成一次，之后缩放、拖动只是裁切缩放 ─────

    def developed(self, path: str, s: dict) -> bool:
        """这组设置是否已经冲洗过（内存里有成片）。"""
        return (self._dev is not None and self._src is not None and self._src[0] == self._src_key(path, s)
                and self._dev[1] == settings_key(s))

    def develop(self, path: str, s: dict) -> dict:
        """整张冲洗。GPU：复用（或计算）不含颗粒的负片 → 颗粒 → 印放 → 扫描；CPU：整张原版渲染。
        成片存成 16 位（60MP 约 0.36 GB），也写进磁盘缓冲区（再打开同一张、同样设置时直接读回）。"""
        with self._lock:
            t0 = time.time()
            img = self.source(path, s)
            sk, fk = self._src[0], settings_key(s)
            if self.developed(path, s):
                self.last = {"developed": True, "reused": "memory", "total_ms": 0}
                return self.last
            from . import diskcache
            dc = diskcache.get_cache()
            parts = self._disk_parts(path, s)
            key = diskcache.make_key("print", parts, fk, "srgb") if parts else None
            hit = dc.get(key) if key else None
            if hit is not None and hit.shape[:2] == img.shape[:2]:
                self._dev = (sk, fk, hit)
                self.last = {"developed": True, "reused": "disk", "total_ms": int((time.time() - t0) * 1000)}
                return self.last
            sim, be = self._simulator(s)
            H, W = img.shape[:2]
            how = ""
            if is_gpu_backend(be):
                from .accel import xp as mx
                clean, how = self._clean_for(path, s, sim, img)
                c = clean if not isinstance(clean, np.ndarray) else mx.array(
                    np.ascontiguousarray(clean, dtype=np.float32))
                cmy = sim.apply_grain_stage(c, (H, W))
                out = sim.process_from_film(cmy, (H, W))
                del cmy, c
            else:
                if self._full is not None and self._full[:2] == (sk, fk):
                    out = self._full[2]
                else:
                    out = np.asarray(sim.process(img.astype(np.float64)), dtype=np.float32)
            q = (np.clip(np.nan_to_num(np.asarray(out, dtype=np.float32)), 0.0, 1.0) * 65535.0 + 0.5).astype(np.uint16)
            del out
            self._dev = (sk, fk, q)
            if is_gpu_backend(be):
                try:
                    from .accel import hw
                    hw.clear_gpu_cache()
                except Exception:
                    pass
            if key and dc.enabled:
                self._write_later(dc, key, q)
            self.last = {"developed": True, "reused": "", "clean": how, "backend": be,
                         "total_ms": int((time.time() - t0) * 1000), "size": (W, H)}
            return self.last

    def view_developed(self, path: str, s: dict, y0: int, y1: int, x0: int, x1: int, out_w: int = 0, out_h: int = 0):
        """从冲洗好的成片裁出 [y0:y1, x0:x1]，缩到 out_w×out_h（缩小时按面积平均，真实缩小；不放大，放大由显示端做）。
        返回 8 位 RGB（高×宽×3）。没冲洗过返回 None。"""
        with self._lock:
            if not self.developed(path, s):
                return None
            q = self._dev[2]
            H, W = q.shape[:2]
            y0, y1 = max(0, int(y0)), min(H, int(y1))
            x0, x1 = max(0, int(x0)), min(W, int(x1))
            if y1 <= y0 or x1 <= x0:
                raise ValueError("视口在图外")
            crop = q[y0:y1, x0:x1]
        ch, cw = crop.shape[:2]
        a = crop
        if out_w and out_h and (out_w < cw or out_h < ch):
            out_w, out_h = min(int(out_w), cw), min(int(out_h), ch)
            # 先按整数倍做面积平均（16 位上做；快，且不混叠），剩下的小比例用 LANCZOS
            k = max(1, min(cw // out_w, ch // out_h))
            if k > 1:
                h2, w2 = ch // k * k, cw // k * k
                a = a[:h2, :w2].reshape(h2 // k, k, w2 // k, k, 3).mean(axis=(1, 3), dtype=np.float32)
        a8 = np.clip(np.asarray(a, dtype=np.float32) / 257.0 + 0.5, 0, 255).astype(np.uint8)
        if out_w and out_h and (a8.shape[1] > out_w or a8.shape[0] > out_h):
            from PIL import Image
            a8 = np.asarray(Image.fromarray(a8).resize((out_w, out_h), Image.LANCZOS))
        return a8

    def _render_unlocked_retry(self, path, s, y0, y1, x0, x1):
        img = self._src[1]
        sim, be = self._simulator(s)
        self._full = (self._src[0], settings_key(s), np.asarray(sim.process(img.astype(np.float64)), dtype=np.float32))
        self.last = {"backend": be, "reused": "", "fallback": _GPU_BROKEN["error"]}
        return np.clip(self._full[2][y0:y1, x0:x1], 0.0, 1.0)


class _UseFull(Exception):
    pass


def to_jpeg_bytes(rgb01: np.ndarray, quality: int = 88, subsampling: str | int = "444") -> bytes:
    import io
    from PIL import Image
    from .export import normalize_subsampling
    _, sub_code = normalize_subsampling(subsampling)
    b = io.BytesIO()
    Image.fromarray((np.clip(rgb01, 0.0, 1.0) * 255 + 0.5).astype(np.uint8)).save(
        b, "JPEG", quality=quality, subsampling=sub_code)
    return b.getvalue()


def save_output(rgb01: np.ndarray, src_path: str, out_path: Path, fmt: str = "jpeg", space: str = "srgb",
                subsampling: str | int = "444") -> Path:
    """存成品（见 export.py）：JPEG／HEIF／HDR HEIF，嵌入色彩空间配置，带上原图的 EXIF。返回实际路径。
    旧的 fmt="tiff"（0.3.0 起去掉）按 JPEG 存。"""
    from . import export
    return export.save(rgb01, src_path, out_path, "jpeg" if fmt == "tiff" else fmt, space, subsampling=subsampling)


def describe(s: dict) -> str:
    """一行说明，写进文件名和界面：Portra 400 → Portra Endura。"""
    s = normalize(s)
    names = {i: n for g in (*stocks.FILMS.values(), *stocks.PAPERS.values()) for i, n, _ in g}
    film = names.get(s["film"], s["film"])
    return film if stocks.is_positive(s["film"]) else f"{film} → {names.get(s['paper'], s['paper'])}"


def safe_name(text: str) -> str:
    import re
    return re.sub(r'[\\/:*?"<>|\s→]+', "-", text).strip("-")[:60]


def clone(s: dict) -> dict:
    return copy.deepcopy(normalize(s))
