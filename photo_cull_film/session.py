# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""界面背后的状态：当前打开的照片、预览缓存、每张照片的设置记录、导出队列。"""
from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from . import engine, paths
from .version import VERSION


# ───────────────────────── 设置记录 ─────────────────────────

def load_record(photo: str) -> dict | None:
    try:
        d = json.loads(paths.record_path(photo).read_text(encoding="utf-8"))
        return engine.normalize(d.get("settings"))
    except (OSError, ValueError):
        return None


def save_record(photo: str, s: dict) -> str:
    f = paths.record_path(photo)
    f.parent.mkdir(parents=True, exist_ok=True)
    data = {"version": VERSION, "photo": Path(photo).name, "saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "settings": engine.normalize(s)}
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(f)
    return str(f)


def load_settings() -> dict:
    try:
        return json.loads(paths.SETTINGS.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save_settings(**kw):
    s = load_settings()
    if "folder" in kw and kw["folder"]:
        f = str(kw["folder"]).strip()
        rec = [x for x in (s.get("recent_folders") or []) if x and x != f]
        rec.insert(0, f)
        s["recent_folders"] = rec[:5]
    s.update(kw)
    paths.SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    paths.SETTINGS.write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")


def recent_folders() -> list[str]:
    """返回最近打开且仍存在的文件夹（独立启动欢迎页快捷入口）。"""
    out = []
    for f in (load_settings().get("recent_folders") or []):
        try:
            if f and Path(f).expanduser().is_dir():
                out.append(str(f))
        except OSError:
            pass
    return out[:5]


def _clear_gpu_cache() -> None:
    try:
        from .accel import hw
        hw.clear_gpu_cache()
    except Exception:                                   # noqa: BLE001
        pass


def _reclaim_memory() -> None:
    import gc
    gc.collect()
    _clear_gpu_cache()


def peer_busy() -> bool:
    """检查 Photo-cull-GeRE 是否正在高负载筛图/批量导出（Protocol v1.1 跨进程 M1 内存协同）。"""
    try:
        if not paths.GERE_BUSY_FILE.is_file():
            return False
        d = json.loads(paths.GERE_BUSY_FILE.read_text(encoding="utf-8"))
        if not d.get("busy"):
            return False
        ts = float(d.get("ts") or d.get("at") or 0)
        if ts and time.time() - ts > 600:
            return False
        pid = int(d.get("pid") or 0)
        if pid > 0:
            try:
                os.kill(pid, 0)
            except OSError:
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def is_busy() -> bool:
    ex = EXPORTER
    if ex is None:
        return False
    try:
        return any(j.get("state") in ("waiting", "running") for j in ex.status())
    except Exception:                                   # noqa: BLE001
        return False


def list_batch(items_in, title: str = "") -> dict:
    """Protocol v1.1 精选卷轴规范化：接受路径数组或含 score/category/label 的条目数组，过滤存在文件并补齐已调与存储卡标记。"""
    out = []
    seen = set()
    for raw in (items_in or []):
        if isinstance(raw, str):
            p_str, meta = raw, {}
        elif isinstance(raw, dict):
            p_str, meta = str(raw.get("path") or ""), raw
        else:
            continue
        if not p_str:
            continue
        p = Path(p_str).expanduser()
        if not p.is_file() or p.suffix.lower() not in engine.IMAGE_EXT:
            continue
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        entry = {
            "path": key,
            "name": p.name,
            "kind": "raw" if p.suffix.lower() in engine.RAW_EXT else "image",
            "pair": [],
            "edited": paths.record_path(key).is_file(),
            "card_safe": paths.is_camera_card(key),
        }
        if meta.get("score") is not None:
            entry["score"] = meta.get("score")
        if meta.get("category"):
            entry["category"] = str(meta.get("category"))
        if meta.get("label"):
            entry["label"] = str(meta.get("label"))
        out.append(entry)
    card_safe = any(it.get("card_safe") for it in out)
    folder = str(Path(out[0]["path"]).parent) if out else ""
    return {
        "title": title or (f"精选卷轴（{len(out)} 张）" if out else "精选卷轴"),
        "folder": folder,
        "card_safe": card_safe,
        "items": out,
    }


def read_batch_file(file_path: str | Path | None = None) -> dict | None:
    """读取照片工具写入的精选交接批次（默认 ~/.photo-cull/apps/film-batch.json，或 ~/.photo-cull/handoff/ 内文件）。"""
    if file_path:
        p = Path(file_path).expanduser().resolve()
        cfg = paths.CONFIG_DIR.resolve()
        if cfg not in p.parents and p != paths.BATCH_FILE.resolve():
            raise ValueError("批次清单必须位于 ~/.photo-cull 目录内")
    else:
        p = paths.BATCH_FILE
    if not p.is_file():
        return None
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(d, list):
        return list_batch(d)
    if isinstance(d, dict):
        raw_items = d.get("items") or d.get("paths") or []
        res = list_batch(raw_items, title=str(d.get("title") or ""))
        if not res["items"]:
            return None
        res["source_file"] = str(p)
        return res
    return None


# ───────────────────────── 文件列表 ─────────────────────────

def list_folder(folder: str) -> list[dict]:
    d = Path(folder).expanduser()
    if not d.is_dir():
        raise ValueError("文件夹不存在")
    groups: dict = {}
    for f in sorted(d.iterdir()):
        if f.is_file() and not f.name.startswith(".") and f.suffix.lower() in engine.IMAGE_EXT:
            groups.setdefault(f.stem.lower(), []).append(f)
    out = []
    for _, fs in sorted(groups.items()):
        # 优先选择非 0 字节且为 RAW 的文件（防止 RAW+JPG 配对中某一文件为 0 字节云端占位符导致打不开）
        fs.sort(key=lambda f: (f.stat().st_size == 0, f.suffix.lower() not in engine.RAW_EXT, f.name))
        main = fs[0]
        out.append({"path": str(main), "name": main.name, "kind": "raw" if main.suffix.lower() in engine.RAW_EXT else "image",
                    "pair": [f.name for f in fs[1:]], "edited": paths.record_path(str(main)).is_file()})
    return out


_THUMB_SEM = threading.BoundedSemaphore(2)
_INTERACTIVE_LOCK = threading.Condition()
_INTERACTIVE_ACTIVE = 0
LAST_USER_TS = 0.0


def touch_user_activity():
    global LAST_USER_TS
    LAST_USER_TS = time.monotonic()


class _InteractivePriority:
    def __enter__(self):
        global _INTERACTIVE_ACTIVE
        touch_user_activity()
        with _INTERACTIVE_LOCK:
            _INTERACTIVE_ACTIVE += 1

    def __exit__(self, *exc):
        global _INTERACTIVE_ACTIVE
        with _INTERACTIVE_LOCK:
            _INTERACTIVE_ACTIVE = max(0, _INTERACTIVE_ACTIVE - 1)
            if _INTERACTIVE_ACTIVE == 0:
                _INTERACTIVE_LOCK.notify_all()


def _wait_if_interactive(timeout: float = 0.4):
    with _INTERACTIVE_LOCK:
        if _INTERACTIVE_ACTIVE > 0:
            _INTERACTIVE_LOCK.wait(timeout=timeout)


def _quartz_thumbnail(p: Path, side: int):
    """macOS ImageIO 极速缩略图：
    · RAW：仅提取机内嵌入 JPEG 预览（绝不触发整张 80MB RAW 解马赛克）；若 IFD0 缩略图过小则交由 rawpy.extract_thumb 取大图；
    · JPEG/HEIC/TIFF：使用 FromImageAlways 硬件缩放至目标尺寸（避免命中相机 JPG 内嵌的 160×120 微缩 EXIF 图）。"""
    import sys
    if sys.platform != "darwin":
        return None
    is_raw = p.suffix.lower() in engine.RAW_EXT
    try:
        import objc
        import Quartz
        from Foundation import NSDictionary, NSURL
        from PIL import Image
        with objc.autorelease_pool():
            src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(p)), None)
            if src is None:
                return None
            if is_raw:
                opts = NSDictionary.dictionaryWithDictionary_({
                    Quartz.kCGImageSourceCreateThumbnailFromImageIfAbsent: False,
                    Quartz.kCGImageSourceCreateThumbnailFromImageAlways: False,
                    Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
                    Quartz.kCGImageSourceThumbnailMaxPixelSize: max(320, int(side)),
                })
            else:
                opts = NSDictionary.dictionaryWithDictionary_({
                    Quartz.kCGImageSourceCreateThumbnailFromImageAlways: True,
                    Quartz.kCGImageSourceCreateThumbnailWithTransform: True,
                    Quartz.kCGImageSourceThumbnailMaxPixelSize: max(320, int(side)),
                })
            cg = Quartz.CGImageSourceCreateThumbnailAtIndex(src, 0, opts)
            if cg is None:
                return None
            w, h = Quartz.CGImageGetWidth(cg), Quartz.CGImageGetHeight(cg)
            if w <= 0 or h <= 0:
                return None
            if is_raw and side >= 800 and max(w, h) < 640:
                return None
            bpr = w * 4
            buf = bytearray(h * bpr)
            ctx = Quartz.CGBitmapContextCreate(
                buf, w, h, 8, bpr, Quartz.CGColorSpaceCreateDeviceRGB(),
                Quartz.kCGImageAlphaPremultipliedLast | Quartz.kCGBitmapByteOrder32Big,
            )
            if ctx is None:
                return None
            Quartz.CGContextDrawImage(ctx, Quartz.CGRectMake(0, 0, w, h), cg)
            arr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 4))[..., :3].copy()
            return Image.fromarray(arr, "RGB")
    except Exception:                                   # noqa: BLE001
        return None


_EOTF_U8_LUTS: dict[str, np.ndarray] = {}
_ADOBE_GAMMA = 563.0 / 256.0
_ADOBE_INV_GAMMA = 256.0 / 563.0
# Bradford D50 -> D65 Linear ProPhoto RGB -> Linear sRGB（用于线性 ProPhoto TIFF/EXR 预览色准还原）
_PROPHOTO_TO_SRGB = np.array([
    [2.0341930, -0.7274200, -0.3067660],
    [-0.2288270, 1.2317290, -0.0029220],
    [-0.0085650, -0.1532730, 1.1618390],
], dtype=np.float32)


def _u8_eotf_lut(curve: str) -> np.ndarray:
    """8-bit → float32 精确线性光查找表（区分 sRGB/Display P3、Adobe RGB 与 ProPhoto/ROMM RGB）。"""
    hit = _EOTF_U8_LUTS.get(curve)
    if hit is not None:
        return hit
    u = np.arange(256, dtype=np.float64) / 255.0
    if curve == "adobe":
        lut = (u ** _ADOBE_GAMMA).astype(np.float32)
    elif curve == "prophoto":
        lut = np.where(u < (16.0 / 512.0), u / 16.0, u ** 1.8).astype(np.float32)
    else:
        lut = np.where(u <= 0.04045, u / 12.92, ((u + 0.055) / 1.055) ** 2.4).astype(np.float32)
    _EOTF_U8_LUTS[curve] = lut
    return lut


def _icc_profile_desc(icc_bytes: bytes) -> str:
    """通过 Pillow ImageCms 读取精确的 ICC desc 描述名，避免版权/创建者字段里的 'Adobe' 导致 sRGB/P3 误判。"""
    import io
    try:
        from PIL import ImageCms
        return (ImageCms.getProfileDescription(ImageCms.ImageCmsProfile(io.BytesIO(icc_bytes))) or "").strip()
    except Exception:
        return ""


def _detect_transfer_and_icc(pil_im, is_linear_ext: bool = False) -> tuple[str, bytes | None]:
    """根据精确 ICC desc 描述名、位深/文件类型与 EXIF SubIFD ColorSpace (0xA001) 识别真实传输曲线。"""
    icc_bytes = pil_im.info.get("icc_profile")
    if icc_bytes:
        desc = _icc_profile_desc(icc_bytes).lower()
        if "adobe rgb" in desc or "adobergb" in desc:
            return "adobe", icc_bytes
        if "prophoto" in desc or "romm" in desc:
            return ("linear_prophoto" if "linear" in desc else "prophoto"), icc_bytes
        if "linear" in desc:
            return "linear", icc_bytes
        return "srgb", icc_bytes
    if is_linear_ext:
        # 仅无 ICC 的 16-bit / float TIFF 或 EXR 按线性 ProPhoto 处理（与 engine.py 约定一致）；8-bit 无 ICC TIFF 按 sRGB 处理防双重伽马
        if pil_im.mode in ("I;16", "I;16B", "I;16L", "F", "RGB;16") or getattr(pil_im, "format", "") == "EXR":
            return "linear_prophoto", None
        return "srgb", None
    try:
        ex = pil_im.getexif()
        cs_tag = ex.get(0xA001) or ex.get_ifd(0x8769).get(0xA001)
        if cs_tag == 2:                                    # EXIF Uncalibrated + 相机 Adobe RGB 模式
            from . import icc
            return "adobe", icc.get("adobe")
    except Exception:
        pass
    return "srgb", None


def _to_linear_f32(arr: np.ndarray, curve: str) -> np.ndarray:
    """将 uint8 / uint16 / float 图像精确变换到 float32 线性光空间（兼容 8/16/32 位，无 cv2.LUT 位深断言风险）。"""
    if curve in ("linear", "linear_prophoto"):
        if arr.dtype == np.uint8:
            return arr.astype(np.float32) * np.float32(1.0 / 255.0)
        if arr.dtype == np.uint16:
            return arr.astype(np.float32) * np.float32(1.0 / 65535.0)
        return np.clip(np.nan_to_num(arr.astype(np.float32), nan=0.0), 0.0, 1.0)
    if arr.dtype == np.uint8:
        lut = _u8_eotf_lut(curve)
        try:
            import cv2
            return cv2.LUT(arr, lut)
        except Exception:
            return lut[arr]
    if arr.dtype == np.uint16:
        x = arr.astype(np.float32) * np.float32(1.0 / 65535.0)
    else:
        x = np.clip(np.nan_to_num(arr.astype(np.float32), nan=0.0), 0.0, 1.0)
    if curve == "adobe":
        return np.power(np.maximum(x, 0.0), np.float32(_ADOBE_GAMMA))
    if curve == "prophoto":
        return np.where(x < np.float32(16.0 / 512.0), x * np.float32(1.0 / 16.0),
                        np.power(np.maximum(x, 0.0), np.float32(1.8)))
    return np.where(x <= np.float32(0.04045), x * np.float32(1.0 / 12.92),
                    np.power((x + np.float32(0.055)) * np.float32(1.0 / 1.055), np.float32(2.4)))


def _encode_oetf_u8(lin_f32: np.ndarray, curve: str) -> np.ndarray:
    """在小尺寸 float32 线性图上直接按解析公式计算精确 OETF（消除均匀表在暗部的量化断层）。"""
    x = np.clip(lin_f32, 0.0, 1.0)
    if curve == "adobe":
        enc = np.power(x, np.float32(_ADOBE_INV_GAMMA))
    elif curve == "prophoto":
        enc = np.where(x < np.float32(1.0 / 512.0), x * np.float32(16.0),
                       np.power(np.maximum(x, np.float32(1.0 / 512.0)), np.float32(1.0 / 1.8)))
    else:                                                  # sRGB / Display P3 / linear 预览统一编码至 sRGB 曲线
        enc = np.where(x <= np.float32(0.0031308), x * np.float32(12.92),
                       np.float32(1.055) * np.power(np.maximum(x, np.float32(0.0031308)), np.float32(1.0 / 2.4)) - np.float32(0.055))
    return np.clip(np.rint(enc * np.float32(255.0)), 0.0, 255.0).astype(np.uint8)


def _apply_exif_orientation_pil(im, ori: int):
    """按 EXIF Orientation (1..8) 执行精确无损像素置换（在小图上执行，与缩放前旋转数学等价）。"""
    from PIL import Image
    T = getattr(Image, "Transpose", Image)
    op = {
        2: T.FLIP_LEFT_RIGHT,
        3: T.ROTATE_180,
        4: T.FLIP_TOP_BOTTOM,
        5: T.TRANSPOSE,
        6: T.ROTATE_270,
        7: T.TRANSVERSE,
        8: T.ROTATE_90,
    }.get(int(ori or 1))
    return im.transpose(op) if op is not None else im


def _hq_downsize_to_pil(rgb_or_bgr: np.ndarray, side: int, is_bgr: bool = False, curve: str = "srgb"):
    """经二次色彩科学审核的最高画质缩放：
    1. 按真实曲线（sRGB/P3、Adobe RGB、ProPhoto、线性 ProPhoto）精确解码为 float32 线性光（兼容 uint8/uint16/float32）；
    2. 按降采倍率自适应选择线性光核：ratio ≥ 2.0 用无负瓣精确面积积分（INTER_AREA / Pillow mode='F' BOX），
       1.0 < ratio < 2.0 用双三次插值保锐度（避免小倍率箱式滤波偏软）；
    3. 线性 ProPhoto 图自动经 Bradford 矩阵转到 sRGB 原色，再用 float32 解析式计算 OETF，零暗部量化断层与色域错配。"""
    from PIL import Image
    h, w = rgb_or_bgr.shape[:2]
    if max(h, w) <= side and rgb_or_bgr.dtype == np.uint8 and curve not in ("linear", "linear_prophoto"):
        arr = rgb_or_bgr[..., ::-1] if is_bgr else rgb_or_bgr
        return Image.fromarray(np.ascontiguousarray(arr, dtype=np.uint8), "RGB")
    lin = _to_linear_f32(rgb_or_bgr, curve)
    if max(h, w) > side:
        ratio = max(h, w) / float(side)
        s = side / max(h, w)
        nh, nw = max(1, int(round(h * s))), max(1, int(round(w * s)))
        try:
            import cv2
            interp = cv2.INTER_AREA if ratio >= 2.0 else cv2.INTER_CUBIC
            small_lin = cv2.resize(lin, (nw, nh), interpolation=interp)
        except Exception:
            R = getattr(Image, "Resampling", Image)
            filt = R.BOX if ratio >= 2.0 else R.BICUBIC
            small_lin = np.stack([
                np.asarray(Image.fromarray(lin[..., c], mode="F").resize((nw, nh), resample=filt), dtype=np.float32)
                for c in range(3)
            ], axis=-1)
    else:
        small_lin = lin
    if is_bgr:
        small_lin = small_lin[..., ::-1]
    if curve == "linear_prophoto":
        small_lin = np.einsum("ij,hwj->hwi", _PROPHOTO_TO_SRGB, small_lin)
    out_curve = "srgb" if curve in ("linear", "linear_prophoto") else curve
    small_u8 = _encode_oetf_u8(small_lin, out_curve)
    return Image.fromarray(np.ascontiguousarray(small_u8), "RGB")


def inspect_photo(path: str) -> dict:
    """点选照片时的零解码快览元信息：仅读文件头尺寸与格式分类（<2ms），不触发 rawpy 解马赛克或像素解压。"""
    p = Path(path)
    suf = p.suffix.lower()
    if suf in engine.RAW_EXT:
        kind, note = "raw", ""
    elif suf in engine.LINEAR_EXT:
        kind, note = "linear", ""
    elif suf in engine.DISPLAY_EXT:
        kind, note = "display", "这是相机直出的 JPEG 等显示用图片：高光、暗部的余量有限，效果不如 RAW"
    else:
        raise ValueError(f"不支持的文件类型：{p.suffix}")

    ap = os.path.abspath(str(p))
    with engine._CACHE_LOCK:
        sz = engine._RAW_SIZE_CACHE.get(ap)
    if sz is None:
        import sys
        if sys.platform == "darwin":
            try:
                import objc
                import Quartz
                from Foundation import NSDictionary, NSURL
                with objc.autorelease_pool():
                    opts = NSDictionary.dictionaryWithDictionary_({Quartz.kCGImageSourceShouldCache: False})
                    src = Quartz.CGImageSourceCreateWithURL(NSURL.fileURLWithPath_(str(p)), opts)
                    if src is not None:
                        props = Quartz.CGImageSourceCopyPropertiesAtIndex(src, 0, opts)
                        if props:
                            w = int(props.get(Quartz.kCGImagePropertyPixelWidth) or 0)
                            h = int(props.get(Quartz.kCGImagePropertyPixelHeight) or 0)
                            ori = int(props.get(Quartz.kCGImagePropertyOrientation) or 1)
                            if ori in (5, 6, 7, 8):
                                w, h = h, w
                            if w >= 600 and h >= 600:
                                sz = (w, h)
            except Exception:                           # noqa: BLE001
                sz = None
    if sz is None and kind == "raw":
        try:
            import exifread
            with open(p, "rb") as f:
                tags = exifread.process_file(f, details=False, stop_tag="EXIF ExifImageLength")
            vals = []
            for k in ("EXIF ExifImageWidth", "EXIF ExifImageLength", "Image ImageWidth", "Image ImageLength"):
                if k in tags:
                    vals.append(int(str(tags[k]).split()[0]))
            if len(vals) >= 2 and min(vals[:2]) >= 600:
                w, h = vals[0], vals[1]
                ori = str(tags.get("Image Orientation", ""))
                if any(x in ori for x in ("90", "270", "5", "6", "7", "8")):
                    w, h = h, w
                sz = (w, h)
        except Exception:                               # noqa: BLE001
            sz = None
    if sz is None and kind == "raw":
        try:
            import rawpy
            with rawpy.imread(str(p)) as raw:
                rs = raw.sizes
                w, h = int(rs.width), int(rs.height)
                if getattr(rs, "flip", 0) in (5, 6):
                    w, h = h, w
                sz = (w, h)
        except Exception:                               # noqa: BLE001
            sz = (0, 0)
    if sz is None:
        try:
            if suf in (".heic", ".heif", ".hif"):
                import pillow_heif
                pillow_heif.register_heif_opener()
            from PIL import Image
            with Image.open(p) as im:
                w, h = im.size
                ori = int(im.getexif().get(274, 1) or 1)
                if ori in (5, 6, 7, 8):
                    w, h = h, w
                sz = (w, h)
        except Exception:                               # noqa: BLE001
            sz = (0, 0)
    if sz and sz[0] > 0:
        with engine._CACHE_LOCK:
            engine._RAW_SIZE_CACHE[ap] = sz
    return {"path": str(p), "name": p.name, "size": sz or (0, 0), "kind": kind, "note": note, "load_ms": 0,
            "deferred": True, "card_safe": paths.is_camera_card(p), "export_dir": str(paths.export_dir(str(p)))}


def thumbnail(path: str, side: int = 320, subsampling: str | int = "444") -> bytes:
    """文件列表与 1440P 原片快览缩略图（画质优先模式，支持可选 444 / 422 / 420 色度采样）：
    · 禁用有损 DCT 降采（draft），全精度解码内嵌或原图；
    · 按真实色彩空间曲线（sRGB/P3、Adobe RGB、线性 TIFF）在 float32 线性光空间做无负瓣面积积分，再解析式编码 OETF；
    · 支持 444（默认零色度损失）/ 422 / 420 色度采样并完整保留内嵌或推导的 ICC 色彩配置。"""
    import hashlib
    import io
    from PIL import Image
    from .export import normalize_subsampling
    side = max(160, min(2560, int(side or 320)))
    sub_key, sub_code = normalize_subsampling(subsampling)
    p = Path(path)
    st = p.stat()
    key = hashlib.sha1(f"{p.resolve()}|{st.st_size}|{int(st.st_mtime)}|{side}|hq2-{sub_key}".encode()).hexdigest()[:20]
    cache = paths.THUMB_DIR / f"{key}.jpg"
    if cache.is_file():
        return cache.read_bytes()
    if side <= 400:
        _wait_if_interactive(0.45)
    with _THUMB_SEM:
        if cache.is_file():
            return cache.read_bytes()
        icc_bytes: bytes | None = None
        ori = 1
        suf = p.suffix.lower()
        im = _quartz_thumbnail(p, side) if (suf in engine.RAW_EXT or suf in (".heic", ".heif", ".hif")) else None
        from_quartz = im is not None
        if im is None and suf in engine.RAW_EXT:
            try:
                import rawpy
                with rawpy.imread(str(p)) as raw:
                    raw_flip = int(getattr(raw.sizes, "flip", 0) or 0)
                    th = raw.extract_thumb()
                if th.format == rawpy.ThumbFormat.JPEG:
                    with Image.open(io.BytesIO(th.data)) as hdr:
                        ori = int(hdr.getexif().get(274, 1) or 1)
                        curve, icc_bytes = _detect_transfer_and_icc(hdr, is_linear_ext=False)
                    if ori == 1 and raw_flip in (3, 5, 6):
                        ori = {3: 3, 5: 8, 6: 6}[raw_flip]
                    try:
                        import cv2
                        bgr = cv2.imdecode(np.frombuffer(th.data, dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                        if bgr is not None:
                            im = _hq_downsize_to_pil(bgr, side, is_bgr=True, curve=curve)
                    except Exception:
                        pass
                    if im is None:
                        with Image.open(io.BytesIO(th.data)) as pil_th:
                            im = _hq_downsize_to_pil(np.asarray(pil_th.convert("RGB")), side, is_bgr=False, curve=curve)
                else:
                    if raw_flip in (3, 5, 6):
                        ori = {3: 3, 5: 8, 6: 6}[raw_flip]
                    im = _hq_downsize_to_pil(np.asarray(th.data), side, is_bgr=False, curve="srgb")
                im = _apply_exif_orientation_pil(im, ori)
            except Exception:
                im = None
        if im is None:
            if suf in (".heic", ".heif", ".hif"):
                import pillow_heif
                pillow_heif.register_heif_opener()
            is_lin = suf in engine.LINEAR_EXT
            if suf == ".exr":
                try:
                    import OpenImageIO as oiio
                    inp = oiio.ImageInput.open(str(p))
                    if inp is not None:
                        px = np.asarray(inp.read_image("float"), dtype=np.float32)
                        inp.close()
                        if px.ndim == 2:
                            px = np.stack([px, px, px], axis=-1)
                        im = _hq_downsize_to_pil(px[..., :3], side, is_bgr=False, curve="linear_prophoto")
                except Exception:
                    im = None
            if im is None:
                with Image.open(p) as src_im:
                    ori = int(src_im.getexif().get(274, 1) or 1)
                    curve, icc_bytes = _detect_transfer_and_icc(src_im, is_linear_ext=is_lin)
                    if suf in (".jpg", ".jpeg") and src_im.mode == "RGB":
                        try:
                            import cv2
                            bgr = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
                            if bgr is not None:
                                im = _hq_downsize_to_pil(bgr, side, is_bgr=True, curve=curve)
                        except Exception:
                            pass
                    if im is None:
                        if src_im.mode in ("I;16", "I;16B", "I;16L", "F"):
                            arr = np.asarray(src_im)
                            arr = np.stack([arr, arr, arr], axis=-1)
                        elif src_im.mode == "RGB":
                            arr = np.asarray(src_im)
                        else:
                            # 调色板 P、CMYK、RGBA、YCbCr、LAB、L 一律先经 Pillow 正确转 RGB，避免索引值当灰度或 CMYK 通道截断反色
                            arr = np.asarray(src_im.convert("RGB"))
                        im = _hq_downsize_to_pil(arr, side, is_bgr=False, curve=curve)
                if curve == "linear_prophoto":
                    icc_bytes = None
                im = _apply_exif_orientation_pil(im, ori)
        elif from_quartz and max(im.size) > side:
            resample = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
            im.thumbnail((side, side), resample=resample, reducing_gap=None)
        b = io.BytesIO()
        save_kw = {"quality": 96 if side >= 1000 else 92, "subsampling": sub_code, "optimize": True}
        if icc_bytes:
            save_kw["icc_profile"] = icc_bytes
        im.save(b, "JPEG", **save_kw)
        data = b.getvalue()
        try:
            paths.THUMB_DIR.mkdir(parents=True, exist_ok=True)
            cache.write_bytes(data)
        except OSError:
            pass
        return data


# ───────────────────────── 当前照片 ─────────────────────────

class Session:
    def __init__(self):
        self.lock = threading.Lock()
        self.path = ""
        self.decode = {}           # 读 RAW 用的设置（白平衡、镜头校正），变了要重新读
        self.preview_src = None    # 缩小到 PREVIEW_SIDE (1600) 的线性 ProPhoto
        self.preview_fast = None   # 缩小到 FAST_PREVIEW_SIDE (960) 的线性 ProPhoto（拖动滑块用）
        self.full_size = (0, 0)
        self.kind = ""
        self.note = ""
        self.renderer = engine.Renderer()
        self._cache: dict = {}     # 设置 → 预览 JPEG（最近几张）
        self._src_lru: dict = {}   # (path, wb, lens_correction) → 已解码预览包（最近 8 张，往返点选 0ms）
        self._latest_seq: dict = {}
        self.src_token = 0         # 每次（重新）读取原图加一：渲染器据此判断负片缓存是否还能用
        self.preview_from = "half"  # 小预览来自：half 半尺寸快速解码／fine、fast、apple 完整解码（放大查看后重建）

    def open(self, path: str, s: dict) -> dict:
        s = engine.normalize(s)
        cnr = round(float(s["raw_chroma_nr"]), 3)
        dec = {"wb": s["wb"], "lens_correction": s["lens_correction"], "raw_chroma_nr": cnr}
        lru_key = (path, s["wb"], bool(s["lens_correction"]), cnr)
        with _InteractivePriority():
            with self.lock:
                if path == self.path and dec == self.decode and self.preview_src is not None:
                    return {"path": self.path, "name": Path(self.path).name, "size": self.full_size, "kind": self.kind,
                            "note": self.note, "load_ms": 0, "card_safe": paths.is_camera_card(self.path),
                            "export_dir": str(paths.export_dir(self.path))}
                hit = self._src_lru.pop(lru_key, None)
                if hit is not None:
                    self._src_lru[lru_key] = hit
                    self.preview_src, self.preview_fast, self.full_size, self.kind, self.note, self.src_token, self.preview_from = hit
                    self.path, self.decode = path, dec
                    self._cache.clear()
                    return {"path": self.path, "name": Path(self.path).name, "size": self.full_size, "kind": self.kind,
                            "note": self.note, "load_ms": 0, "card_safe": paths.is_camera_card(self.path),
                            "export_dir": str(paths.export_dir(self.path))}
            # 解码放到锁外（仅更新状态时拿锁），避免后台缩略图或轮询阻塞主状态锁
            t0 = time.time()
            src = engine.load_source(path, **dec, preview=True)      # RAW 半尺寸快速解码 + GPU 镜头校正 + 3x3 融合矩阵
            p_src = engine.downsize(src.image, engine.PREVIEW_SIDE)
            p_fast = engine.downsize(p_src, engine.FAST_PREVIEW_SIDE)
            f_sz, knd, nt = engine.full_size(path, src), src.kind, src.note
            del src
            load_ms = int((time.time() - t0) * 1000)
        with self.lock:
            self.src_token += 1
            tok = self.src_token
            self.preview_src, self.preview_fast = p_src, p_fast
            self.full_size, self.kind, self.note = f_sz, knd, nt
            self.path, self.decode = path, dec
            self.preview_from = "half"
            self._cache.clear()
            self._src_lru[lru_key] = (p_src, p_fast, f_sz, knd, nt, tok, "half")
            evicted = False
            while len(self._src_lru) > 5:
                self._src_lru.pop(next(iter(self._src_lru)))
                evicted = True
        if evicted:
            _clear_gpu_cache()
        return {"path": self.path, "name": Path(self.path).name, "size": self.full_size, "kind": self.kind,
                "note": self.note, "load_ms": load_ms, "card_safe": paths.is_camera_card(self.path),
                "export_dir": str(paths.export_dir(self.path))}

    def prefetch(self, path: str, s: dict) -> None:
        """空闲时在后台静默预解码下一张相邻照片（若前台有交互立即放弃，不抢带宽）。"""
        if not path or not Path(path).is_file() or _INTERACTIVE_ACTIVE > 0:
            return
        s = engine.normalize(s)
        cnr = round(float(s["raw_chroma_nr"]), 3)
        dec = {"wb": s["wb"], "lens_correction": s["lens_correction"], "raw_chroma_nr": cnr}
        lru_key = (path, s["wb"], bool(s["lens_correction"]), cnr)
        with self.lock:
            if lru_key in self._src_lru or (path == self.path and dec == self.decode and self.preview_src is not None):
                return
        try:
            src = engine.load_source(path, **dec, preview=True)
            if _INTERACTIVE_ACTIVE > 0:
                return
            p_src = engine.downsize(src.image, engine.PREVIEW_SIDE)
            p_fast = engine.downsize(p_src, engine.FAST_PREVIEW_SIDE)
            f_sz, knd, nt = engine.full_size(path, src), src.kind, src.note
            del src
            with self.lock:
                self.src_token += 1
                self._src_lru[lru_key] = (p_src, p_fast, f_sz, knd, nt, self.src_token, "half")
                while len(self._src_lru) > 5:
                    self._src_lru.pop(next(iter(self._src_lru)))
        except Exception:                               # noqa: BLE001
            pass

    def lock_exposure(self, path: str, s: dict) -> dict:
        """同场戏 / 连拍组参考测光锁定：测量当前照片在自动曝光下的实际测光补偿 ae_ev，
        将 (auto_exposure=True, exposure_ev=c) 转换为等效的固定曝光 (auto_exposure=False, exposure_ev=ae_ev+c)，
        从而在跨照片复制粘贴设置时彻底消除同机位连拍因背景亮暗变化引起的自动曝光呼吸感。"""
        s = engine.normalize(s)
        target = path or self.path
        if not target:
            raise ValueError("请先打开一张照片")
        self.open(target, s)
        with self.lock:
            src_arr = self.preview_fast if self.preview_fast is not None else self.preview_src
        if src_arr is None:
            raise ValueError("请先打开一张照片")
        ae_ev = 0.0
        try:
            from spektrafilm.utils.autoexposure import measure_autoexposure_ev
            from .accel.gpu_sim import small_preview
            small = small_preview(src_arr)
            ae_ev = float(measure_autoexposure_ev(
                np.asarray(small, dtype=np.float64), "ProPhoto RGB", False, method=s["ae_method"]
            ))
        except Exception:
            # 替身环境回退：按中灰 0.18 估算等效 EV
            mean_v = max(1e-4, float(np.mean(src_arr)))
            ae_ev = float(np.log2(0.18 / mean_v))
        base_ev = float(s.get("exposure_ev") or 0.0) if s.get("auto_exposure", True) else 0.0
        locked_ev = round(max(-5.0, min(5.0, (ae_ev + base_ev) if s.get("auto_exposure", True) else float(s.get("exposure_ev") or 0.0))), 2)
        new_s = {**s, "auto_exposure": False, "exposure_ev": locked_ev}
        return {"ae_ev": round(ae_ev, 2), "locked_ev": locked_ev, "settings": new_s}

    def adopt_full(self, path: str, s: dict, img: np.ndarray) -> bool:
        """放大查看／冲洗完整解码了同一张照片：用它重建小预览（和导出用同一份解码，预览和成品一致）。
        只在照片和白平衡、镜头校正、RAW 去彩噪都相同时替换；之后的预览就用它。"""
        s = engine.normalize(s)
        cnr = round(float(s["raw_chroma_nr"]), 3)
        dec = {"wb": s["wb"], "lens_correction": s["lens_correction"], "raw_chroma_nr": cnr}
        p_src = engine.downsize(np.asarray(img, dtype=np.float32), engine.PREVIEW_SIDE)
        p_fast = engine.downsize(p_src, engine.FAST_PREVIEW_SIDE)
        dmode = engine.decode_mode(s)
        with self.lock:
            cur_cnr = round(float(self.decode.get("raw_chroma_nr", engine.DEFAULTS["raw_chroma_nr"])), 3)
            if (path != self.path or self.decode.get("wb") != dec["wb"]
                    or bool(self.decode.get("lens_correction")) != bool(dec["lens_correction"])
                    or cur_cnr != cnr):
                return False
            self.decode = dec
            self.preview_src, self.preview_fast = p_src, p_fast
            self.preview_from = dmode
            self._cache.clear()
            self.src_token += 1
            lru_key = (path, s["wb"], bool(s["lens_correction"]), cnr)
            self._src_lru[lru_key] = (p_src, p_fast, self.full_size, self.kind, self.note, self.src_token, dmode)
        return True

    def preview(self, s: dict, grain: bool = False, fast: bool = False, seq: int = 0, client: str = "",
                path: str = "") -> tuple[bytes | None, int]:
        touch_user_activity()
        s = engine.normalize(s)
        if client and seq > 0:
            with self.lock:
                self._latest_seq[client] = max(self._latest_seq.get(client, 0), seq)
                if len(self._latest_seq) > 32:
                    self._latest_seq = {client: self._latest_seq[client]}
        target = path or self.path
        info = self.open(target, s)              # 按需在点击「冲印」时才首次读取原图，命中缓存时 0ms
        self.last_load_ms = int(info.get("load_ms") or 0)
        if client and seq > 0:
            with self.lock:
                if seq < self._latest_seq.get(client, 0):
                    return None, 0
        use_fast = bool(fast and not grain and self.preview_fast is not None)
        key = (self.src_token, engine.settings_key(s), grain, use_fast)
        with self.lock:
            hit = self._cache.get(key)
            src_arr = self.preview_fast if use_fast else self.preview_src
            tok = self.src_token
        if hit:
            return hit, 0
        out = self.renderer.render(src_arr, s, preview=True, preview_grain=grain, src_token=tok)
        jpg = engine.to_jpeg_bytes(out, quality=82 if use_fast else 90)
        with self.lock:
            self._cache[key] = jpg
            while len(self._cache) > 18:
                self._cache.pop(next(iter(self._cache)))
        return jpg, self.renderer.last_ms

    def contact_sheet(self, items: list[dict], side: int = 360) -> list[dict]:
        """暗房接触印相（同图多片对比）：把当前照片缩小到 side，按 items 里的每组设置各渲染一张小样。
        M1 性能优化：渲染前按 clean_key(s) 分组排序以最大化复用同胶卷负片缓存，返回时恢复原始展示顺序，结束即归还 Metal 显存池。"""
        import base64
        if not self.path or self.preview_src is None:
            raise ValueError("请先打开一张照片")
        side = max(180, min(640, int(side or 360)))
        with self.lock:
            small = engine.downsize(self.preview_src, side)
            tok = f"cs-{self.src_token}-{side}"
        avail = set(engine.spektrafilm_status().get("profiles") or ())
        work = []
        for idx, it in enumerate((items or [])[:16]):
            s = engine.normalize(it.get("settings"))
            if avail and (s["film"] not in avail or (not engine.stocks.is_positive(s["film"]) and s["paper"] not in avail)):
                continue
            work.append((idx, engine.clean_key(s), it, s))
        work.sort(key=lambda x: (x[1], x[0]))
        r = engine.Renderer()
        results: dict[int, dict] = {}
        try:
            for idx, _ck, it, s in work:
                rgb = r.render(small, s, preview=True, preview_grain=False, src_token=tok)
                jpg = engine.to_jpeg_bytes(rgb, quality=82)
                results[idx] = {
                    "id": str(it.get("id") or ""),
                    "name": str(it.get("name") or engine.describe(s)),
                    "group": str(it.get("group") or ""),
                    "note": str(it.get("note") or ""),
                    "label": engine.describe(s),
                    "settings": s,
                    "ms": r.last_ms,
                    "reused": bool(r.last_staged),
                    "image": "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii"),
                }
        finally:
            r.reset()
            _clear_gpu_cache()
        return [results[i] for i in sorted(results)]


SESSION = Session()
VIEWER = engine.Viewer()       # 放大查看：独立窗口按原图分辨率渲染视口（复用磁盘缓冲区）
VIEWER.on_source = SESSION.adopt_full   # 完整解码后顺便重建主窗口的小预览

# 跨窗口放大查看状态同步总线（解决 macOS WKWebView 一体窗口跨域 iframe 与独立顶层窗口之间 localStorage 分区隔离导致「无照片」的问题）
_VIEWER_SYNC_LOCK = threading.Lock()
_VIEWER_SYNC_STATE: dict = {"seq": 0, "path": "", "settings": {}, "theme": "dark", "ts": 0}


def set_viewer_state(path: str = "", settings: dict | None = None, theme: str | None = None) -> dict:
    with _VIEWER_SYNC_LOCK:
        seq = int(_VIEWER_SYNC_STATE["seq"]) + 1
        st = {
            "seq": seq,
            "path": str(path or ""),
            "settings": engine.normalize(settings) if settings is not None else dict(_VIEWER_SYNC_STATE.get("settings") or engine.DEFAULTS),
            "theme": (str(theme) if theme in ("dark", "light") else str(_VIEWER_SYNC_STATE.get("theme") or "dark")),
            "ts": int(time.time() * 1000),
        }
        _VIEWER_SYNC_STATE.clear()
        _VIEWER_SYNC_STATE.update(st)
        return dict(st)


def get_viewer_state() -> dict:
    with _VIEWER_SYNC_LOCK:
        return dict(_VIEWER_SYNC_STATE)


# ───────────────────────── 导出队列 ─────────────────────────

def pipeline_depth() -> int:
    """导出流水线深度（1～3），来自硬件配置；当 Photo-cull-GeRE 正在高负载筛图且内存 ≤ 16GB 时主动降为 1 级避让。"""
    try:
        from .accel import hw
        cfg = hw.config()
        depth = int(cfg["derived"]["pipeline"])
        gb = (cfg.get("detected", {}).get("mem_bytes") or 0) / 2 ** 30
        if peer_busy() and (gb <= 16.5 or gb == 0):
            return 1
        return depth
    except Exception:
        return 1


class Exporter:
    """全尺寸导出放在后台，界面轮询进度。

    流水线（深度由硬件配置决定）：
      读取线程：解码原图（rawpy 等，CPU）→ 就绪队列
      计算线程：模拟（GPU 或 CPU）→ 写出队列
      写出线程：编码保存 JPEG／HEIF／HDR HEIF、写元数据和设置记录
    深度 1 时三步在同一个线程里依次做（内存小的机器）；深度 2、3 时就绪队列能放 1、2 张已解码的原图。
    流水线只改变时间安排，每张图的计算和单独导出完全一样。"""

    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self.jobs: list[dict] = []
        self.renderer = engine.Renderer()
        self.lock = threading.Lock()
        self.depth = pipeline_depth()
        if self.depth <= 1:
            threading.Thread(target=self._serial, daemon=True, name="film-export").start()
        else:
            self.ready: queue.Queue = queue.Queue(maxsize=self.depth - 1)
            self.done: queue.Queue = queue.Queue(maxsize=1)
            threading.Thread(target=self._reader, daemon=True, name="film-read").start()
            threading.Thread(target=self._computer, daemon=True, name="film-compute").start()
            threading.Thread(target=self._writer, daemon=True, name="film-write").start()

    def add(self, path: str, s: dict, fmt: str = "jpeg", long_edge: int = 0, space: str = "",
            subsampling: str | int = "444") -> dict:
        from . import export
        s = engine.normalize(s)
        fmt, space = export.normalize(fmt, space)
        sub_key, _ = export.normalize_subsampling(subsampling)
        job = {"id": f"{int(time.time() * 1000)}", "path": path, "name": Path(path).name, "settings": s,
               "fmt": fmt, "space": space, "subsampling": sub_key, "long_edge": int(long_edge or 0),
               "state": "waiting", "stage": "", "out": "", "error": "", "seconds": 0, "label": engine.describe(s),
               "backend": "", "times": {}, "decode": "", "tier": engine.TIERS[s["tier"]]["label"]}
        with self.lock:
            self.jobs.append(job)
            self.jobs[:] = self.jobs[-30:]
        self.q.put(job)
        return job

    def status(self) -> list[dict]:
        with self.lock:
            return [{k: v for k, v in j.items() if k not in ("settings", "_t0")} for j in self.jobs]

    # 三个步骤
    def _read(self, job):
        job["_t0"] = time.time()
        job.update(state="running", stage="读取原图")
        t = time.time()
        job["decode"] = engine.decode_mode(job["settings"])
        src = engine.load_source(job["path"], job["settings"]["wb"], job["settings"]["lens_correction"],
                                 decode=job["decode"], raw_chroma_nr=job["settings"]["raw_chroma_nr"])
        img = src.image if not job["long_edge"] else engine.downsize(src.image, job["long_edge"])
        del src
        job["times"]["read"] = round(time.time() - t, 2)
        return img

    def _compute(self, job, img):
        job["stage"] = "模拟负片、冲洗、印放和扫描"
        t = time.time()
        out = self.renderer.render(img, job["settings"], preview=False, out_space=job["space"])
        job["times"]["simulate"] = round(time.time() - t, 2)
        job["backend"] = self.renderer.backend
        return out

    def _write(self, job, out):
        job["stage"] = "保存"
        t = time.time()
        from . import export
        p = Path(job["path"])
        ext = export.extension(job["fmt"])
        base = f"{p.stem}_{engine.safe_name(job['label'])}" + ("_HDR" if job["fmt"] == "hdr" else "")
        out_dir = paths.export_dir(job["path"])
        dest = out_dir / f"{base}{ext}"
        n = 2
        while dest.exists():
            dest = dest.with_name(f"{base}-{n}{ext}")
            n += 1
        dest = engine.save_output(out, job["path"], dest, job["fmt"], job["space"],
                                  subsampling=job.get("subsampling", "444"))
        save_record(job["path"], job["settings"])
        job["times"]["write"] = round(time.time() - t, 2)
        job.update(state="done", stage="完成", out=str(dest), card_safe=paths.is_camera_card(job["path"]))

    def _fail(self, job, e):
        job.update(state="error", error=f"{type(e).__name__}: {e}")
        print(traceback.format_exc(), flush=True)

    def _finish(self, job):
        job["seconds"] = round(time.time() - job.get("_t0", time.time()), 1)
        _reclaim_memory()

    # 深度 1：依次做
    def _serial(self):
        while True:
            job = self.q.get()
            try:
                self._write(job, self._compute(job, self._read(job)))
            except Exception as e:                        # noqa: BLE001
                self._fail(job, e)
            finally:
                self._finish(job)

    # 深度 2～3：三个线程
    def _reader(self):
        while True:
            job = self.q.get()
            try:
                img = self._read(job)
                job["stage"] = "已读取，等待计算"
                self.ready.put((job, img))
            except Exception as e:                        # noqa: BLE001
                self._fail(job, e)
                self._finish(job)

    def _computer(self):
        while True:
            job, img = self.ready.get()
            try:
                out = self._compute(job, img)
                del img
                job["stage"] = "等待保存"
                self.done.put((job, out))
            except Exception as e:                        # noqa: BLE001
                self._fail(job, e)
                self._finish(job)

    def _writer(self):
        while True:
            job, out = self.done.get()
            try:
                self._write(job, out)
            except Exception as e:                        # noqa: BLE001
                self._fail(job, e)
            finally:
                self._finish(job)


EXPORTER = None


def exporter() -> Exporter:
    global EXPORTER
    if EXPORTER is None:
        EXPORTER = Exporter()
    return EXPORTER
