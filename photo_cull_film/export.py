# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""导出成品：JPEG、HEIF、HDR HEIF（自适应 HDR，仅 macOS），色彩空间 sRGB／Display P3／Adobe RGB。

· 色彩空间在模拟的最后一步就选好（spektrafilm 的输出色彩空间 + CAM16 色域压缩都按目标空间做），
  这里拿到的已经是目标空间、已编码（带传输曲线）的 0～1 浮点图；再嵌入 icc.py 生成的配置文件。
· JPEG：8 位，质量 95，4:4:4 不降色度采样（Pillow）。
· HEIF：10 位，质量 92，4:4:4（pillow-heif / libheif + x265），各平台相同。
· HDR HEIF：macOS 15 以上用系统 Core Image 写 Apple 自适应 HDR（SDR 基础图 + ISO 增益图）：
  基础图 = 正常的成品（Display P3）；HDR 版本 = 成品的高光按 hdr_expand 往上扩（默认最多 +2 档），
  系统据此生成增益图。支持 HDR 的屏幕上高光更亮，其他地方显示和普通成品一样。Windows 等其他平台不提供。
· 元数据：照片的 EXIF（拍摄参数等）用 exiv2 写进去（失败不影响成品）；方向统一写 1（像素已经转正）。
  HEIF：exiv2 不能写，先借一张临时 JPEG 取出 EXIF 字节，编码时交给 libheif。HDR HEIF 暂不带 EXIF。
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path

import numpy as np

from . import icc

FORMATS = {"jpeg": ("JPEG（8 位）", ".jpg"), "heif": ("HEIF（10 位）", ".heic"), "hdr": ("HDR HEIF（自适应 HDR）", ".heic")}
COLOR_SPACES = {"p3": "Display P3（推荐，苹果设备的屏幕）", "srgb": "sRGB（网页、旧设备）", "adobe": "Adobe RGB（印刷）"}
SUBSAMPLINGS = {"444": 0, "422": 1, "420": 2}
SUBSAMPLING_LABELS = {
    "444": "4:4:4（无损色度，推荐）",
    "422": "4:2:2（半色度均衡）",
    "420": "4:2:0（标准体积最小）",
}
DEFAULT_FORMAT, DEFAULT_SPACE, DEFAULT_SUBSAMPLING = "jpeg", "p3", "444"
HDR_HEADROOM_STOPS = 2.0


def subsamplings() -> dict:
    return dict(SUBSAMPLING_LABELS)


def normalize_subsampling(sub: str | int | None) -> tuple[str, int]:
    """统一色度采样参数：接受 '444'/'422'/'420'、'4:4:4'/'4:2:2'/'4:2:0' 或 Pillow 代码 0/1/2，返回 (key, pil_code)。"""
    if isinstance(sub, int) and not isinstance(sub, bool):
        rev = {0: "444", 1: "422", 2: "420"}
        k = rev.get(sub, DEFAULT_SUBSAMPLING)
        return k, SUBSAMPLINGS[k]
    s = str(sub or "").strip().replace(":", "")
    if s in ("0", "1", "2"):
        s = {"0": "444", "1": "422", "2": "420"}[s]
    k = s if s in SUBSAMPLINGS else DEFAULT_SUBSAMPLING
    return k, SUBSAMPLINGS[k]


def hdr_supported() -> bool:
    """HDR HEIF 只在 macOS 15 以上（Core Image 能从 SDR + HDR 两张图生成 ISO 增益图）。"""
    if sys.platform != "darwin":
        return False
    try:
        import platform
        return int(platform.mac_ver()[0].split(".")[0] or 0) >= 15
    except Exception:                                  # noqa: BLE001
        return False


def formats() -> dict:
    """界面用：可选的格式（当前平台不支持的不列出）。"""
    return {k: v[0] for k, v in FORMATS.items() if k != "hdr" or hdr_supported()}


def normalize(fmt: str | None, space: str | None) -> tuple[str, str]:
    fmt = fmt if fmt in FORMATS else DEFAULT_FORMAT
    if fmt == "hdr" and not hdr_supported():
        fmt = "heif"
    space = space if space in icc.SPACES else DEFAULT_SPACE
    if fmt == "hdr":
        space = "p3"                                   # 自适应 HDR 的基础图固定用 Display P3
    return fmt, space


def colour_name(space: str) -> str:
    return icc.SPACES[space][0]


def extension(fmt: str) -> str:
    return FORMATS[fmt][1]


# ───────────────────────── 编码 ─────────────────────────

def _quant(rgb01: np.ndarray, bits: int) -> np.ndarray:
    m = (1 << bits) - 1
    a = np.clip(np.nan_to_num(np.asarray(rgb01, dtype=np.float32), nan=0.0), 0.0, 1.0)
    return (a * m + 0.5).astype(np.uint16 if bits > 8 else np.uint8)


def encode_jpeg(rgb01: np.ndarray, space: str, quality: int = 95, subsampling: str | int = DEFAULT_SUBSAMPLING) -> bytes:
    from PIL import Image
    _, sub_code = normalize_subsampling(subsampling)
    b = io.BytesIO()
    Image.fromarray(_quant(rgb01, 8), "RGB").save(b, "JPEG", quality=quality, subsampling=sub_code, optimize=True,
                                                  icc_profile=icc.get(space))
    return b.getvalue()


def encode_heif(rgb01: np.ndarray, space: str, quality: int = 92, exif: bytes | None = None,
                subsampling: str | int = DEFAULT_SUBSAMPLING) -> bytes:
    """10 位 HEIF：pillow-heif 收 16 位数据（0～65535），按 10 位编码，支持 444/422/420 色度采样。"""
    import pillow_heif
    sub_key, _ = normalize_subsampling(subsampling)
    a = _quant(rgb01, 16)
    h, w = a.shape[:2]
    hf = pillow_heif.from_bytes(mode="RGB;16", size=(w, h), data=np.ascontiguousarray(a).tobytes())
    hf.info["icc_profile"] = icc.get(space)
    b = io.BytesIO()
    hf.save(b, quality=quality, chroma=int(sub_key), save_to_12bit=False, **({"exif": exif} if exif else {}))
    return b.getvalue()


def hdr_expand(sdr_linear: np.ndarray, headroom_stops: float = HDR_HEADROOM_STOPS, knee: float = 0.6) -> np.ndarray:
    """SDR 线性图 → HDR 线性图（同一色彩空间，1.0 = SDR 白）：亮度高于 knee 的部分按平滑曲线往上扩，
    最亮处乘 2^headroom_stops。暗部、中间调不变，颜色（各通道比例）不变。"""
    lum = sdr_linear @ np.array([0.2290, 0.6917, 0.0793], dtype=np.float32)        # Display P3 的 Y 系数
    t = np.clip((lum - knee) / (1.0 - knee), 0.0, 1.0)
    gain = 1.0 + (2.0 ** headroom_stops - 1.0) * t * t
    return (sdr_linear * gain[..., None]).astype(np.float32)


def _srgb_decode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


def write_hdr_heif(rgb01_p3: np.ndarray, out_path: Path, headroom_stops: float = HDR_HEADROOM_STOPS) -> None:
    """macOS：Core Image 写 Apple 自适应 HDR HEIF（10 位基础图 + 增益图）。rgb01_p3：Display P3、已编码。"""
    import Quartz
    from Foundation import NSURL, NSData
    sdr = np.clip(np.asarray(rgb01_p3, dtype=np.float32), 0.0, 1.0)
    hdr = hdr_expand(_srgb_decode(sdr), headroom_stops)
    h, w = sdr.shape[:2]

    def ci(img3: np.ndarray, cs_name):
        rgba = np.concatenate([img3, np.ones((h, w, 1), np.float32)], axis=-1).astype(np.float32)
        data = NSData.dataWithBytes_length_(np.ascontiguousarray(rgba).tobytes(), rgba.nbytes)
        cs = Quartz.CGColorSpaceCreateWithName(cs_name)
        return Quartz.CIImage.imageWithBitmapData_bytesPerRow_size_format_colorSpace_(
            data, w * 16, Quartz.CGSizeMake(w, h), Quartz.kCIFormatRGBAf, cs)
    sdr_ci = ci(sdr, Quartz.kCGColorSpaceDisplayP3)
    hdr_ci = ci(hdr, Quartz.kCGColorSpaceExtendedLinearDisplayP3)
    key = getattr(Quartz, "kCIImageRepresentationHDRImage", None)
    if key is None:
        raise RuntimeError("这台 Mac 的 Core Image 不支持写 HDR 增益图（需要 macOS 15 以上）")
    ctx = Quartz.CIContext.contextWithOptions_(None)
    url = NSURL.fileURLWithPath_(str(out_path))
    p3 = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceDisplayP3)
    opts = {key: hdr_ci}
    ok, err = ctx.writeHEIF10RepresentationOfImage_toURL_colorSpace_options_error_(sdr_ci, url, p3, opts, None)
    if not ok:
        raise RuntimeError(f"Core Image 写 HDR HEIF 失败：{err}")


# ───────────────────────── 存文件 ─────────────────────────

def _copy_metadata(out_path: Path, src_path: str, space: str) -> None:
    """JPEG：exiv2 直接改文件（spektrafilm 的 write_image_metadata）。"""
    try:
        from spektrafilm.utils.io import read_image_metadata, write_image_metadata
        write_image_metadata(str(out_path), read_image_metadata(src_path), saving_color_space=colour_name(space),
                             saving_cctf_encoding=True)
    except Exception:                                  # noqa: BLE001  元数据写不进去不影响成品
        pass


def exif_bytes(src_path: str, space: str, size: tuple[int, int]) -> bytes | None:
    """原图的 EXIF（TIFF 格式字节）：exiv2 不能直接写 HEIF，所以先写进一张 8×8 的临时 JPEG，再读出原始 EXIF，
    改正图像尺寸。给 HEIF 用。拿不到返回 None。"""
    import tempfile
    from PIL import Image
    fd, tmp = tempfile.mkstemp(suffix=".jpg")
    os.close(fd)
    try:
        Image.new("RGB", (8, 8)).save(tmp, "JPEG")
        _copy_metadata(Path(tmp), src_path, space)
        ex = Image.open(tmp).getexif()
        if not len(ex) and not ex.get_ifd(0x8769):
            return None
        ex[0x0112] = 1                                   # 方向：像素已经转正
        ifd = ex.get_ifd(0x8769)
        ifd[0xA002], ifd[0xA003] = int(size[0]), int(size[1])
        return ex.tobytes()
    except Exception:                                  # noqa: BLE001
        return None
    finally:
        try:
            os.remove(tmp)
        except OSError:
            pass


def save(rgb01: np.ndarray, src_path: str, out_path: Path, fmt: str = DEFAULT_FORMAT, space: str = DEFAULT_SPACE,
         subsampling: str | int = DEFAULT_SUBSAMPLING) -> Path:
    """存成品。rgb01：模拟输出（已经是 space 色彩空间、已编码的 0～1 浮点图）。返回实际写入的路径。"""
    fmt, space = normalize(fmt, space)
    sub_key, _ = normalize_subsampling(subsampling)
    out_path = Path(out_path).with_suffix(extension(fmt))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(".tmp-" + out_path.name)
    try:
        if fmt == "hdr":
            write_hdr_heif(rgb01, tmp)
        elif fmt == "heif":
            h, w = np.asarray(rgb01).shape[:2]
            tmp.write_bytes(encode_heif(rgb01, space, exif=exif_bytes(src_path, space, (w, h)), subsampling=sub_key))
        else:
            tmp.write_bytes(encode_jpeg(rgb01, space, subsampling=sub_key))
            _copy_metadata(tmp, src_path, space)
        tmp.replace(out_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return out_path
