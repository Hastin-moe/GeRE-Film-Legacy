# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""用 macOS 自带的 RAW 解码（Core Image 的 CIRAWFilter，GPU）把 RAW 解成线性 ProPhoto RGB。

用途：富士 X-Trans 用 LibRaw 解码很慢（3-pass Markesteijn，单线程，40MP 约 13 秒），苹果的解码在 GPU 上、快得多。
代价：反马赛克算法和相机色彩配置都是苹果的，和 LibRaw 的结果不同（色彩、细节略有差别），所以只作为可选模式。

为了让后面的胶片模拟拿到「和 LibRaw 一样意义」的输入：
  · 关掉苹果的色调提升（boostAmount = 0 即线性响应）、锐化、降噪、局部色调映射、阴影提升、色域映射；
  · 输出到线性 ProPhoto（ROMM RGB 去掉传递曲线），浮点；
  · 亮度：苹果会叠加 DNG 基线曝光等，绝对亮度和 LibRaw（no_auto_bright）不同——用 LibRaw 半尺寸解码（很快）的
    中位亮度做参照，整体乘一个系数对齐。打开自动曝光时这一步影响很小，关掉自动曝光时保证两种解码亮度一致。
需要 PyObjC（pyobjc-framework-Quartz，「安装环境」在 macOS 上自动安装）。任何一步失败都抛异常，调用方退回 LibRaw。
"""
from __future__ import annotations

import sys

import numpy as np

# ProPhoto（ROMM）RGB 的亮度系数（D50）
_Y_PROPHOTO = np.array([0.2880402, 0.7118741, 0.0000857], dtype=np.float32)


def available() -> bool:
    if sys.platform != "darwin":
        return False
    try:
        import objc  # noqa: F401
        import Quartz  # noqa: F401
        return objc.lookUpClass("CIRAWFilter") is not None
    except Exception:                                    # noqa: BLE001
        return False


def _set(obj, name: str, value):
    sel = "set" + name[0].upper() + name[1:] + "_"
    if obj.respondsToSelector_(sel.replace("_", ":")):
        getattr(obj, sel)(value)


def _decode_linear_prophoto(path: str, chroma_nr: float = 0.0) -> np.ndarray:
    import objc
    import Quartz
    from Foundation import NSURL

    CIRAWFilter = objc.lookUpClass("CIRAWFilter")
    f = CIRAWFilter.filterWithImageURL_(NSURL.fileURLWithPath_(path))
    if f is None:
        raise RuntimeError("Core Image 不支持这个 RAW 文件")
    cnr = float(np.clip(chroma_nr, 0.0, 1.0))
    for name, value in (("boostAmount", 0.0), ("boostShadowAmount", 0.0), ("exposure", 0.0),
                        ("sharpnessAmount", 0.0), ("contrastAmount", 0.0), ("detailAmount", 0.0),
                        ("luminanceNoiseReductionAmount", 0.0), ("colorNoiseReductionAmount", cnr),
                        ("moireReductionAmount", 0.0), ("localToneMapAmount", 0.0), ("shadowBias", 0.0),
                        ("extendedDynamicRangeAmount", 0.0), ("gamutMappingEnabled", False),
                        ("lensCorrectionEnabled", False)):
        _set(f, name, value)
    img = f.outputImage()
    if img is None:
        raise RuntimeError("Core Image 解码没有输出")
    romm = Quartz.CGColorSpaceCreateWithName(Quartz.kCGColorSpaceROMMRGB)
    lin = Quartz.CGColorSpaceCreateLinearized(romm)
    ctx = Quartz.CIContext.contextWithOptions_({Quartz.kCIContextWorkingFormat: Quartz.kCIFormatRGBAf,
                                                Quartz.kCIContextCacheIntermediates: False})
    extent = img.extent()
    cg = ctx.createCGImage_fromRect_format_colorSpace_(img, extent, Quartz.kCIFormatRGBAf, lin)
    if cg is None:
        raise RuntimeError("Core Image 渲染失败")
    w, h = Quartz.CGImageGetWidth(cg), Quartz.CGImageGetHeight(cg)
    row = Quartz.CGImageGetBytesPerRow(cg)
    data = Quartz.CGDataProviderCopyData(Quartz.CGImageGetDataProvider(cg))
    buf = np.frombuffer(bytes(data), dtype=np.float32)
    arr = buf.reshape(h, row // 4)[:, : w * 4].reshape(h, w, 4)[:, :, :3]
    return np.ascontiguousarray(arr, dtype=np.float32)


def decode_prophoto(path: str, align_to_libraw: bool = True, chroma_nr: float = 0.0) -> np.ndarray:
    """线性 ProPhoto RGB（float32，H×W×3）。align_to_libraw：按 LibRaw 半尺寸解码的中位亮度整体对齐；
    chroma_nr：0～1 传给 Apple CIRAWFilter 的 colorNoiseReductionAmount（亮度降噪保持 0，不损细节）。"""
    if not available():
        raise RuntimeError("这台电脑不能用 Apple RAW 解码（需要 macOS 和 PyObjC）")
    rgb = _decode_linear_prophoto(path, chroma_nr=chroma_nr)
    if align_to_libraw:
        from .. import engine
        ref = engine.load_raw(path, half_size=True, decode="fine", raw_chroma_nr=0.0)
        y_ref = float(np.median(ref.reshape(-1, 3) @ _Y_PROPHOTO))
        y_app = float(np.median(rgb[::2, ::2].reshape(-1, 3) @ _Y_PROPHOTO))
        if y_ref > 0 and y_app > 0:
            rgb *= np.float32(y_ref / y_app)
    return rgb
