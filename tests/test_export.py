"""导出：JPEG／HEIF 的编码、嵌入的色彩空间配置、EXIF；ICC 文件用 littleCMS 校验；
--real 且有 MLX 时：GPU 按 Display P3、Adobe RGB 输出 vs spektrafilm 原版。"""
import copy
import io
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

REAL = bool(os.environ.get("FILM_TEST_REAL"))
TMP = Path(tempfile.mkdtemp(prefix="film-export-"))


def grad(H=120, W=180):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    return np.stack([xx / W, yy / H, 0.5 + 0.4 * np.sin(xx / 13.0)], -1).astype(np.float32)


def test_icc_profiles():
    """生成的 ICC 用 littleCMS 转换，结果和 colour-science 一致（8 位下差 < 1 级）。"""
    try:
        import colour
    except ImportError:                                  # spektrafilm 替身环境里没有 colour
        return "skip"
    from PIL import Image, ImageCms
    from photo_cull_film import icc
    rng = np.random.default_rng(0)
    src8 = (rng.random((64, 64, 3)) * 0.98 * 255 + 3).astype(np.uint8)
    srgb = ImageCms.ImageCmsProfile(io.BytesIO(icc.get("srgb")))
    for sp in ("srgb", "p3", "adobe"):
        b = icc.get(sp)
        assert b == icc.profile(sp) and b[36:40] == b"acsp"                 # 每次生成逐字节相同
        p = ImageCms.ImageCmsProfile(io.BytesIO(b))
        assert ImageCms.getProfileDescription(p).strip() == icc.SPACES[sp][1]
        t = ImageCms.buildTransform(p, srgb, "RGB", "RGB", renderingIntent=ImageCms.Intent.RELATIVE_COLORIMETRIC)
        out = np.asarray(ImageCms.applyTransform(Image.fromarray(src8), t)).astype(float)
        ref = np.clip(colour.RGB_to_RGB(src8 / 255.0, icc.SPACES[sp][0], "sRGB", apply_cctf_decoding=True,
                                        apply_cctf_encoding=True), 0, 1) * 255
        m = (ref > 1).all(-1) & (ref < 254).all(-1)
        assert m.sum() > 500 and np.abs(out - ref)[m].max() < 1.0, (sp, np.abs(out - ref)[m].max())


def test_jpeg_and_heif():
    from PIL import Image
    from photo_cull_film import export, icc
    img = grad()
    j = export.encode_jpeg(img, "p3")
    im = Image.open(io.BytesIO(j))
    assert im.format == "JPEG" and im.info.get("icc_profile") == icc.get("p3")
    assert np.abs(np.asarray(im).astype(float) - img * 255).mean() < 1.5
    try:
        import pillow_heif
    except ImportError:
        return "skip"
    h = export.encode_heif(img, "adobe")
    hf = pillow_heif.open_heif(io.BytesIO(h), convert_hdr_to_8bit=False)
    assert hf.info.get("bit_depth") == 10 and hf.info.get("icc_profile") == icc.get("adobe"), (hf.info.get("bit_depth"), hf.mode)
    a = np.asarray(hf).astype(np.float64) / 65535.0            # pillow-heif 把 10 位放大到 16 位
    assert a.shape == img.shape and np.abs(a - img).mean() < 0.004, np.abs(a - img).mean()


def test_save_with_exif():
    """存成品时把原图的 EXIF 带过去（真实 spektrafilm 环境里有 exiv2）；格式和扩展名、HDR 在不支持的平台退回 HEIF。"""
    from PIL import Image
    from photo_cull_film import export
    src = TMP / "src.jpg"
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = "TESTCAM", "Model X"
    Image.fromarray((grad() * 255).astype(np.uint8)).save(src, exif=ex.tobytes())
    out = export.save(grad(), str(src), TMP / "out" / "a.jpg", "jpeg", "srgb")
    assert out.suffix == ".jpg" and out.exists() and not list((TMP / "out").glob(".tmp-*"))
    if REAL:
        assert Image.open(out).getexif().get(0x010F) == "TESTCAM"
        assert Image.open(out).info.get("icc_profile")                    # 写元数据后配置文件还在
    assert export.normalize("hdr", "srgb") == (("hdr", "p3") if export.hdr_supported() else ("heif", "srgb"))
    assert export.normalize("tiff", "xx") == ("jpeg", "p3")
    try:
        import pillow_heif  # noqa: F401
    except ImportError:
        return
    out2 = export.save(grad(), str(src), TMP / "out" / "b.jpg", "heif", "p3")
    assert out2.suffix == ".heic" and out2.exists()
    if REAL:
        import pillow_heif
        ex = Image.Exif()
        ex.load(pillow_heif.open_heif(out2).info["exif"])
        assert ex.get(0x010F) == "TESTCAM" and ex.get_ifd(0x8769).get(0xA002) == 180, dict(ex)


def test_gpu_output_spaces_vs_reference():
    if not REAL:
        return "skip"
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return "skip"
    sys.path.insert(0, str(Path(__file__).parent))
    from test_accel import scene
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    from spektrafilm.runtime.process import Simulator
    img = scene(240, 360)
    for sp in ("p3", "adobe"):
        p = engine.build_params({"grain": False}, out_space=sp)
        p.print_render.glare.active = False
        ref = np.clip(np.nan_to_num(Simulator(copy.deepcopy(p)).process(img.astype(np.float64))), 0, 1)
        g = GpuSimulator(copy.deepcopy(p))
        out = np.clip(g.process(img), 0, 1)
        assert not g.fallbacks, g.fallbacks
        e = np.abs(out - ref) * 65535
        print(f"    {sp}: 16 位 p99 {np.percentile(e, 99):.2f} 最大 {e.max():.2f}")
        assert np.percentile(e, 99) <= 6 and e.max() <= 40, sp


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    bad = skip = 0
    for name, fn in tests:
        try:
            r = fn()
            print(f"  {'-' if r == 'skip' else '✓'} {name}{'（跳过）' if r == 'skip' else ''}")
            skip += r == "skip"
        except Exception:
            bad += 1
            print(f"  ✗ {name}")
            traceback.print_exc()
    print(f"{len(tests) - bad - skip}/{len(tests) - skip} 通过" + (f"，{skip} 项跳过" if skip else ""))
    sys.exit(1 if bad else 0)
