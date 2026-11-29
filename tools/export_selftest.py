# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""导出自检：用一张合成图（含高光）按默认胶片模拟，导出 JPEG（三种色彩空间）、HEIF、HDR HEIF，
放到 bench-results/export-selftest-时间/，并打印每种是否成功。HDR HEIF 只在 macOS 15 以上尝试。
导出后请用「预览」或「照片」打开 HDR 那张，在支持 HDR 的屏幕上看高光是否比普通 HEIF 更亮。"""
from __future__ import annotations

import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def main() -> int:
    from bench import synth
    from photo_cull_film import engine, export
    out = ROOT / "bench-results" / f"export-selftest-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    img = synth(800, 1200)
    src = out / "source.jpg"                                   # 带 EXIF 的假原图（测试元数据）
    from PIL import Image
    ex = Image.Exif()
    ex[0x010F], ex[0x0110] = "SELFTEST", "Camera"
    Image.new("RGB", (64, 64), (128, 128, 128)).save(src, exif=ex.tobytes())
    r = engine.Renderer()
    print(f"HDR HEIF 支持：{'是' if export.hdr_supported() else '否（需要 macOS 15 以上）'}", flush=True)
    ok = True
    for fmt, space in (("jpeg", "srgb"), ("jpeg", "p3"), ("jpeg", "adobe"), ("heif", "p3"), ("hdr", "p3")):
        if fmt == "hdr" and not export.hdr_supported():
            continue
        t = time.time()
        try:
            rgb = r.render(img, {}, out_space=space)
            p = export.save(rgb, str(src), out / f"selftest_{fmt}_{space}.jpg", fmt, space)
            print(f"✓ {fmt:4s} {space:5s} → {p.name}（{p.stat().st_size // 1024} KB，{time.time() - t:.1f} 秒）", flush=True)
        except Exception as e:                                  # noqa: BLE001
            ok = False
            print(f"✗ {fmt:4s} {space:5s}：{type(e).__name__}: {e}", flush=True)
            traceback.print_exc()
    print(f"\n文件在：{out}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
