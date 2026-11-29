# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""命令行：不开界面，直接把照片按指定胶片冲印出来。

    python3 -m photo_cull_film.cli 照片.ARW [更多照片…] --film kodak_portra_400 --paper kodak_portra_endura \
        [--exposure 0.5] [--long-edge 4000] [--out jpeg|heif|hdr] [--space p3|srgb|adobe] [--no-grain] [--no-halation]
    python3 -m photo_cull_film.cli --list        # 列出可用的胶片和相纸
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from . import engine, paths, session, stocks


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="photo-cull-film-cli", description="用 spektrafilm 把照片冲印成胶片效果")
    ap.add_argument("photos", nargs="*", type=Path)
    ap.add_argument("--list", action="store_true", help="列出胶片和相纸")
    ap.add_argument("--film", default=stocks.DEFAULT_FILM)
    ap.add_argument("--paper", default=stocks.DEFAULT_PAPER)
    ap.add_argument("--exposure", type=float, default=0.0, help="负片曝光补偿（档）")
    ap.add_argument("--format", choices=list(engine.FORMATS_MM), default="135", help="底片画幅")
    ap.add_argument("--no-grain", action="store_true")
    ap.add_argument("--no-halation", action="store_true")
    ap.add_argument("--long-edge", type=int, default=0, help="输出长边像素（0＝原尺寸，很慢）")
    ap.add_argument("--out", choices=["jpeg", "heif", "hdr"], default="jpeg", help="格式：JPEG／HEIF（10 位）／HDR HEIF（仅 macOS 15+）")
    ap.add_argument("--space", choices=["p3", "srgb", "adobe"], default="p3", help="色彩空间（默认 Display P3）")
    a = ap.parse_args(argv)
    st = engine.spektrafilm_status()
    if not st["ok"]:
        print("spektrafilm 没有装好：", st["error"], file=sys.stderr)
        return 2
    if a.list:
        cat = stocks.catalog(set(st["profiles"]))
        for kind in ("films", "papers"):
            print("胶片：" if kind == "films" else "\n相纸：")
            for g in cat[kind]:
                print(f"  [{g['group']}]")
                for it in g["items"]:
                    print(f"    {it['id']:34s} {it['name']}　{it['note']}")
        return 0
    s = engine.normalize({"film": a.film, "paper": a.paper, "exposure_ev": a.exposure, "format": a.format,
                          "grain": not a.no_grain, "halation": not a.no_halation})
    r = engine.Renderer()
    for p in a.photos:
        t0 = time.time()
        src = engine.load_source(str(p))
        img = engine.downsize(src.image, a.long_edge) if a.long_edge else src.image
        from . import export
        fmt, space = export.normalize(a.out, a.space)
        out = r.render(img, s, out_space=space)
        dest = p.parent / paths.EXPORT_DIR / f"{p.stem}_{engine.safe_name(engine.describe(s))}{export.extension(fmt)}"
        dest = engine.save_output(out, str(p), dest, fmt, space)
        session.save_record(str(p), s)
        print(f"{p.name} → {dest}（{time.time() - t0:.1f} 秒）", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
