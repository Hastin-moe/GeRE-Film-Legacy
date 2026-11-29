# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""档位对比图：体育纪实档每个分档滑块，其他滑块都在「标准」，只把这一个从最左拨到最右，
每档冲一张小图并排拼成一张对比图，放到 bench-results/steps-时间/。用来判断相邻两档是否分得开、两端是否过头。

    .venv/bin/python tools/step_sheet.py [照片] [--preset sport-daylight-news] [--side 900]

不给照片时用一张合成图（含高光、高饱和色块）。RAW 用半尺寸解码。颗粒那一张按预览的颗粒算（和界面「预览含颗粒」一致）。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


def _font(size: int):
    from PIL import ImageFont
    for f in ("/System/Library/Fonts/PingFang.ttc", "/System/Library/Fonts/STHeiti Medium.ttc",
              "C:/Windows/Fonts/msyh.ttc", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def sheet(tiles: list, names: list, title: str):
    """tiles：同尺寸的 8 位 RGB 数组；每张下面写档位名。"""
    from PIL import Image, ImageDraw
    h, w = tiles[0].shape[:2]
    pad, cap, head = 12, 44, 56
    out = Image.new("RGB", (pad + len(tiles) * (w + pad), head + h + cap + pad), (24, 24, 24))
    d = ImageDraw.Draw(out)
    d.text((pad, 14), title, fill=(235, 235, 235), font=_font(26))
    f = _font(22)
    for i, (t, n) in enumerate(zip(tiles, names)):
        x = pad + i * (w + pad)
        out.paste(Image.fromarray(t), (x, head))
        d.text((x, head + h + 10), n, fill=(235, 235, 235), font=f)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="体育纪实档分档滑块的对比图")
    ap.add_argument("photo", nargs="?", default="")
    ap.add_argument("--preset", default="sport-daylight-news", help="用哪套体育纪实预设（胶片／相纸）")
    ap.add_argument("--side", type=int, default=900, help="每张小图的长边像素")
    a = ap.parse_args(argv)
    import numpy as np
    from photo_cull_film import engine, presets
    st = engine.spektrafilm_status()
    if not st["ok"]:
        print("spektrafilm 没有装好：", st["error"], file=sys.stderr)
        return 2
    pre = next((d for d in presets.builtin() if d["id"] == a.preset and d.get("steps")), None)
    if pre is None:
        print("找不到这套体育纪实预设：", a.preset, file=sys.stderr)
        return 2
    if a.photo:
        img = engine.load_source(a.photo, preview=True).image
        img = engine.downsize(img, a.side)
        what = Path(a.photo).name
    else:
        from bench import synth
        img = synth(round(a.side * 2 / 3), a.side)
        what = "合成图"
    out = ROOT / "bench-results" / f"steps-{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    r = engine.Renderer()
    t0 = time.time()
    print(f"预设：{pre['name']}（{pre['settings']['film']} ＋ {pre['settings']['paper']}），照片：{what}", flush=True)
    small = {}
    for k, step in pre["steps"].items():
        n = len(step["values"])
        if n > 5:          # 档位多的滑块（9 档）每张小图缩小，整张对比图宽度和 5 档的差不多
            side = max(240, round(a.side * 5 / n))
            small.setdefault(side, engine.downsize(img, side))
        tiles = []
        for i in range(n):
            s = presets.apply(pre, {}, {k: i})
            src = small[side] if n > 5 else img
            rgb = r.render(src, s, preview=True, preview_grain=(k == "grain"))
            tiles.append((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8))
        vals = "／".join(", ".join(f"{kk}={vv}" for kk, vv in v.items()) for v in step["values"])
        im = sheet(tiles, step["names"], f"{step['label']}　{vals}")
        p = out / f"{k}.jpg"
        im.save(p, quality=92)
        print(f"  {step['label']}：{len(tiles)} 档 → {p.name}", flush=True)
    print(f"完成，用时 {time.time() - t0:.0f} 秒：{out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
