# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""在 Mac 上把胶片冲印独立打包为免环境的「PhotoCullFilm.app」（GPLv3 独立插件应用）。

用法：
    .venv/bin/python tools/build_mac_app.py
    .venv/bin/python tools/build_mac_app.py --clean

结果：
    dist/mac/PhotoCullFilm.app（内置 Python 3.13 + spektrafilm 光谱库 + MLX Metal + lensfun + 全部依赖，
    并在 Contents/Resources/plugin-manifest.json 写入公开插件协议 v1 声明，供 PhotocullGeRE 等主程序
    按需自动发现与独立进程拉起）。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "mac"
WORK = ROOT / "build" / "mac"
APP = OUT / "PhotoCullFilm.app"
ICON_ICNS = ROOT / "packaging" / "icon.icns"
LOG = OUT / "build.log"


def run(cmd, **kw) -> int:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    p = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **kw)
    for line in p.stdout:
        sys.stdout.write("    " + line)
    return p.wait()


def ensure_icon():
    """若 packaging/icon.icns 不存在，生成现代暗房深灰底＋安全灯琥珀金 35mm 胶片齿孔超椭圆图标。"""
    if ICON_ICNS.is_file():
        return
    from PIL import Image, ImageDraw
    ICON_ICNS.parent.mkdir(parents=True, exist_ok=True)
    sz = 1024
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)
    # macOS 超椭圆外框（内留标准 10% 边距）
    m = 92
    dr.rounded_rectangle([m, m, sz - m, sz - m], radius=196, fill=(24, 24, 28, 255), outline=(66, 60, 54, 255), width=8)
    # 内层暗房暖金微光圆环 + 35mm 胶片齿孔装饰
    amber = (217, 155, 82, 255)
    amber_soft = (217, 155, 82, 90)
    # 两侧 35mm 齿孔
    for y in range(215, 790, 118):
        dr.rounded_rectangle([148, y, 206, y + 72], radius=18, fill=(44, 42, 46, 255), outline=(92, 78, 62, 200), width=3)
        dr.rounded_rectangle([sz - 206, y, sz - 148, y + 72], radius=18, fill=(44, 42, 46, 255), outline=(92, 78, 62, 200), width=3)
    # 中央胶片画格与光圈环
    dr.rounded_rectangle([248, 210, sz - 248, sz - 210], radius=44, fill=(32, 31, 35, 255), outline=amber, width=10)
    cx, cy = sz // 2, sz // 2
    dr.ellipse([cx - 190, cy - 190, cx + 190, cy + 190], outline=amber_soft, width=22)
    dr.ellipse([cx - 145, cy - 145, cx + 145, cy + 145], outline=amber, width=14)
    dr.ellipse([cx - 64, cy - 64, cx + 64, cy + 64], fill=amber)
    dr.ellipse([cx - 28, cy - 28, cx + 28, cy + 28], fill=(24, 24, 28, 255))

    iconset = ROOT / "build" / "PhotoCullFilm.iconset"
    if iconset.exists():
        shutil.rmtree(iconset)
    iconset.mkdir(parents=True, exist_ok=True)
    for s in (16, 32, 128, 256, 512):
        im.resize((s, s), Image.LANCZOS).save(iconset / f"icon_{s}x{s}.png")
        im.resize((s * 2, s * 2), Image.LANCZOS).save(iconset / f"icon_{s}x{s}@2x.png")
    run(["iconutil", "-c", "icns", str(iconset), "-o", str(ICON_ICNS)])
    im.resize((512, 512), Image.LANCZOS).save(ICON_ICNS.with_suffix(".png"))
    shutil.rmtree(iconset, ignore_errors=True)


def write_bundle_manifest():
    """在 PhotoCullFilm.app/Contents/Resources/plugin-manifest.json 写入公开插件协议 v1 描述，
    让主程序在未提前运行过胶片冲印时也能零配置自动发现并按独立进程拉起（不含任何本机绝对路径）。"""
    sys.path.insert(0, str(ROOT))
    from photo_cull_film import plugin
    m = plugin.manifest(python="")
    m["start"] = {"executable": "Contents/MacOS/PhotoCullFilm", "args": ["--no-browser"]}
    m["runtime"] = "~/.photo-cull/apps/film.json"
    dest = APP / "Contents" / "Resources" / "plugin-manifest.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")


def fix_lensfun_dylibs():
    """修复 macOS PyInstaller 下 lensfunpy 与 exiv2 同名 libintl.8.dylib 的 @rpath 冲突：
    将 lensfunpy 自带含 _g_libintl_* 符号的 libintl.8.dylib 独立放到 lensfunpy/__dot__dylibs/ 并改为 @loader_path 绑定。"""
    import importlib.util
    sp = importlib.util.find_spec("lensfunpy")
    if not sp or not sp.submodule_search_locations:
        return
    src_dir = Path(next(iter(sp.submodule_search_locations))) / ".dylibs"
    dst_dir = APP / "Contents" / "Frameworks" / "lensfunpy" / "__dot__dylibs"
    if not dst_dir.is_dir():
        return
    src_intl = src_dir / "libintl.8.dylib"
    dst_intl = dst_dir / "libintl.8.dylib"
    if src_intl.is_file():
        shutil.copy2(src_intl, dst_intl)
        subprocess.run(["install_name_tool", "-id", "@loader_path/libintl.8.dylib", str(dst_intl)], check=False)
        subprocess.run(["codesign", "--force", "--sign", "-", str(dst_intl)], check=False)
    for dl in sorted(dst_dir.glob("*.dylib")):
        ot = subprocess.run(["otool", "-L", str(dl)], capture_output=True, text=True).stdout
        changed = False
        for dep in ("libintl.8.dylib", "libpcre2-8.0.dylib", "libglib-2.0.0.dylib"):
            if f"@rpath/{dep}" in ot and (dst_dir / dep).is_file() and dl.name != dep:
                subprocess.run(["install_name_tool", "-change", f"@rpath/{dep}", f"@loader_path/{dep}", str(dl)], check=False)
                changed = True
        if changed:
            subprocess.run(["codesign", "--force", "--sign", "-", str(dl)], check=False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="打包独立 GPLv3 胶片冲印 Mac 应用（PhotoCullFilm.app）")
    ap.add_argument("--clean", action="store_true", help="清理 build/mac 后重新打包")
    a = ap.parse_args(argv)
    if sys.platform != "darwin":
        print("只能在 macOS 上打包。")
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"PhotoCullFilm · 打包独立 Mac 应用（{platform.mac_ver()[0]} {platform.machine()}，Python {platform.python_version()}）\n", flush=True)
    if a.clean:
        shutil.rmtree(WORK, ignore_errors=True)
    ensure_icon()
    py = sys.executable
    # 确保当前打包环境装有 PyInstaller
    chk = subprocess.run([py, "-c", "import PyInstaller"], capture_output=True)
    if chk.returncode != 0:
        uv = shutil.which("uv")
        print("① 安装 PyInstaller", flush=True)
        cmd = [uv, "pip", "install", "--python", py, "pyinstaller>=6.6"] if uv else [py, "-m", "pip", "install", "pyinstaller>=6.6"]
        if run(cmd) != 0:
            print("安装 PyInstaller 失败")
            return 1
    print("\n② 执行 PyInstaller 打包（科学计算栈较大，约 1–2 分钟）", flush=True)
    if APP.exists():
        shutil.rmtree(APP)
    code = run([py, "-m", "PyInstaller", ROOT / "packaging" / "photo-cull-film.spec", "--noconfirm",
                "--distpath", OUT, "--workpath", WORK], cwd=ROOT)
    if code != 0 or not APP.is_dir():
        print("\n打包失败。")
        return 1
    leftover = OUT / "PhotoCullFilm"
    if leftover.is_dir():
        shutil.rmtree(leftover)
    fix_lensfun_dylibs()
    write_bundle_manifest()

    print("\n③ 独立进程自检（--selftest）", flush=True)
    exe = APP / "Contents" / "MacOS" / "PhotoCullFilm"
    if run([exe, "--selftest"]) != 0:
        print("\n自检未通过。")
        return 1
    size_mb = sum(f.stat().st_size for f in APP.rglob("*") if f.is_file()) / 1e6
    print(f"\n完成，用时 {time.time() - t0:.0f} 秒：{APP}（约 {size_mb:.0f} MB）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
