#!/usr/bin/env python3
"""Build standalone Windows directory bundle dist/win/PhotoCullFilm/ via PyInstaller.

Usage:
    D:\\Photo-cull-GeRE\\.venv\\Scripts\\python.exe tools/build_win_app.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST_ROOT = ROOT / "dist" / "win"
BUILD_ROOT = ROOT / "build" / "win"
ICON_PNG = ROOT / "packaging" / "icon.png"
ICON_ICO = ROOT / "packaging" / "icon.ico"


def ensure_ico() -> Path | None:
    if ICON_ICO.is_file():
        return ICON_ICO
    if ICON_PNG.is_file():
        from PIL import Image
        im = Image.open(ICON_PNG).convert("RGBA")
        im.save(ICON_ICO, format="ICO", sizes=[(16, 16), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        return ICON_ICO
    return None


def write_portable_manifest(app_dir: Path) -> Path:
    sys.path.insert(0, str(ROOT))
    from photo_cull_film import plugin as film_plugin
    m = film_plugin.manifest(python="")
    m["start"] = {
        "executable": "PhotoCullFilm.exe",
        "args": ["--no-browser"],
    }
    m["runtime"] = "~/.photo-cull/apps/film.json"
    out = app_dir / "plugin-manifest.json"
    out.write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _cuda_binary_args() -> list[str]:
    args: list[str] = []
    nv_root = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
    if nv_root.is_dir():
        for sub in sorted(nv_root.iterdir()):
            for subd in ("bin", "lib"):
                dpath = sub / subd
                if dpath.is_dir():
                    for dll in sorted(dpath.glob("*.dll")):
                        args += ["--add-binary", f"{dll};nvidia/{sub.name}/{subd}"]
            inc = sub / "include"
            if inc.is_dir() and sub.name in ("cuda_runtime", "cuda_nvrtc", "cuda_cccl"):
                args += ["--add-data", f"{inc};nvidia/{sub.name}/include"]
    return args


def main() -> int:
    if os.name != "nt":
        print("tools/build_win_app.py is intended for Windows.", file=sys.stderr)
        return 1
    ico = ensure_ico()
    BUILD_ROOT.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--onedir", "--noconsole",
        "--name", "PhotoCullFilm",
        "--distpath", str(DIST_ROOT),
        "--workpath", str(BUILD_ROOT),
        "--specpath", str(BUILD_ROOT),
        "--add-data", f"{ROOT / 'web'};web",
        "--add-data", f"{ROOT / 'licenses'};licenses",
        "--collect-all", "spektrafilm",
        "--collect-all", "lensfunpy",
        "--collect-all", "colour",
        "--collect-all", "cupy",
        "--collect-all", "cupy_backends",
        "--collect-all", "fastrlock",
        "--collect-all", "cuda.pathfinder",
        "--hidden-import", "pillow_heif",
        "--hidden-import", "exiv2",
        "--hidden-import", "rawpy",
        "--hidden-import", "OpenImageIO",
        "--hidden-import", "psutil",
        "--hidden-import", "graphlib",
        *_cuda_binary_args(),
    ]
    if ico:
        cmd += ["--icon", str(ico)]
    cmd.append(str(ROOT / "film_desktop.py"))
    print("$ " + " ".join(cmd), flush=True)
    rc = subprocess.call(cmd, cwd=str(ROOT))
    if rc != 0:
        return rc
    app_dir = DIST_ROOT / "PhotoCullFilm"
    manifest_path = write_portable_manifest(app_dir)
    print(f"Built {app_dir} with manifest {manifest_path}")
    exe = app_dir / "PhotoCullFilm.exe"
    if exe.is_file():
        print("Running --selftest on frozen binary...")
        return subprocess.call([str(exe), "--selftest"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
