#!/usr/bin/env python3
"""胶片冲印的运行环境：Python 3.13 ＋ spektrafilm（锁定版本）＋它的依赖，装在工具文件夹的 .venv 里。

spektrafilm 只支持 Python 3.13（3.12 及以下、3.14 都不行），所以这里优先用 uv：它能自动下载 3.13，
不影响电脑上已有的 Python（照片工具用的 3.9、你另外装的 3.12 都不受影响）。

    python3 tools/setup_env.py              # 安装／更新
    python3 tools/setup_env.py --check      # 只检查
    python3 tools/setup_env.py --recreate   # 删掉 .venv 重装
    python3 tools/setup_env.py --mirror tuna   # 用清华镜像（默认 auto：PyPI 4 秒连不上就换镜像）

这个脚本本身用任何 Python 3.8 以上都能运行（只用标准库）。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENV = ROOT / ".venv"
REQ = ROOT / "requirements.txt"
MARK = VENV / ".photo-cull-film-env.json"
sys.path.insert(0, str(ROOT))
from photo_cull_film.version import SPEKTRAFILM_COMMIT  # noqa: E402

SPEKTRAFILM_URL = f"https://github.com/andreavolpato/spektrafilm/archive/{SPEKTRAFILM_COMMIT}.zip"
MIRRORS = {"tuna": "https://pypi.tuna.tsinghua.edu.cn/simple", "aliyun": "https://mirrors.aliyun.com/pypi/simple",
           "ustc": "https://pypi.mirrors.ustc.edu.cn/simple", "pypi": ""}
IS_WIN = os.name == "nt"
CHECK = ["numpy", "scipy", "colour", "skimage", "numba", "OpenImageIO", "pyfftw", "rawpy", "exiv2", "lensfunpy", "PIL", "spektrafilm"]
APPLE_GPU = sys.platform == "darwin" and os.uname().machine == "arm64"    # Apple 芯片：另装 MLX，用 GPU（Metal）加速
if APPLE_GPU:
    CHECK.append("mlx.core")


def say(msg=""):
    print(msg, flush=True)


def vpy() -> Path:
    return VENV / ("Scripts/python.exe" if IS_WIN else "bin/python")


def find_uv() -> str | None:
    for c in (shutil.which("uv"), Path.home() / ".local/bin/uv", Path.home() / ".cargo/bin/uv", "/opt/homebrew/bin/uv"):
        if c and Path(c).is_file():
            return str(c)
    return None


def find_py313() -> str | None:
    cands = [shutil.which("python3.13"), "/Library/Frameworks/Python.framework/Versions/3.13/bin/python3.13",
             "/opt/homebrew/bin/python3.13", "/usr/local/bin/python3.13"]
    for c in cands:
        if c and Path(c).is_file():
            try:
                v = subprocess.run([c, "-c", "import sys;print(sys.version_info[:2])"], capture_output=True, text=True).stdout
                if "(3, 13)" in v:
                    return c
            except OSError:
                pass
    return None


def pypi_reachable() -> bool:
    """只看网络通不通：系统自带的 Python 常常缺证书，HTTPS 校验失败不代表连不上，所以这里不校验证书（不下载任何东西）。"""
    import ssl
    try:
        urllib.request.urlopen("https://pypi.org/simple/pip/", timeout=4, context=ssl._create_unverified_context()).close()
        return True
    except Exception:
        return False


def mirror_order(choice: str) -> list[str]:
    """依次尝试的 pip 源。auto：PyPI 能连上就先用 PyPI，再依次换阿里云、中科大、清华（有的镜像会拒绝 uv，返回 403）。"""
    if choice != "auto":
        return [MIRRORS.get(choice, choice)]
    mirrors = [MIRRORS["aliyun"], MIRRORS["ustc"], MIRRORS["tuna"]]
    if pypi_reachable():
        return [""] + mirrors
    say("  PyPI 官方源连不上，改用国内镜像")
    return mirrors


def run(cmd, **kw) -> int:
    say("  $ " + " ".join(str(c) for c in cmd))
    return subprocess.call([str(c) for c in cmd], **kw)


def req_hash() -> str:
    return hashlib.sha1((REQ.read_text(encoding="utf-8") + SPEKTRAFILM_COMMIT).encode()).hexdigest()[:12]


def check() -> bool:
    if not vpy().is_file():
        say("✗ 还没有运行环境（.venv）")
        return False
    code = ("import importlib,sys\nbad=[]\nfor m in %r:\n    try: importlib.import_module(m)\n    except Exception as e: bad.append(f'{m}: {e}')\n"
            "print('Python', sys.version.split()[0])\n"
            "from spektrafilm.profiles.io import list_profiles\nprint('胶片／相纸配置', len(list_profiles()), '个')\n"
            "try:\n    import mlx.core as mx; print('GPU 加速（Metal）', '可用' if mx.metal.is_available() else '不可用，使用 CPU')\nexcept Exception: print('GPU 加速：未安装 MLX，使用 CPU')\n"
            "print('\\n'.join('✗ '+b for b in bad) or '✓ 全部组件可用')\nsys.exit(1 if bad else 0)") % (CHECK,)
    r = subprocess.run([str(vpy()), "-c", code], capture_output=True, text=True)
    say(r.stdout.strip() or r.stderr.strip())
    return r.returncode == 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="胶片冲印：准备运行环境（Python 3.13 ＋ spektrafilm）")
    ap.add_argument("--check", action="store_true", help="只检查，不安装")
    ap.add_argument("--recreate", action="store_true", help="删掉 .venv 重新安装")
    ap.add_argument("--mirror", default="auto", help="pip 源：auto（默认）、tuna、aliyun、ustc、pypi 或网址")
    ap.add_argument("--yes", action="store_true", help="需要安装 uv 时不再询问")
    a = ap.parse_args(argv)
    say(f"胶片冲印 · 运行环境（spektrafilm {SPEKTRAFILM_COMMIT[:7]}）\n")
    if a.check:
        return 0 if check() else 1
    if a.recreate and VENV.exists():
        shutil.rmtree(VENV)
    if VENV.exists() and not vpy().exists():          # 文件夹挪过位置，旧环境失效
        say("  旧的 .venv 已失效，删掉重建")
        shutil.rmtree(VENV)
    try:
        mark = json.loads(MARK.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        mark = {}
    if mark.get("req") == req_hash() and check():
        say("\n环境已是最新。")
        return 0

    uv = find_uv()
    py = None if uv else find_py313()
    if not uv and not py:
        say("没有找到 Python 3.13，也没有找到 uv。")
        say("推荐安装 uv（一个 Python 管理工具，会自动下载 3.13，不影响电脑上已有的 Python）：")
        say("  curl -LsSf https://astral.sh/uv/install.sh | sh")
        if IS_WIN:
            say("Windows：powershell -ExecutionPolicy ByPass -c \"irm https://astral.sh/uv/install.ps1 | iex\"")
            return 1
        if a.yes or input("现在安装 uv 吗？输入 y 确认：").strip().lower() == "y":
            if run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"]) != 0:
                say("uv 安装失败，请检查网络后重试。")
                return 1
            uv = find_uv()
        if not uv:
            say("也可以从 python.org 安装 Python 3.13，然后重新运行。")
            return 1

    order = mirror_order(a.mirror)
    say("\n① 建运行环境（Python 3.13）")
    if not vpy().exists():
        rc = run([uv, "venv", "--python", "3.13", str(VENV)]) if uv else run([py, "-m", "venv", str(VENV)])
        if rc != 0:
            say("建环境失败。")
            return 1
    say("\n② 安装依赖（numba、OpenImageIO、colour-science 等，第一次约 5–10 分钟）")
    if uv:
        pip = [uv, "pip", "install", "--python", str(vpy())]
    else:
        run([vpy(), "-m", "pip", "install", "--upgrade", "pip", "-q"])
        pip = [vpy(), "-m", "pip", "install"]
    for i, mirror in enumerate(order):
        idx = ["--index-url", mirror] if mirror else []
        if i:
            say(f"\n  换一个源再试：{mirror}")
        if run([*pip, "-r", REQ, *idx]) == 0:
            break
    else:
        say("\n依赖安装失败：几个源都没装上。检查网络后重试，或用 --mirror <源地址> 指定能用的源。")
        return 1
    say(f"\n③ 安装 spektrafilm（锁定在 {SPEKTRAFILM_COMMIT[:7]}，不装它自带的 Qt 界面依赖）")
    if run([*pip, "--no-deps", "--force-reinstall", SPEKTRAFILM_URL]) != 0:
        say("\nspektrafilm 安装失败：需要能访问 github.com。")
        return 1
    say("\n④ 检查")
    if not check():
        return 1
    MARK.write_text(json.dumps({"req": req_hash()}), encoding="utf-8")
    run([vpy(), "-m", "photo_cull_film", "--register"])  # 登记为照片工具的插件：照片工具里马上出现「胶片冲印」页签
    say("\n完成。双击「启动胶片冲印.command」打开。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
