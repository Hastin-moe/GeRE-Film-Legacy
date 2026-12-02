# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""独立 Mac 应用（PhotoCullFilm.app）入口。

与 PhotocullGeRE.app 严格分进程、分许可证运行：
  · 单独双击时：启动本机服务、登记插件说明并在浏览器打开暗房界面；
  · 由 PhotocullGeRE（或任何遵循插件协议 v1 的主程序）以 `--no-browser` 拉起时：静默启动本机服务供一体窗口页签连接；
  · 传入 `--selftest` 时：验证所有打包依赖、光谱数据、lensfun 数据库与 Metal GPU 渲染后退出。
"""
from __future__ import annotations

import multiprocessing
import os
import sys
from pathlib import Path


def _prepare_runtime():
    """在只读安装目录内运行时，将 numba / matplotlib 缓存指向用户目录，并在 Windows 冻结包内注册 NVIDIA CUDA DLL。"""
    cache_base = Path.home() / ".photo-cull" / "film"
    for env_key, sub in (("NUMBA_CACHE_DIR", "numba-cache"), ("MPLCONFIGDIR", "mpl-cache")):
        target = cache_base / sub
        try:
            target.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        os.environ.setdefault(env_key, str(target))
    if sys.platform == "win32":
        import warnings
        warnings.filterwarnings("ignore", message="CUDA path could not be detected.*", module=r"cupy\._environment")
        bases = []
        if getattr(sys, "frozen", False):
            mp = Path(getattr(sys, "_MEIPASS", Path(sys.executable).resolve().parent))
            bases.extend([mp, mp / "nvidia", Path(sys.executable).resolve().parent])
        else:
            bases.append(Path(sys.prefix) / "Lib" / "site-packages" / "nvidia")
        parts = os.environ.get("PATH", "").split(os.pathsep)
        for base in bases:
            if not base.is_dir():
                continue
            dirs = [base] if base.name != "nvidia" else []
            if base.name == "nvidia":
                cr = base / "cuda_runtime"
                if cr.is_dir() and not os.environ.get("CUDA_PATH"):
                    os.environ["CUDA_PATH"] = str(cr)
                for sub in sorted(base.iterdir()):
                    for d in (sub / "bin", sub / "lib"):
                        if d.is_dir():
                            dirs.append(d)
            for d in dirs:
                s = str(d)
                try:
                    os.add_dll_directory(s)
                except OSError:
                    pass
                if s not in parts:
                    parts.insert(0, s)
        os.environ["PATH"] = os.pathsep.join(parts)


def _attach_win_console():
    if sys.platform != "win32" or not getattr(sys, "frozen", False) or sys.stdout is not None:
        return
    try:
        import ctypes
        if ctypes.windll.kernel32.AttachConsole(-1):
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1)
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1)
    except Exception:
        pass


def main() -> int:
    multiprocessing.freeze_support()
    _prepare_runtime()
    # macOS Finder 双击启动 .app 时会注入 -psn_... 参数，过滤掉避免 argparse 报错
    argv = [a for a in sys.argv[1:] if not a.startswith("-psn_")]
    if "--selftest" in argv:
        _attach_win_console()
    from photo_cull_film.server import main as server_main
    return server_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
