#!/usr/bin/env python3
"""跑测试：python3 tests/run.py [--real]

默认用 tests/stub 里的 spektrafilm 替身（不做真正的光谱计算），任何 Python 3.9+ 都能跑，测界面接口、设置、导出流程。
加 --real 时用 .venv 里真正的 spektrafilm（需要先运行「安装环境」），会多跑一项真实渲染。
HOME 指向临时文件夹，不碰你自己的设置。
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _real_python() -> str:
    if os.name == "nt":
        for cand in (ROOT / ".venv" / "Scripts" / "python.exe", ROOT.parent / ".venv" / "Scripts" / "python.exe"):
            if cand.is_file():
                return str(cand)
    else:
        cand = ROOT / ".venv" / "bin" / "python"
        if cand.is_file():
            return str(cand)
    return sys.executable


def main() -> int:
    real = "--real" in sys.argv
    py = _real_python() if real else sys.executable
    tmp_home = tempfile.mkdtemp(prefix="film-home-")
    env = dict(os.environ, HOME=tmp_home, USERPROFILE=tmp_home, PHOTO_CULL_NO_BROWSER="1",
               PYTHONPATH=os.pathsep.join([str(ROOT)] + ([] if real else [str(HERE / "stub")])),
               FILM_TEST_REAL="1" if real else "")
    bad = 0
    for f in sorted(HERE.glob("test_*.py")):
        print(f"● {f.name}", flush=True)
        bad += subprocess.run([py, str(f)], env=env).returncode != 0
    print("\n全部通过" if not bad else f"\n{bad} 个文件有失败")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
