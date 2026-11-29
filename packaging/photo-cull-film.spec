# -*- mode: python ; coding: utf-8 -*-
# PyInstaller 打包配置：生成独立 GPLv3 胶片冲印插件应用「PhotoCullFilm.app」（macOS Apple Silicon）。
# 不要直接运行它，请用 tools/build_mac_app.py。
import importlib.util
import re
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs, collect_submodules, copy_metadata

ROOT = Path(SPECPATH).resolve().parent
VERSION = re.search(r'^VERSION = "([^"]+)"', (ROOT / "photo_cull_film" / "version.py").read_text(encoding="utf-8"), re.M).group(1)
SHORT = ".".join((re.findall(r"\d+", VERSION) + ["0", "0"])[:3])

datas = [(str(ROOT / "web"), "web"), (str(ROOT / "licenses"), "licenses")]
if (ROOT / "LICENSE").is_file():
    datas.append((str(ROOT / "LICENSE"), "."))
binaries = []

# spektrafilm & photo_cull_film 需要保留 .py 源码以便 numba @njit 运行时读取函数源码，并收集 212 份光谱配置文件与元数据
datas += collect_data_files("spektrafilm", include_py_files=True)
datas += collect_data_files("photo_cull_film", include_py_files=True)
datas += copy_metadata("spektrafilm")

# 科学计算与影像编解码二进制 / 数据文件（lensfunpy 含 55 份镜头校正 XML 数据库）
for pkg in ("lensfunpy", "rawpy", "pillow_heif", "OpenImageIO", "exiv2", "pyfftw", "colour", "llvmlite", "numba"):
    binaries += collect_dynamic_libs(pkg)
    datas += collect_data_files(pkg)

# Apple Silicon MLX Metal GPU 运行库（跳过 C++ 头文件和 cmake）
_mlx = importlib.util.find_spec("mlx")
if _mlx and _mlx.submodule_search_locations:
    _mlx_lib = Path(next(iter(_mlx.submodule_search_locations))) / "lib"
    if _mlx_lib.is_dir():
        for _dl in sorted(_mlx_lib.glob("*.dylib")):
            binaries.append((str(_dl), "mlx/lib"))
        _mlib = _mlx_lib / "mlx.metallib"
        if _mlib.is_file():
            datas.append((str(_mlib), "mlx/lib"))

hiddenimports = (
    collect_submodules("photo_cull_film")
    + collect_submodules("spektrafilm")
    + collect_submodules("numba")
    + [
        "llvmlite", "llvmlite.binding", "colour", "opt_einsum",
        "skimage.transform", "skimage.util", "scipy.ndimage", "scipy.sparse", "scipy.special",
        "rawpy", "pillow_heif", "lensfunpy", "OpenImageIO", "exiv2", "pyfftw", "exifread",
        "mlx", "mlx.core", "mlx._reprlib_fix", "mlx.__array_api_info",
        "objc", "Foundation", "Quartz",
    ]
)

icon_path = ROOT / "packaging" / "icon.icns"

a = Analysis(
    [str(ROOT / "film_desktop.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    excludes=[
        "tkinter", "IPython", "jupyter", "notebook", "PySide6", "PyQt5", "PyQt6",
        "napari", "pytest", "sphinx", "docutils", "pandas",
    ],
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz, a.scripts, [],
    exclude_binaries=True,
    name="PhotoCullFilm",
    console=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(exe, a.binaries, a.datas, name="PhotoCullFilm")
app = BUNDLE(
    coll,
    name="PhotoCullFilm.app",
    icon=str(icon_path) if icon_path.is_file() else None,
    bundle_identifier="io.github.photo-cull-film",
    version=SHORT,
    info_plist={
        "CFBundleName": "PhotoCullFilm",
        "CFBundleDisplayName": "PhotoCullFilm",
        "CFBundleShortVersionString": SHORT,
        "CFBundleVersion": SHORT,
        "PhotoCullFilmVersion": VERSION,
        "CFBundleDevelopmentRegion": "zh_CN",
        "CFBundleLocalizations": ["zh_CN", "zh_TW", "en", "ja", "ko"],
        "LSApplicationCategoryType": "public.app-category.photography",
        "LSMinimumSystemVersion": "13.0",
        "NSHighResolutionCapable": True,
        "NSRequiresAquaSystemAppearance": False,
        "NSHumanReadableCopyright": "© 2026 Hastin-moe · GPL-3.0-or-later · spektrafilm © Andrea Volpato (GPLv3)",
    },
)
