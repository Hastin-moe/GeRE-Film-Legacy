# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""固定位置。和照片工具（photo-cull）共用设置文件夹 ~/.photo-cull，这样一体窗口能找到胶片冲印。"""
from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path

ROOT = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))   # 仓库根目录或 PyInstaller 冻结资源目录
WEB = ROOT / "web"
CONFIG_DIR = Path.home() / ".photo-cull"
GERE_CONFIG_DIR = Path.home() / ".photo-cull-gere"
LANG_FILE = CONFIG_DIR / "lang.json"                    # 与照片工具共用的五语界面语言配置
GERE_LANG_FILE = GERE_CONFIG_DIR / "lang.json"
APPS_DIR = CONFIG_DIR / "apps"
REGISTRY = APPS_DIR / "film.json"                       # 运行中：端口、令牌、进程号（照片工具据此连过来）
INSTALL = APPS_DIR / "film-install.json"                # 安装位置：照片工具据此在需要时把胶片冲印启动起来
BATCH_FILE = APPS_DIR / "film-batch.json"               # 照片工具整批精选送冲印清单（Protocol v1.1）
HANDOFF_DIR = CONFIG_DIR / "handoff"                    # 跨模块交接目录（Protocol v1.1）
GERE_BUSY_FILE = Path.home() / ".photo-cull-gere" / "apps" / "gere-busy.json"  # GeRE 高负载避让租约
SETTINGS = CONFIG_DIR / "film" / "settings.json"        # 上次用的设置、文件夹
THUMB_DIR = CONFIG_DIR / "film" / "thumbs"
CARD_EDITS_DIR = CONFIG_DIR / "card-film-edits"         # 相机存储卡（DCIM）冲印设置零写入重定向目录
CARD_EXPORT_BASE = Path.home() / "Pictures" / "photo-cull-film-export"  # 相机存储卡成品导出安全重定向根目录
LOG_DIR = CONFIG_DIR / "logs"

REPORT_DIR = "photo-cull-report"                        # 和照片工具一样：照片文件夹里的结果文件夹
EXPORT_DIR = "photo-cull-film-export"                   # 成品放在照片旁边的这个文件夹里


def _safe_slug(name: str) -> str:
    return re.sub(r'[\\/:*?"<>|\s]+', "-", (name or "").strip()).strip("-.")[:40] or "card"


def camera_card(path) -> Path | None:
    """判断路径是否位于相机存储卡（含 DCIM 目录层级），命中时返回存储卡根目录（DCIM 上一级）。
    与 Photo-cull-GeRE 的 imaging/files.py 规则完全对齐，严守存储卡零写入红线。"""
    try:
        p = Path(path).expanduser().resolve()
    except (OSError, RuntimeError):
        p = Path(path).expanduser()
    for q in (p, *p.parents):
        if q.name.upper() == "DCIM":
            return q.parent
    return None


def is_camera_card(path) -> bool:
    return camera_card(path) is not None


def _card_label(card: Path) -> str:
    if card.name:
        return card.name
    if sys.platform == "win32" and card.drive:
        try:
            import ctypes
            buf = ctypes.create_unicode_buffer(261)
            root = card.drive + "\\"
            if ctypes.windll.kernel32.GetVolumeInformationW(root, buf, 261, None, None, None, None, 0) and buf.value.strip():
                return buf.value.strip()
        except Exception:
            pass
        return f"drive-{card.drive.rstrip(':')}"
    return "card"


def _card_folder_tag(folder: Path, card: Path) -> str:
    digest = hashlib.sha1(str(folder).encode("utf-8")).hexdigest()[:8]
    return f"{_safe_slug(_card_label(card))}_{_safe_slug(folder.name)}_{digest}"


def record_path(photo: str) -> Path:
    """每张照片的胶片冲印设置：
    普通目录：照片文件夹/photo-cull-report/film/<文件名>.<哈希>.json；
    相机存储卡（DCIM）：自动重定向至 ~/.photo-cull/card-film-edits/<卡名_目录_哈希>/<文件名>.<哈希>.json，绝不向存储卡写入。"""
    p = Path(photo).expanduser()
    try:
        rp = p.resolve()
    except (OSError, RuntimeError):
        rp = p
    h = hashlib.sha1(str(rp).encode("utf-8")).hexdigest()[:10]
    card = camera_card(rp)
    if card is not None:
        return CARD_EDITS_DIR / _card_folder_tag(rp.parent, card) / f"{p.name}.{h}.json"
    return p.parent / REPORT_DIR / "film" / f"{p.name}.{h}.json"


def export_dir(photo: str) -> Path:
    """每张照片的成品导出目录：
    普通目录：照片文件夹/photo-cull-film-export；
    相机存储卡（DCIM）：自动重定向至 ~/Pictures/photo-cull-film-export/<卡名_目录_哈希>，保护存储卡不写入。"""
    p = Path(photo).expanduser()
    try:
        rp = p.resolve()
    except (OSError, RuntimeError):
        rp = p
    card = camera_card(rp)
    if card is not None:
        return CARD_EXPORT_BASE / _card_folder_tag(rp.parent, card)
    return p.parent / EXPORT_DIR
