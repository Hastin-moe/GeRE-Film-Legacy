# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""作为照片工具（photo-cull）的插件登记自己。

照片工具不包含胶片冲印的任何代码，只读插件说明文件 ~/.photo-cull/plugins/film.json（插件协议第 1 版，
见照片工具的 photo_cull/server/plugins.py）：读到就在一体窗口里加「胶片冲印」页签，第一次切过去时用这里写的
Python 和参数把胶片冲印作为独立进程启动，再从运行文件（~/.photo-cull/apps/film.json）拿端口和令牌。

什么时候写：每次启动（server.register）、安装环境完成后（tools/setup_env.py 调 --register）。
卸载：python3 -m photo_cull_film --unregister，或直接删掉 ~/.photo-cull/plugins/film.json。
旧版照片工具（1.8-beta）读的是 ~/.photo-cull/apps/film-install.json，server.register 仍然照写，两边都能用。
"""
from __future__ import annotations

import json
import os
import sys

from pathlib import Path

from . import paths
from .version import VERSION

PLUGIN_ID = "film"
MANIFEST = paths.CONFIG_DIR / "plugins" / f"{PLUGIN_ID}.json"


def _start_spec(python: str | None = None) -> dict:
    if python is None and getattr(sys, "frozen", False):
        return {"python": sys.executable, "args": ["--no-browser"], "cwd": str(Path.home())}
    return {"python": python or sys.executable, "args": ["-m", "photo_cull_film", "--no-browser"],
            "cwd": str(paths.ROOT)}


def manifest(python: str | None = None) -> dict:
    return {
        "protocol": 1,
        "protocol_minor": 1,
        "id": PLUGIN_ID,
        "name": {"zh-CN": "胶片冲印", "zh-TW": "膠片沖印", "en": "Film Lab", "ja": "フィルム現像", "ko": "필름 현상"},
        "version": VERSION,
        "license": "GPL-3.0-or-later",
        "homepage": "https://github.com/Hastin-moe/photo-cull-film",
        "order": 10,                                   # < 50：一体窗口里排在照片筛选和照片编辑之间（筛图 → 胶片冲印 → 编辑）
        "capabilities": ["open_photo", "open_batch", "theme_sync", "lang_sync", "card_safe"],
        "start": _start_spec(python),
        "runtime": str(paths.REGISTRY),
        "starting": {"zh-CN": "第一次启动要加载 spektrafilm，可能需要十几秒。",
                     "zh-TW": "第一次啟動要載入 spektrafilm，可能需要十幾秒。",
                     "en": "The first start loads spektrafilm and can take a dozen seconds.",
                     "ja": "初回は spektrafilm の読み込みに十数秒かかることがあります。",
                     "ko": "처음에는 spektrafilm을 불러오느라 십여 초 걸릴 수 있습니다."},
        "open_photo": {"label": {"zh-CN": "胶片冲印", "zh-TW": "膠片沖印", "en": "Film Lab", "ja": "フィルム現像", "ko": "필름 현상"},
                       "tip": {"zh-CN": "把这张照片送到胶片冲印（spektrafilm 光谱胶片模拟）",
                               "zh-TW": "把這張照片送到膠片沖印（spektrafilm 光譜膠片模擬）",
                               "en": "Send this photo to Film Lab (spektrafilm spectral film simulation)",
                               "ja": "この写真をフィルム現像（spektrafilm によるスペクトルのフィルムシミュレーション）に送る",
                               "ko": "이 사진을 필름 현상(spektrafilm 분광 필름 시뮬레이션)으로 보내기"}},
        "open_batch": {"label": {"zh-CN": "精选送胶片冲印", "zh-TW": "精選送膠片沖印", "en": "Send picks to Film Lab",
                                 "ja": "セレクトをフィルム現像へ", "ko": "셀렉트를 필름 현상으로"},
                       "tip": {"zh-CN": "把这批精选照片作为专属卷轴送到胶片冲印",
                               "zh-TW": "把這批精選照片作為專屬卷軸送到膠片沖印",
                               "en": "Open this batch of picked photos as a dedicated reel in Film Lab",
                               "ja": "このセレクト写真を専用ロールとしてフィルム現像で開く",
                               "ko": "선택한 사진 묶음을 필름 현상의 전용 롤로 열기"}},
    }


def register(python: str | None = None) -> bool:
    """写（或更新）插件说明文件。内容没变就不写。失败不影响胶片冲印本身。"""
    try:
        data = json.dumps(manifest(python), ensure_ascii=False, indent=1)
        if MANIFEST.exists() and MANIFEST.read_text(encoding="utf-8") == data:
            return True
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        tmp = MANIFEST.with_suffix(".tmp")
        tmp.write_text(data, encoding="utf-8")
        tmp.replace(MANIFEST)
        return True
    except OSError as e:
        print("登记插件说明失败：", e, file=sys.stderr, flush=True)
        return False


def unregister() -> bool:
    try:
        MANIFEST.unlink()
    except FileNotFoundError:
        pass
    except OSError:
        return False
    try:
        if json.loads(paths.INSTALL.read_text(encoding="utf-8")).get("root") == str(paths.ROOT):
            os.remove(paths.INSTALL)
    except (OSError, ValueError):
        pass
    return True
