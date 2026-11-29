"""作为照片工具插件的登记：说明文件的内容符合插件协议第 1 版，启动时自动写，--unregister 删掉。
照片工具那边的读取逻辑在它自己的仓库里测（photo-cull-main/tests/test_plugins.py）。"""
import json
import re
import subprocess
import sys
import threading
import traceback
from pathlib import Path

from photo_cull_film import paths, plugin, server


def test_manifest_fields():
    d = plugin.manifest()
    assert d["protocol"] == 1 and d["protocol_minor"] == 1 and d["id"] == "film" and re.match(r"^[a-z][a-z0-9-]{0,31}$", d["id"])
    assert d["version"].endswith("-GeRE")
    assert set(("open_photo", "open_batch", "theme_sync", "lang_sync", "card_safe")).issubset(set(d["capabilities"]))
    assert Path(d["start"]["python"]).is_file() and d["start"]["args"][:2] == ["-m", "photo_cull_film"]
    assert "--no-browser" in d["start"]["args"] and d["start"]["cwd"] == str(paths.ROOT)
    assert d["runtime"] == str(paths.REGISTRY)
    for lang in ("zh-CN", "zh-TW", "en", "ja", "ko"):
        assert d["name"][lang] and d["open_photo"]["label"][lang] and d["open_photo"]["tip"][lang] and d["starting"][lang]
        assert d["open_batch"]["label"][lang] and d["open_batch"]["tip"][lang]


def test_register_on_start_and_unregister():
    plugin.unregister()                                  # 同一次测试里别的文件可能已经启动过服务
    assert not plugin.MANIFEST.exists()
    srv, url = server.serve(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        d = json.loads(plugin.MANIFEST.read_text(encoding="utf-8"))
        assert d["id"] == "film"
        run = json.loads(paths.REGISTRY.read_text(encoding="utf-8"))       # 照片工具从运行文件拿端口和令牌
        assert f":{run['port']}/" in url and run["token"] in url
        assert paths.INSTALL.exists()                                       # 旧版照片工具（1.8-beta）读这个
    finally:
        srv.shutdown()
    r = subprocess.run([sys.executable, "-m", "photo_cull_film", "--unregister"], capture_output=True, text=True)
    assert r.returncode == 0 and not plugin.MANIFEST.exists() and not paths.INSTALL.exists(), r.stdout + r.stderr
    r = subprocess.run([sys.executable, "-m", "photo_cull_film", "--register"], capture_output=True, text=True)
    assert r.returncode == 0 and plugin.MANIFEST.exists(), r.stdout + r.stderr


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    bad = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ✓ {name}")
        except Exception:
            bad += 1
            print(f"  ✗ {name}")
            traceback.print_exc()
    print(f"{len(tests) - bad}/{len(tests)} 通过")
    sys.exit(1 if bad else 0)
