"""设置、参数映射、读图、预览缓存、导出队列、本机接口。默认用 spektrafilm 替身；--real 时额外做一次真实渲染。"""
import json
import os
import sys
import tempfile
import time
import traceback
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

from photo_cull_film import engine, paths, server, session, stocks

REAL = bool(os.environ.get("FILM_TEST_REAL"))
TMP = Path(tempfile.mkdtemp(prefix="film-test-"))


def make_photos(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1)
    yy, xx = np.mgrid[0:800, 0:1200]
    a = (np.sin(xx / 30) * np.cos(yy / 40))[..., None] * 60 + 120 + rng.normal(0, 10, (800, 1200, 3))
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(d / "A001.JPG", quality=90)
    Image.fromarray(np.clip(a[::-1] * 0.8, 0, 255).astype(np.uint8)).save(d / "A002.jpg", quality=90)
    (d / "notes.txt").write_text("x")
    return d


SRC = make_photos(TMP / "photos")


def test_normalize():
    s = engine.normalize({"exposure_ev": 99, "grain": 0, "format": "8x10", "film": "kodak_gold_200", "junk": 1})
    assert s["exposure_ev"] == 5 and s["grain"] is False and s["format"] == "135" and s["film"] == "kodak_gold_200"
    assert "junk" not in s and engine.normalize(None) == engine.DEFAULTS
    assert engine.settings_key({"film": "kodak_gold_200"}) == engine.settings_key({"film": "kodak_gold_200", "junk": 2})


def test_catalog():
    cat = stocks.catalog({"kodak_portra_400", "kodak_portra_endura", "fujifilm_velvia_100", "something_new"})
    films = [i["id"] for g in cat["films"] for i in g["items"]]
    assert films == ["kodak_portra_400", "fujifilm_velvia_100"] and cat["other"] == ["something_new"]
    assert stocks.is_positive("fujifilm_velvia_100") and not stocks.is_positive("kodak_portra_400")
    full = stocks.catalog()
    assert sum(len(g["items"]) for g in full["films"]) == 20 and sum(len(g["items"]) for g in full["papers"]) == 8


def test_build_params():
    if REAL:
        return
    p = engine.build_params({"exposure_ev": 1.5, "y_shift": 4, "grain_size": 2, "format": "120", "sharpen": False}, preview=True)
    assert p.camera.exposure_compensation_ev == 1.5 and p.enlarger.y_filter_shift == 4 and p.camera.film_format_mm == 60
    assert abs(p.film_render.grain.particle_area_um2 - 0.8) < 1e-9 and p.scanner.unsharp_mask == (0.0, 0.0)
    assert p.settings.preview_mode is True and p.io.input_color_space == "ProPhoto RGB" and p.io.scan_film is False
    assert engine.build_params({"film": "fujifilm_velvia_100"}).io.scan_film is True
    assert engine.build_params({}, preview=True, preview_grain=True).settings.preview_mode is False
    # 色温／色调叠加到手动滤色上：暖 40 mired = 黄 −10、品红 −4.28；色调 +10（偏品红）= 品红滤色 −10
    p = engine.build_params({"y_shift": 4, "m_shift": 2, "cct_shift": 40, "tint_shift": 10})
    assert abs(p.enlarger.y_filter_shift - (4 - 10)) < 1e-9 and abs(p.enlarger.m_filter_shift - (2 - 4.28 - 10)) < 1e-9
    assert engine.normalize({"cct_shift": 999})["cct_shift"] == 150


def test_load_display():
    src = engine.load_source(str(SRC / "A001.JPG"))
    assert src.kind == "display" and src.size == (1200, 800) and src.image.dtype == np.float32
    assert 0 <= float(src.image.min()) and float(src.image.max()) < 1.2 and src.note


def test_session_preview_cache():
    from spektrafilm.runtime.process import Simulator   # 替身里有计数；真实的没有
    s = engine.normalize({})
    info = session.SESSION.open(str(SRC / "A001.JPG"), s)
    assert info["size"] == (1200, 800)
    jpg, ms = session.SESSION.preview(s)
    assert jpg[:2] == b"\xff\xd8"
    if not REAL:
        n = Simulator.created
        jpg2, ms2 = session.SESSION.preview(s)                # 同样的设置：直接用缓存
        assert jpg2 == jpg and ms2 == 0 and Simulator.created == n
        session.SESSION.preview({**s, "exposure_ev": 1.0})   # 改了设置：重新渲染
        assert Simulator.created == n + 1


def test_records_and_list():
    photo = str(SRC / "A002.jpg")
    session.save_record(photo, {"film": "kodak_gold_200", "exposure_ev": 0.7})
    assert session.load_record(photo)["exposure_ev"] == 0.7
    assert paths.record_path(photo).parent == SRC / "photo-cull-report" / "film"
    items = session.list_folder(str(SRC))
    assert [i["name"] for i in items] == ["A001.JPG", "A002.jpg"] and items[1]["edited"] and not items[0]["edited"]
    assert session.thumbnail(str(SRC / "A001.JPG"))[:2] == b"\xff\xd8"


def test_export_job():
    ex = session.exporter()
    job = ex.add(str(SRC / "A001.JPG"), {"film": "kodak_gold_200", "paper": "kodak_supra_endura"}, "jpeg", 600)
    for _ in range(600):
        st = next(j for j in ex.status() if j["id"] == job["id"])
        if st["state"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert st["state"] == "done", st
    out = Path(st["out"])
    assert out.parent == SRC / "photo-cull-film-export" and "Kodak-Gold-200" in out.name and out.is_file()
    assert max(Image.open(out).size) == 600


def test_server():
    srv, url = server.serve(0)
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = url.split("/?")[0]

    def req(path, body=None, raw=False, token=True):
        r = urllib.request.Request(base + path, data=None if body is None else json.dumps(body).encode(),
                                   method="GET" if body is None else "POST",
                                   headers={"X-Token": server.TOKEN if token else "x", "Content-Type": "application/json"})
        data = op.open(r, timeout=60).read()
        return data if raw else json.loads(data)
    try:
        assert json.loads(op.open(base + "/ping").read())["app"] == "film"
        reg = json.loads(paths.REGISTRY.read_text())
        assert reg["port"] == srv.server_address[1] and reg["token"] == server.TOKEN
        assert json.loads(paths.INSTALL.read_text())["root"] == str(paths.ROOT)
        page = op.open(url).read().decode()
        assert "胶片冲印" in page and "__VER__" not in page
        st = req("/api/status")
        assert st["spektrafilm"]["ok"] and st["catalog"]["films"] and st["defaults"]["film"] == stocks.DEFAULT_FILM
        assert len(req("/api/list?folder=" + urllib.request.quote(str(SRC)))["items"]) == 2
        ping = json.loads(op.open(base + "/ping").read())
        assert ping["app"] == "film" and ping["protocol_minor"] == 1 and ping["version"].endswith("-GeRE")
        b_res = req("/api/batch", {"items": [{"path": str(SRC / "A002.jpg"), "score": 9.2, "label": "精选"}], "title": "精选测试"})
        assert len(b_res["items"]) == 1 and b_res["items"][0]["score"] == 9.2
        # 相机存储卡（DCIM）零写入重定向校验
        card_photo = SRC / "CARD" / "DCIM" / "100MSDCF" / "DSC0001.JPG"
        card_photo.parent.mkdir(parents=True, exist_ok=True)
        card_photo.write_bytes((SRC / "A002.jpg").read_bytes())
        assert paths.is_camera_card(card_photo)
        assert paths.CARD_EDITS_DIR in paths.record_path(str(card_photo)).parents
        assert paths.CARD_EXPORT_BASE in paths.export_dir(str(card_photo)).parents
        d_open = req("/api/open", {"path": str(SRC / "A002.jpg"), "defer": True})
        assert d_open["deferred"] and d_open["size"][0] > 0 and d_open["saved"]
        # 服务端跨窗口放大查看状态同步（规避 macOS WKWebView 跨域 iframe 与独立窗口 localStorage 分区隔离）
        vs0 = req("/api/view/sync")
        assert vs0["path"] == str(SRC / "A002.jpg") and vs0["seq"] >= 1
        vs1 = req("/api/view/sync", {"path": str(SRC / "A001.JPG"), "settings": {"exposure_ev": 0.4}, "theme": "light"})
        assert vs1["path"] == str(SRC / "A001.JPG") and vs1["settings"]["exposure_ev"] == 0.4 and vs1["theme"] == "light"
        assert req("/api/view/sync")["seq"] == vs1["seq"]
        th2k = req("/api/thumb?side=2560&path=" + urllib.request.quote(str(SRC / "A002.jpg")), raw=True)
        assert th2k[:2] == b"\xff\xd8"
        o = req("/api/open", {"path": str(SRC / "A002.jpg")})
        assert o["saved"] and o["settings"]["exposure_ev"] == 0.7     # 上一项测试存的设置
        jpg = req("/api/preview", {"settings": o["settings"]}, raw=True)
        assert jpg[:2] == b"\xff\xd8"
        info = req("/api/view/info", {"path": str(SRC / "A002.jpg"), "settings": o["settings"]})
        assert info["width"] > 0 and info["height"] > 0 and info["max_side"] >= 256
        page_v = op.open(base + "/viewer?t=" + urllib.request.quote(server.TOKEN)).read().decode()
        assert "放大查看" in page_v and "__VER__" not in page_v
        tile = req("/api/view", {"path": str(SRC / "A002.jpg"), "settings": o["settings"],
                                 "x0": 0, "y0": 0, "x1": min(64, info["width"]), "y1": min(64, info["height"])}, raw=True)
        assert tile[:2] == b"\xff\xd8"
        assert req("/api/view/reset", {})["ok"]
        assert req("/api/export", {"path": str(SRC / "A002.jpg"), "settings": o["settings"], "fmt": "tiff", "long_edge": 400})["job"]
        try:
            req("/api/status", token=False)
            raise AssertionError("没有令牌也能访问")
        except urllib.error.HTTPError as e:
            assert e.code == 403
    finally:
        srv.shutdown()


def test_server_running_detect():
    srv, url = server.serve(0)
    import threading
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        assert server.running() == url
    finally:
        srv.shutdown()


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
    print(f"{len(tests) - bad}/{len(tests)} 通过" + ("（真实 spektrafilm）" if REAL else "（spektrafilm 替身）"))
    sys.exit(1 if bad else 0)
