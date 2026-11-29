"""胶片预设：内置预设的胶片／相纸都存在、分档表、应用与吸附、本地库的保存／改名／删除／导入导出、文件校验。"""
import json
import sys
import tempfile
import traceback
from pathlib import Path

from photo_cull_film import engine, presets, stocks

TMP = Path(tempfile.mkdtemp(prefix="film-presets-"))


def test_builtin():
    b = presets.builtin()
    sport = [d for d in b if d["tier"] == "sport"]
    port = [d for d in b if d["tier"] == "portrait"]
    assert len(sport) == 14 and len(port) == 5 and len({d["id"] for d in b}) == len(b)
    for d in b:
        assert d["settings"]["film"] in stocks.FILM_IDS and d["settings"]["paper"] in stocks.PAPER_IDS, d["id"]
        assert presets.validate(d)["id"] == d["id"]
    for k, st in presets.SPORT_STEPS.items():
        assert len(st["names"]) == len(st["values"]) and 0 <= st["default"] < len(st["values"]), k
        for v in st["values"]:
            assert all(kk in engine.DEFAULTS for kk in v), (k, v)
            for kk, vv in v.items():          # 每档都在引擎允许的范围内
                if kk in engine.RANGES:
                    lo, hi = engine.RANGES[kk]
                    assert lo <= vv <= hi, (k, kk, vv)
        nums = [next(vv for vv in v.values() if isinstance(vv, float)) for v in st["values"]
                if any(isinstance(vv, float) for vv in v.values())]
        assert nums == sorted(nums) and len(set(nums)) == len(nums), (k, nums)     # 档位单调、不重复
    # 默认档位 = 引擎默认值（分档模式下什么都不动时和自由模式一致）
    s = presets.apply(sport[0])
    for k in ("exposure_ev", "print_exposure", "cct_shift", "tint_shift", "couplers", "grain_size", "halation_amount"):
        assert s[k] == engine.DEFAULTS[k], k
    assert s["tier"] == "sport" and s["film"] == "kodak_ultramax_400"


def test_apply_and_snap():
    p = next(d for d in presets.builtin() if d["id"] == "sport-night-game")
    s = presets.apply(p, {"raw_decode": "fast", "wb": "tungsten"}, {"exposure": 4, "grain": 0, "halation": 3, "temp": 0, "tint": 8, "punch": 1})
    assert s["exposure_ev"] == 2.0 and s["grain"] is False and s["halation_amount"] == 2.2 and s["cct_shift"] == -80
    assert s["tint_shift"] == 20 and s["couplers"] == 0.4 and s["y_shift"] == 0 and s["m_shift"] == 0
    assert s["raw_decode"] == "fast" and s["wb"] == "tungsten" and s["film"] == "kodak_vision3_500t"
    ch = presets.snap(p["steps"], dict(s, exposure_ev=0.6, couplers=1.35))
    assert ch["exposure"] == 3 and ch["punch"] == 6 and ch["grain"] == 0 and ch["halation"] == 3


def test_library_roundtrip():
    presets.LIBRARY = TMP / "lib"
    d = presets.save("My Look", engine.normalize({"film": "kodak_portra_160", "exposure_ev": 0.5}), tier="portrait",
                     parent="portrait-soft-skin")
    assert d["id"] == "my-look" and d["settings"] == {"film": "kodak_portra_160", "exposure_ev": 0.5}
    assert [x["id"] for x in presets.library()] == ["my-look"]
    d2 = presets.save("我的风格", {"couplers": 1.4})
    assert d2["id"].startswith("user") and d2["settings"] == {"couplers": 1.4}
    assert presets.rename("my-look", "改过的名字")["name"] == "改过的名字"
    out = presets.export_file("my-look", TMP)
    assert out.name == "my-look.pcfilm" and json.loads(out.read_text())["format"] == "pcfilm"
    imp = presets.import_file(out)                                  # 和库里的同 id：自动换 id，记下来源
    assert imp["id"] != "my-look" and imp["parent"] == "portrait-soft-skin"
    b = presets.export_file("sport-fuji-live", TMP / "x.pcfilm")    # 内置的也能导出
    imp2 = presets.import_file(b)
    assert imp2["id"] != "sport-fuji-live" and imp2["parent"] == "sport-fuji-live" and imp2.get("steps")
    assert presets.delete("my-look") and not presets.delete("my-look")
    try:
        presets.save("x", {}, pid="sport-fuji-live")
        raise AssertionError("不应能覆盖内置预设")
    except ValueError:
        pass


def test_validate():
    for bad in ({}, {"format": "other"}, {"format": "pcfilm", "id": "Bad ID"}):
        try:
            presets.validate(bad)
            raise AssertionError(bad)
        except ValueError:
            pass
    d = presets.validate({"format": "pcfilm", "version": 9, "id": "future", "name": "未来", "unknown": 1,
                          "settings": {"exposure_ev": 99, "nope": 1, "film": "kodak_gold_200"}, "tier": "x"})
    assert d["settings"] == {"exposure_ev": 5.0, "film": "kodak_gold_200"} and d["tier"] == "" and "unknown" not in d
    try:
        presets.loads("{not json")
        raise AssertionError
    except ValueError:
        pass


def test_api():
    """/api/presets*：列表、另存为、改名、导入、删除（导出要选文件夹，单独测 export_file）。"""
    import threading
    import urllib.request
    from photo_cull_film import server
    presets.LIBRARY = TMP / "lib-api"
    srv, url = server.serve(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    base = url.split("/?")[0]

    def post(path, body):
        r = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                   headers={"X-Token": server.TOKEN, "Content-Type": "application/json"})
        return json.loads(op.open(r, timeout=30).read())
    try:
        r = post("/api/presets", {})
        assert len(r["presets"]) == 19 and r["sport_steps"]["exposure"]["values"][4] == {"exposure_ev": 2.0}
        r = post("/api/presets/save", {"name": "Api One", "settings": {"couplers": 1.4}, "tier": "street"})
        assert r["saved"]["id"] == "api-one" and any(p["id"] == "api-one" and not p["builtin"] for p in r["presets"])
        r = post("/api/presets/rename", {"id": "api-one", "name": "改名"})
        assert next(p for p in r["presets"] if p["id"] == "api-one")["name"] == "改名"
        text = presets.dumps(next(p for p in presets.builtin() if p["id"] == "portrait-airy"))
        r = post("/api/presets/import", {"text": text})
        assert r["saved"]["parent"] == "portrait-airy"
        r = post("/api/presets/delete", {"id": "api-one"})
        assert not any(p["id"] == "api-one" for p in r["presets"])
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
    print(f"{len(tests) - bad}/{len(tests)} 通过")
    sys.exit(1 if bad else 0)
