"""冲洗模式：整张冲洗 = 整图渲染（16 位量化）；从成片裁切、缩小（面积平均）；没冲洗时返回 None；
完整解码后重建主窗口的小预览。替身环境走 CPU 路径，--real 且有 Metal（或强制）时走 GPU 路径。"""
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))


def img(H=180, W=270):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    a = np.stack([0.18 * (1 + 0.8 * np.sin(xx / 17.0)), 0.18 * (1 + 0.6 * np.cos(yy / 11.0)), 0.18 + 0 * xx], -1)
    return a.astype(np.float32)


def viewer(engine, a, path="x.raf"):
    v = engine.Viewer()
    v._src = (v._src_key(path, {}), a)
    v.source = lambda p, s: v._src[1]
    return v


def test_develop_and_view():
    from photo_cull_film import diskcache, engine
    d = Path(tempfile.mkdtemp())
    diskcache.SETTINGS_FILE = d / "c.json"
    diskcache._CACHE = diskcache.DiskCache(root=d / "c", limit_bytes=1 << 28, mode="memory")
    a = img()
    orig = engine.build_params

    def no_glare(*x, **k):                    # 原版眩光用未设种子的随机数：关掉才能和整图渲染逐位比较
        p = orig(*x, **k)
        if hasattr(p, "print_render"):        # spektrafilm 替身没有这一项
            p.print_render.glare.active = False
        return p
    engine.build_params = no_glare
    v = viewer(engine, a)
    s = engine.normalize({"grain": False})
    assert not v.developed("x.raf", s) and v.view_developed("x.raf", s, 0, 10, 0, 10) is None
    m = v.develop("x.raf", s)
    assert m["developed"] and v.developed("x.raf", s) and v.develop("x.raf", s)["reused"] == "memory"
    full = v._dev[2]
    assert full.dtype == np.uint16 and full.shape == a.shape
    # 和直接整图渲染一致（同一个模拟器；16 位量化）
    sim, be = v._simulator(s)
    ref = np.clip(np.asarray(sim.process(a if engine.is_gpu_backend(be) else a.astype(np.float64)), dtype=np.float32), 0, 1)
    assert np.abs(full.astype(np.float64) / 65535 - ref).max() * 65535 <= 1.0
    # 100% 裁切
    c = v.view_developed("x.raf", s, 20, 80, 30, 130)
    assert c.shape == (60, 100, 3) and c.dtype == np.uint8
    assert np.abs(c.astype(int) - (full[20:80, 30:130] / 257.0 + 0.5).astype(int)).max() <= 1
    # 缩小到 1/4：整数倍面积平均
    q = v.view_developed("x.raf", s, 0, 180, 0, 270, 67, 45)
    blk = full[:180, :268].reshape(45, 4, 67, 4, 3).mean(axis=(1, 3)) / 257.0
    assert q.shape == (45, 67, 3) and np.abs(q.astype(float) - blk).max() <= 1.0
    # 非整数倍：仍是请求的尺寸
    assert v.view_developed("x.raf", s, 0, 180, 0, 270, 100, 66).shape == (66, 100, 3)
    # 改了设置：需要重新冲洗
    s2 = dict(s, print_exposure=1.3)
    assert not v.developed("x.raf", s2) and v.view_developed("x.raf", s2, 0, 10, 0, 10) is None


def test_preview_rebuilt_from_full_decode():
    from photo_cull_film import engine, session
    S = session.Session()
    S.path, S.decode = "x.raf", {"wb": "as_shot", "lens_correction": False}
    S.preview_src = np.zeros((10, 15, 3), np.float32)
    tok = S.src_token
    big = img(400, 600)
    assert S.adopt_full("x.raf", {}, big) and S.src_token == tok + 1 and S.preview_from in ("fine", "fast", "apple")
    assert S.preview_src.shape[1] == min(600, engine.PREVIEW_SIDE)
    assert not S.adopt_full("y.raf", {}, big)                                 # 别的照片：不替换
    assert not S.adopt_full("x.raf", {"wb": "daylight"}, big)                 # 白平衡不同：不替换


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
