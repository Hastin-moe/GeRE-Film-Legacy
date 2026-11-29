"""柔光镜：GPU（FFT 循环卷积）vs spektrafilm 原版 apply_diffusion_filter_um；整条管线里镜头前／放大机两种位置
vs 原版；设置映射（反转片选放大机按镜头前）；预览缓存分级（放大机位置只影响后半段）。"""
import copy
import os
import sys
import traceback
from pathlib import Path

import numpy as np

REAL = bool(os.environ.get("FILM_TEST_REAL"))
sys.path.insert(0, str(Path(__file__).parent))


def _mlx():
    if not REAL:
        return False
    try:
        import mlx.core  # noqa: F401
        return True
    except ImportError:
        return False


def test_settings_mapping():
    from photo_cull_film import engine
    assert engine.diffusion_position({}) == ""
    assert engine.diffusion_position({"diffusion": "enlarger"}) == "enlarger"
    assert engine.diffusion_position({"diffusion": "enlarger", "film": "fujifilm_velvia_100"}) == "camera"
    a, b = {"diffusion": "enlarger"}, {"diffusion": "enlarger", "diff_strength": 1.0}
    assert engine.clean_key(a) == engine.clean_key(b) == engine.clean_key({})      # 放大机位置不影响负片
    c, d = {"diffusion": "camera"}, {"diffusion": "camera", "diff_strength": 1.0}
    assert engine.clean_key(c) != engine.clean_key(d) != engine.clean_key({})
    n = engine.normalize({"diffusion": "x", "diff_family": "y", "diff_strength": 9})
    assert n["diffusion"] == "off" and n["diff_family"] == "black_pro_mist" and n["diff_strength"] == 2


def test_kernel_vs_reference():
    if not _mlx():
        return "skip"
    import mlx.core as mx
    from spektrafilm.model import diffusion as D
    from spektrafilm.runtime.params_schema import DiffusionFilterParams
    from photo_cull_film.accel import diffusion as G
    rng = np.random.default_rng(0)
    for H, W, px in ((200, 300, 30.0), (257, 391, 12.0)):
        img = rng.random((H, W, 3)) * 0.3 + 0.01
        img[H // 3:H // 3 + 8, W // 2:W // 2 + 8] = 30.0
        for fam in D.DIFFUSION_FILTER_FAMILIES:
            p = DiffusionFilterParams(active=True, filter_family=fam, strength=1.0, halo_warmth=0.4)
            ref = D.apply_diffusion_filter_um(img, p, pixel_size_um=px)
            out = np.moveaxis(np.asarray(G.apply(mx.array(np.moveaxis(img, -1, 0).astype(np.float32)), p, px)), 0, -1)
            assert np.abs(out - ref).max() / np.abs(ref).max() < 1e-6, fam
    assert G._good_size(1031) >= 1031 and all(f in (2, 3, 5, 7) for f in _factors(G._good_size(1031)))


def _factors(n):
    out, d = [], 2
    while n > 1:
        while n % d == 0:
            out.append(d)
            n //= d
        d += 1
    return out


def test_pipeline_vs_reference():
    if not _mlx():
        return "skip"
    from test_accel import params, scene
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    from spektrafilm.runtime.process import Simulator
    img = scene(240, 360)
    for st in ({"grain": False, "diffusion": "camera", "diff_family": "pro_mist", "diff_strength": 1.0},
               {"grain": False, "diffusion": "enlarger", "diff_family": "cinebloom", "diff_strength": 0.5, "diff_warmth": 0.5}):
        p = params(st)
        ref = np.clip(Simulator(copy.deepcopy(p)).process(img.astype(np.float64)), 0, 1)
        g = GpuSimulator(copy.deepcopy(p))
        out = np.clip(g.process(img), 0, 1)
        assert not g.fallbacks, g.fallbacks
        e = np.abs(out - ref) * 65535
        print(f"    {st['diffusion']} {st['diff_family']}: 16 位 p99 {np.percentile(e, 99):.2f} 最大 {e.max():.2f}")
        assert np.percentile(e, 99) <= 6 and e.max() <= 20, st
        off = np.clip(GpuSimulator(copy.deepcopy(params({"grain": False}))).process(img), 0, 1)
        assert np.abs(off - out).max() > 1e-3                                       # 确实起作用


def test_staged_preview_with_diffusion():
    if not _mlx():
        return "skip"
    from photo_cull_film import engine
    from test_accel import scene
    if engine.backend_choice() != "metal":                 # 分级缓存只在 GPU 预览里用
        return "skip"
    img = scene(200, 300)
    r = engine.Renderer()
    s0 = engine.normalize({"diffusion": "enlarger", "diff_strength": 0.5})
    r.render(img, s0, preview=True, src_token=1)
    s1 = dict(s0, diff_strength=1.0)
    a = r.render(img, s1, preview=True, src_token=1)
    assert r.last_staged == "film"                                                  # 放大机柔光镜：复用负片
    b = engine.Renderer().render(img, s1, preview=True, src_token=2)
    assert np.array_equal(a, b)
    s2 = dict(s1, diffusion="camera")
    r.render(img, s2, preview=True, src_token=1)
    assert r.last_staged == ""                                                       # 镜头前：负片要重算


if __name__ == "__main__":
    tests = [(k, v) for k, v in list(globals().items()) if k.startswith("test_") and callable(v)]
    bad = skip = 0
    for name, fn in tests:
        try:
            r = fn()
            print(f"  {'-' if r == 'skip' else '✓'} {name}{'（跳过）' if r == 'skip' else ''}")
            skip += r == "skip"
        except Exception:
            bad += 1
            print(f"  ✗ {name}")
            traceback.print_exc()
    print(f"{len(tests) - bad - skip}/{len(tests) - skip} 通过" + (f"，{skip} 项跳过" if skip else ""))
    sys.exit(1 if bad else 0)
