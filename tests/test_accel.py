"""加速后端的测试。

任何环境都跑：硬件档位推导（模拟 8/16/24/64 GB 和无 GPU 的机器）。
--real（用 .venv 里真正的 spektrafilm）且装了 MLX 时再跑：
  · 基础运算 vs spektrafilm／colour（模糊、插值、2D LUT、CAM16 色域压缩）
  · GPU 管线 vs 原版（颗粒、眩光关掉——原版这两项用了未设种子的随机数，每次都不同）：
      16 位输出 99% 分位 ≤ 6 级、最大 ≤ 20 级；8 位输出 ≥ 99.5% 像素完全相同、其余只差 1 级
      （差异集中在最暗的高饱和通道：float32 的舍入经 XYZ→RGB 相减和 sRGB 暗部斜率放大，见 README「精度」）
  · 分块大小不同 → 输出逐位相同；同一张图重复导出（含颗粒、眩光）逐位相同
  · 颗粒：各灰阶的均值、标准差和原版一致
  · CPU 多进程后备 = 原版（逐位相同）
在有 Metal 的 Mac 上另外跑：Metal 内核（IIR、泊松）和同算法的 CPU 版逐项比对、泊松分布检验。
"""
import copy
import os
import sys
import tempfile
import traceback
from pathlib import Path

import numpy as np

REAL = bool(os.environ.get("FILM_TEST_REAL"))
from photo_cull_film.accel import hw, xp as mx          # noqa: E402
HAVE_MLX = REAL and mx.has_gpu()
HAVE_METAL = REAL and mx.has_metal()
HAVE_GPU_KERNEL = REAL and mx.has_gpu()

TMP = Path(tempfile.mkdtemp(prefix="film-accel-"))


def fake(gb, metal=True, p=10):
    return dict(mem_bytes=gb * 2 ** 30, gpu_working_set=int(gb * 0.7 * 2 ** 30) if metal else 0, p_cores=p,
                metal=metal, chip="test", gpu_cores=16, mlx="test")


# ───────────────────────── 任何环境 ─────────────────────────

def test_fast_lut_interpolation():
    """极速近似的 3D 查找表（numpy 版；Mac 上同一份代码用 MLX 跑）：线性函数插值完全准确、格点上准确、
    三个方向小数相同等边界情况、越界按边界取、格点越密误差越小。"""
    from photo_cull_film.accel.fastlut import Lut3D, domain, grid
    lo, hi = domain([0.1, 0.15, 0.2], [2.8, 3.0, 3.2])
    A = np.array([[0.7, -0.2, 0.1], [0.3, 0.5, 0.2], [-0.1, 0.4, 0.9]], np.float32)
    lin = lambda c: A @ c + 0.25
    L = Lut3D.build(lin, lo, hi, 9)
    rng = np.random.default_rng(3)
    x = rng.uniform(lo, hi, (5000, 3)).T.astype(np.float32)
    assert np.abs(L.apply(x) - lin(x)).max() < 2e-5                  # 四面体插值对线性函数是准确的
    g = grid(lo, hi, 9)
    assert np.abs(L.apply(g) - lin(g)).max() < 2e-5
    step = (hi - lo) / 8
    ties = np.stack([lo + step * np.array(t) for t in ([.5, .5, .5], [.3, .3, .7], [.7, .3, .3], [.3, .7, .7], [1, 1, 1], [8, 8, 8])], 1)
    assert np.abs(L.apply(ties.astype(np.float32)) - lin(ties.astype(np.float32))).max() < 2e-5
    far = np.array([[-9, 99], [-9, 99], [-9, 99]], np.float32)
    assert np.allclose(L.apply(far), lin(np.stack([lo, hi], 1).astype(np.float32)), atol=2e-5)
    curvy = lambda c: (lambda y: y / (1 + y))(A.clip(0) @ (10.0 ** -c))
    errs = [float(np.percentile(np.abs(Lut3D.build(curvy, lo, hi, n).apply(x) - curvy(x)), 99)) for n in (17, 33, 65)]
    assert errs[0] > errs[1] > errs[2] and errs[2] * 65535 < 40, errs


def test_derive_by_hardware():
    d8, d16, d24, d64 = (hw.derive(fake(g)) for g in (8, 16, 24, 64))
    assert d8["band_px"] <= d16["band_px"] <= d24["band_px"] <= d64["band_px"]
    assert d8["pipeline"] == 1 and d24["pipeline"] == 3
    assert d8["budget_bytes"] < hw.derive(fake(8), "balanced")["budget_bytes"]  # 8GB 自动降档保护
    assert all(d["backend"] == "metal" for d in (d8, d16, d24, d64))
    cpu = hw.derive(fake(16, metal=False, p=4))
    assert cpu["backend"] == "cpu" and cpu["cpu_workers"] == 3
    assert hw.derive(fake(24), "save_memory")["band_px"] < d24["band_px"] or d24["band_px"] == 1 << 18
    assert hw.derive(fake(24), "save_memory")["pipeline"] <= 2


def test_override():
    d = hw.derive(fake(24), "auto", {"backend": "cpu", "band_px": 300000, "pipeline": 1, "junk": 5})
    assert d["backend"] == "cpu" and d["band_px"] == 300000 and d["pipeline"] == 1
    # 没有 Metal 时不能强制 metal
    assert hw.derive(fake(16, metal=False), "auto", {"backend": "metal"})["backend"] == "cpu"


def test_config_cache():
    cfg = hw.config(refresh=True)
    assert cfg["fingerprint"] and "detected" in cfg and hw.cache_path().is_file()
    cfg2 = hw.set_profile("save_memory", {"pipeline": 1})
    assert cfg2["profile"] == "save_memory" and cfg2["derived"]["pipeline"] == 1
    assert hw.load()["profile"] == "save_memory"
    hw.set_profile("auto", {})


# ───────────────────────── 真实 spektrafilm + MLX ─────────────────────────

def scene(H, W):
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.stack([0.18 * (1 + np.sin(xx / 37.) * 0.8) * (1 + 0.5 * np.cos(yy / 53.)),
                    0.18 * (1 + np.cos(xx / 71. + yy / 29.) * 0.7), 0.18 * (1.2 + np.sin(yy / 41.))], -1)
    img[H // 3:H // 3 + 30, W // 3:W // 3 + 30] = 8.0
    img[:, :W // 8] *= np.array([1.6, 0.3, 0.2])
    img[H - H // 8:, :] *= 0.02
    return img.astype(np.float32)


def params(settings, glare=False):
    from photo_cull_film import engine
    p = engine.build_params(settings)
    if not glare:
        p.print_render.glare.active = False
    return p


def test_ops_vs_reference():
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film.accel import mx_ops as O
    from spektrafilm.utils.fast_gaussian_filter import fast_gaussian_filter
    from spektrafilm.utils.fast_interp import fast_interp
    from spektrafilm.utils.fast_interp_lut import apply_lut_cubic_2d
    from spektrafilm.utils.gamut_compression import OutputGamutCompressSpec, compress_rgb
    rng = np.random.default_rng(0)
    img = rng.random((200, 260, 3)) * 2
    img[60:80, 60:90] = 30
    P = O.f32(np.moveaxis(img, -1, 0))
    for s in (0.65, 2.2, 3.0, 17.6, 54.0):
        r = fast_gaussian_filter(img, s)
        g = np.moveaxis(mx.to_numpy(O.gauss3(P, s)), 0, -1)
        assert np.abs(g - r).max() / np.abs(r).max() < 2e-5, s
    le = np.linspace(-3, 3, 256)
    dc = np.cumsum(rng.random((256, 3)), 0) / 100
    x = rng.random((40, 50, 3)) * 8 - 4
    r = fast_interp(np.ascontiguousarray(x), le, dc)
    g = np.moveaxis(mx.to_numpy(O.UniformAxis(le, dc)(O.f32(np.moveaxis(x, -1, 0)))), 0, -1)
    assert np.abs(g - r).max() < 1e-5
    xa = np.cumsum(rng.random(256) - 0.1) / 50
    ys = rng.random((256, 3))
    q = rng.random((40, 50)) * 6 - 0.5
    r = fast_interp(np.repeat(q[..., None], 3, -1), xa, ys)
    g = np.stack([mx.to_numpy(o) for o in O.SearchAxis(xa, ys)(O.f32(q))], -1)
    assert np.abs(g - r).max() < 1e-4
    lut = rng.random((64, 64, 3))
    tc = rng.random((40, 50, 2)) * 1.2 - 0.1
    r = apply_lut_cubic_2d(lut, tc)
    g = np.stack([mx.to_numpy(o) for o in O.CubicLut2D(lut)(O.f32(tc[..., 0]), O.f32(tc[..., 1]))], -1)
    assert np.abs(g - r).max() < 1e-5
    spec = OutputGamutCompressSpec()
    rgb = rng.random((3, 50000)) * 1.2
    r = compress_rgb(rgb.T.reshape(-1, 1, 3), spec, output_color_space="sRGB").reshape(-1, 3).T
    cc = O.Cam16UcsCompressor(spec, "sRGB")
    assert np.abs(cc.run(np, rgb) - r).max() < 1e-10          # 公式本身（float64）和原版一致
    assert np.abs(mx.to_numpy(cc(O.f32(rgb))) - r).max() < 3e-5


def test_gpu_vs_reference():
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    from spektrafilm.runtime.process import Simulator
    img = scene(300, 450)
    for settings in (dict(grain=False), dict(grain=False, film="fujifilm_velvia_100"),
                     dict(grain=False, film="kodak_vision3_500t", paper="kodak_2383", y_shift=8, m_shift=-5, preflash=0.05),
                     dict(grain=False, auto_exposure=False, exposure_ev=-2, format="4x5", sharpen=False)):
        p = params(settings)
        ref = np.clip(Simulator(copy.deepcopy(p)).process(img.astype(np.float64)), 0, 1)
        g = GpuSimulator(copy.deepcopy(p))
        out = np.clip(g.process(img), 0, 1)
        assert not g.fallbacks, g.fallbacks
        e = np.abs(out - ref) * 65535
        same8 = np.mean((ref * 255 + 0.5).astype(np.uint8) == (out * 255 + 0.5).astype(np.uint8))
        d8 = np.abs((ref * 255 + 0.5).astype(int) - (out * 255 + 0.5).astype(int)).max()
        print(f"    {settings}: 16 位 p99 {np.percentile(e, 99):.2f} 最大 {e.max():.2f}；8 位相同 {same8 * 100:.2f}%")
        assert np.percentile(e, 99) <= 6 and e.max() <= 20 and same8 >= 0.995 and d8 <= 1, settings


def test_fast_lut_vs_exact():
    """体育纪实档的极速近似 vs 精确 GPU 管线（颗粒照常、眩光开关各一次）：打印误差，误差上限待 Mac 实测后收紧。
    放大机柔光镜开着时不用查找表（结果和精确算法逐位相同）。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(300, 450)
    for settings, glare in ((dict(grain=False), False), (dict(grain=False), True),
                            (dict(grain=False, film="kodak_vision3_500t", paper="kodak_2383"), False),
                            (dict(grain=False, film="fujifilm_provia_100f"), False), (dict(), False)):
        p = params(settings, glare=glare)
        exact = np.clip(GpuSimulator(copy.deepcopy(p)).process(img), 0, 1)
        g = GpuSimulator(copy.deepcopy(p), fast_lut=True)
        fast = np.clip(g.process(img), 0, 1)
        assert "fast_lut.apply" in g.timings, g.timings
        e = np.abs(fast - exact) * 65535
        same8 = np.mean((exact * 255 + 0.5).astype(np.uint8) == (fast * 255 + 0.5).astype(np.uint8))
        d8 = np.abs((exact * 255 + 0.5).astype(int) - (fast * 255 + 0.5).astype(int)).max()
        print(f"    极速近似 {settings} 眩光{'开' if glare else '关'}：16 位 p99 {np.percentile(e, 99):.1f} 最大 {e.max():.1f}；"
              f"8 位相同 {same8 * 100:.2f}%，最大差 {d8} 级；建表 {g.timings['fast_lut.build'] * 1000:.0f} ms")
        assert np.percentile(e, 99) <= 256 and d8 <= 4, settings       # 宽松上限：8 位 p99 ≤ 1 级
        g2 = GpuSimulator(copy.deepcopy(p), band_px=1 << 16, fast_lut=True)
        assert np.array_equal(np.clip(g2.process(img), 0, 1), fast)   # 分块大小不影响结果
    p = params(dict(grain=False, diffusion="enlarger", diff_strength=1.0))
    exact = GpuSimulator(copy.deepcopy(p)).process(img)
    g = GpuSimulator(copy.deepcopy(p), fast_lut=True)
    assert np.array_equal(g.process(img), exact) and "fast_lut.apply" not in g.timings


def test_band_invariance_and_determinism():
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(260, 400)
    p = params({}, glare=True)                           # 颗粒、眩光都开
    outs = [GpuSimulator(copy.deepcopy(p), band_px=bp).process(img) for bp in (1 << 16, 1 << 18, 1 << 24)]
    assert all(np.array_equal(outs[0], o) for o in outs[1:])
    assert np.array_equal(outs[0], GpuSimulator(copy.deepcopy(p), band_px=1 << 16).process(img))


def test_grain_statistics():
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    from spektrafilm.runtime.process import Simulator
    H, W = 500, 900
    levels = [0.045, 0.18, 0.5, 1.5]
    img = np.zeros((H, W, 3), np.float32)
    pw = W // len(levels)
    for i, lv in enumerate(levels):
        img[:, i * pw:(i + 1) * pw] = lv
    p = params(dict(auto_exposure=False))
    ref = Simulator(copy.deepcopy(p)).process(img.astype(np.float64))
    out = GpuSimulator(copy.deepcopy(p)).process(img)
    for i in range(len(levels)):
        sl = (slice(40, H - 40), slice(i * pw + 40, (i + 1) * pw - 40))
        for c in range(3):
            a, b = ref[sl][..., c], out[sl][..., c]
            assert abs(a.mean() - b.mean()) < 5e-4, (i, c, a.mean(), b.mean())
            assert abs(a.std() / b.std() - 1) < 0.05, (i, c, a.std(), b.std())


def test_cpu_tiled_identical():
    if not REAL:
        return "skip"
    from photo_cull_film.accel.cpu_tiled import CpuTiledPipeline
    from spektrafilm.runtime.process import Simulator
    img = scene(400, 600).astype(np.float64)
    p = params({})                                       # 颗粒开（主进程按原版顺序生成），眩光关
    ref = Simulator(copy.deepcopy(p)).process(img)
    out = CpuTiledPipeline(copy.deepcopy(p), {"cpu_workers": 2, "cpu_band_px": 60000}).process(img)
    assert np.array_equal(ref, out)


def test_preview_staged_equals_full():
    """预览只改相纸/放大机/扫描时复用负片结果：负片结果不受这些设置影响，分段算 = 整条算（逐位）。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(200, 300)
    base = dict(exposure_ev=0.7)
    for prev in (True, False):
        a = GpuSimulator(engine.build_params(base, preview=prev))
        cmy = a.process_film(img)
        for ch in (dict(paper="kodak_2383"), dict(y_shift=10, m_shift=-7, print_exposure=1.4, preflash=0.06, sharpen=False)):
            assert engine.film_key(dict(base, **ch)) == engine.film_key(base)
            b = GpuSimulator(engine.build_params(dict(base, **ch), preview=prev))
            assert np.array_equal(mx.to_numpy(b.process_film(img)), mx.to_numpy(cmy))
            assert np.array_equal(b.process(img), b.process_from_film(cmy, img.shape[:2]))
    assert engine.film_key(dict(base, film="kodak_gold_200")) != engine.film_key(base)


def test_load_raw_matches_original():
    """新的 RAW 读取（float32 矩阵做 ACES→ProPhoto）和 spektrafilm 原函数一致（用模拟的 rawpy 对象）。"""
    if not REAL:
        return "skip"
    import rawpy
    from photo_cull_film import engine
    from spektrafilm.utils import raw_file_processor as rfp
    data = (np.random.default_rng(0).random((120, 180, 3)) ** 2 * 60000).astype(np.uint16)

    class FakeRaw:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def postprocess(self, **kw):
            return data[::2, ::2] if kw.get("half_size") else data
    saved = rawpy.imread
    rawpy.imread = rfp.rawpy.imread = lambda p: FakeRaw()
    try:
        for wb in ("as_shot", "daylight", "tungsten"):
            ref = rfp.load_and_process_raw_file("x.raf", white_balance=wb, output_colorspace="ProPhoto RGB", output_cctf_encoding=False)
            mine = engine.load_raw("x.raf", wb)
            assert mine.dtype == np.float32 and np.abs(mine - ref).max() / np.abs(ref).max() < 1e-6, wb
        assert engine.load_raw("x.raf", "as_shot", half_size=True).shape == (60, 90, 3)
    finally:
        rawpy.imread = rfp.rawpy.imread = saved


def test_tiers_and_decode_modes():
    from photo_cull_film import engine
    assert engine.normalize({})["tier"] == "street" and len(engine.TIERS) == 5
    assert engine.normalize({"tier": "nope"})["tier"] == "street"
    assert engine.decode_mode({"tier": "sport"}) == "fast" and engine.decode_mode({"tier": "landscape"}) == "fine"
    assert engine.decode_mode({"tier": "landscape", "raw_decode": "apple"}) == "apple"


def test_fast_decode_only_for_xtrans():
    if not REAL:
        return "skip"
    import rawpy
    from photo_cull_film import engine
    from spektrafilm.utils import raw_file_processor as rfp
    data = (np.random.default_rng(0).random((60, 90, 3)) * 60000).astype(np.uint16)
    seen = []

    class FakeRaw:
        def __init__(self, pattern):
            self.raw_pattern = pattern

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def postprocess(self, **kw):
            seen.append(kw.get("demosaic_algorithm"))
            return data
    saved = rawpy.imread
    try:
        for pattern, want in ((np.zeros((6, 6)), rawpy.DemosaicAlgorithm.PPG), (np.zeros((2, 2)), None)):
            rawpy.imread = rfp.rawpy.imread = lambda p, pat=pattern: FakeRaw(pat)
            seen.clear()
            engine.load_raw("x.raf", decode="fast")
            assert seen == [want], (pattern.shape, seen)
            seen.clear()
            engine.load_raw("x.raf", decode="fine")
            assert seen == [None]
    finally:
        rawpy.imread = rfp.rawpy.imread = saved


def test_darkroom_export_is_reference():
    if not REAL:
        return "skip"
    from photo_cull_film import engine
    from spektrafilm.runtime.process import Simulator
    img = scene(240, 360)
    s = engine.normalize({"tier": "darkroom", "grain": False})
    orig = engine.build_params

    def no_glare(*a, **k):                       # 眩光是原版里未设种子的随机项，关掉才能逐位比较
        p = orig(*a, **k)
        p.print_render.glare.active = False
        return p
    engine.build_params = no_glare
    try:
        r = engine.Renderer()
        out = r.render(img, s, preview=False)
        assert r.backend == "cpu"
        ref = np.clip(Simulator(no_glare(s)).process(img.astype(np.float64)), 0, 1).astype(np.float32)
        assert np.array_equal(out, ref)
    finally:
        engine.build_params = orig


def test_color_temp_direction():
    """色温／色调（engine.color_filter_shift）的方向：色温为正 → 成片 R−B 变大（更暖），色调为正 → 绿比红蓝少（偏品红）；
    每 20 mired 的变化量大致相同。顺便打印直接加黄／品红滤色时成片往哪边偏（核对界面说明）。"""
    if not REAL:
        return "skip"
    from photo_cull_film import engine
    img = scene(160, 240)
    r = engine.Renderer()

    def look(**kw):
        out = r.render(img, {"grain": False, "film": "kodak_portra_400", "paper": "kodak_portra_endura", **kw}, preview=True)
        m = out[40:120, 60:200].reshape(-1, 3).mean(0)
        return float(m[0] - m[2]), float(m[1] - (m[0] + m[2]) / 2)

    warm = [look(cct_shift=float(v))[0] for v in (-80, -40, 0, 40, 80)]
    tint = [look(tint_shift=float(v))[1] for v in (-20, 0, 20)]
    y_rb, m_g = look(y_shift=10.0)[0] - warm[2], look(m_shift=10.0)[1] - tint[1]
    print(f"    色温 −80／−40／0／+40／+80 mired：R−B {' '.join(f'{x:+.4f}' for x in warm)}")
    print(f"    色调 −20／0／+20：G−(R+B)/2 {' '.join(f'{x:+.4f}' for x in tint)}")
    print(f"    直接加黄滤色 +10：R−B 变化 {y_rb:+.4f}（负 = 偏蓝）；加品红滤色 +10：G 变化 {m_g:+.4f}（正 = 偏绿）")
    assert all(b > a for a, b in zip(warm, warm[1:])), warm          # 越暖 R−B 越大
    assert tint[0] > tint[1] > tint[2], tint                          # 越品红，绿越少
    steps = np.diff(warm)
    assert steps.max() < 3 * steps.min(), steps                        # 各档变化量不至于差太多


def test_tier_error_bounds():
    """每个档位导出对 spektrafilm 原版的误差上限（关颗粒、关眩光，用同一张合成图）：
    效率模式四档（GPU）结果逐位相同，16 位 p99 ≤ 6 级、8 位相同 ≥ 99.5%；暗房深处理 = 原版；
    体育纪实档开极速近似时另算（8 位 p99 ≤ 1 级）。数字会打印出来，记进测试清单。"""
    if not (REAL and HAVE_MLX):
        return "skip"
    from photo_cull_film import engine
    from spektrafilm.runtime.process import Simulator
    img = scene(240, 360)
    orig = engine.build_params

    def no_glare(*a, **k):
        p = orig(*a, **k)
        p.print_render.glare.active = False
        return p
    engine.build_params = no_glare
    try:
        base = engine.normalize({"grain": False})
        ref = np.clip(Simulator(no_glare(base)).process(img.astype(np.float64)), 0, 1)
        outs = {}
        for tier in engine.TIERS:
            for fast in ((False, True) if tier == "sport" else (False,)):
                s = engine.normalize({**base, "tier": tier, "fast_lut": fast})
                r = engine.Renderer()
                out = np.clip(r.render(img, s, preview=False), 0, 1)
                e = np.abs(out - ref) * 65535
                e8 = np.abs((ref * 255 + .5).astype(int) - (out * 255 + .5).astype(int))
                p99, same8 = float(np.percentile(e, 99)), float(np.mean(e8 == 0))
                print(f"    {engine.TIERS[tier]['label']}{'＋极速近似' if fast else ''}（{r.backend}）："
                      f"16 位 p99 {p99:.2f} 最大 {e.max():.2f}；8 位相同 {same8 * 100:.2f}%、最大差 {e8.max()} 级")
                if tier == "darkroom":
                    assert r.backend == "cpu" and np.array_equal(out, ref.astype(out.dtype)), tier
                elif fast:
                    assert np.percentile(e8, 99) <= 1 and e8.max() <= 4, tier
                else:
                    assert p99 <= 6 and same8 >= 0.995 and e8.max() <= 1, tier
                    outs[tier] = out
        first = next(iter(outs.values()))
        assert all(np.array_equal(o, first) for o in outs.values()), "效率模式各档（不开极速近似）应逐位相同"
    finally:
        engine.build_params = orig


def test_grain_stage_split():
    """颗粒拆成单独一步：不含颗粒的负片 + 加颗粒 = 整条（逐位），两种颗粒模型都一样。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(200, 300)
    for model in ("emulsion", "classic"):
        g = GpuSimulator(engine.build_params({}), grain_model=model)
        whole = mx.to_numpy(g.process_film(img))
        split = mx.to_numpy(g.apply_grain_stage(g.process_film_clean(img), img.shape[:2]))
        assert np.array_equal(whole, split), model


def test_emulsion_grain_coherent():
    """曝光略变时颗粒结构稳定（两种模型都用按坐标固定的随机数，残差高度相关）；
    乳剂固定另外保证粒子数随 λ 严格单调（经典随机约 2% 的样本不单调）。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel import kernels
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = np.full((160, 240, 3), 0.18, np.float32)
    corr = {}
    for model in ("emulsion", "classic"):
        res = []
        for ev in (0.0, 0.15):
            g = GpuSimulator(engine.build_params(dict(auto_exposure=False, exposure_ev=ev)), grain_model=model)
            clean = g.process_film_clean(img)
            res.append(mx.to_numpy(g.apply_grain_stage(clean, img.shape[:2])) - mx.to_numpy(clean))
        corr[model] = float(np.corrcoef(res[0][1].ravel(), res[1][1].ravel())[0, 1])
    assert corr["emulsion"] > 0.8 and corr["classic"] > 0.8, corr
    lam = np.linspace(0, 60, 241).astype(np.float32)
    prev = None
    for L in lam:                                   # 粒子数随 λ 只增不减
        c = kernels.poisson_numba(np.full((1, 20000), L, np.float32), 3, (0, 0, None), "emulsion")
        assert prev is None or (c >= prev).all()
        prev = c
    viol, prev = 0, None
    for L in lam:                                   # 对照：经典随机不保证单调
        c = kernels.poisson_numba(np.full((1, 20000), L, np.float32), 3, (0, 0, None), "classic")
        viol += 0 if prev is None else int((c < prev).sum())
        prev = c
    assert viol > 0
    lam2 = (np.random.default_rng(0).random((120, 160)) * 40).astype(np.float32)   # 局部 = 整图同一块
    full = kernels.poisson_numba(lam2, 9, (0, 0, None))
    assert np.array_equal(kernels.poisson_numba(lam2[30:90, 20:150], 9, (30, 20, 160)), full[30:90, 20:150])


def test_region_equals_crop():
    """放大查看的局部渲染 = 整图渲染后裁出同一块（颗粒、眩光都开）。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(400, 600)
    g = GpuSimulator(engine.build_params({}))
    full = np.clip(g.process(img), 0, 1)
    for (y0, y1, x0, x1) in ((150, 260, 200, 380), (0, 90, 0, 120), (310, 400, 480, 600)):
        reg = np.clip(g.process_region(img, y0, y1, x0, x1), 0, 1)
        e = np.abs(reg - full[y0:y1, x0:x1]) * 65535
        assert reg.shape == (y1 - y0, x1 - x0, 3) and e.max() < 1.0 and np.mean(e == 0) > 0.99, (y0, x0, e.max())


def test_region_from_clean_equals_crop():
    """放大查看 v0.3：缓存整张不含颗粒的负片，视口只算 颗粒 → 印放 → 扫描，结果 = 整图渲染后裁出同一块。
    Viewer 改后半段（相纸曝光）时复用负片，改前半段（曝光补偿）时重算。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator
    img = scene(400, 600)
    for st in ({}, {"film": "fujifilm_velvia_100"}):
        g = GpuSimulator(engine.build_params(st))
        full = np.clip(g.process(img), 0, 1)
        clean = g.process_film_clean(img)
        assert g.region_halo_back(400, 600) < 64
        for (y0, y1, x0, x1) in ((150, 260, 200, 380), (0, 90, 0, 120), (310, 400, 480, 600)):
            reg = np.clip(g.process_region_from_clean(clean, y0, y1, x0, x1), 0, 1)
            e = np.abs(reg - full[y0:y1, x0:x1]) * 65535
            assert reg.shape == (y1 - y0, x1 - x0, 3) and e.max() < 1.0 and np.mean(e == 0) > 0.99, (st, y0, x0, e.max())
    if not engine.is_gpu_backend(engine.backend_choice()):
        return
    v = engine.Viewer()
    v._src = (v._src_key("x.arw", {}), img)                 # 跳过读文件
    v.source = lambda path, s: v._src[1]
    for st, want in (({}, ""), ({"print_exposure": 1.4}, "clean"), ({"exposure_ev": 0.5}, "")):
        ns = engine.normalize(st)
        reg = v.render("x.arw", st, 100, 220, 150, 330)
        full = np.clip(GpuSimulator(engine.build_params(st),
                                    grain_chroma=ns["grain_chroma"] if ns["grain"] else 1.0,
                                    luma_sharpen=bool(ns["grain"] and ns["grain_chroma"] < 0.999)).process(img), 0, 1)[100:220, 150:330]
        assert v.last["reused"] == want, (st, v.last)
        assert np.abs(reg - full).max() * 65535 < 1.0, st


def _tmp_cache(**kw):
    from photo_cull_film import diskcache
    d = Path(tempfile.mkdtemp(prefix="film-cache-"))
    diskcache.SETTINGS_FILE = d / "cache.json"           # 不碰用户真正的设置
    diskcache.RESERVE_BYTES = 0                           # 测试机硬盘可能很小
    return diskcache, diskcache.DiskCache(root=d / "c", **kw)


def test_diskcache_basics():
    """磁盘缓冲区：读写逐位相同、内存映射、按最近使用清理、坏文件当作没有、推荐上限、键随文件变化。"""
    diskcache, dc = _tmp_cache(limit_bytes=2 * 1024 * 1024)
    rng = np.random.default_rng(3)
    arrs = {f"clean-{i}": rng.random((3, 200, 300), dtype=np.float32) for i in range(4)}   # 每个约 0.7 MB
    for k, a in arrs.items():
        assert dc.put(k, a)
        b = dc.get(k)
        assert isinstance(b, np.memmap) and np.array_equal(np.asarray(b), a)
        del b
        import time as _t
        _t.sleep(0.02)
    assert dc.used_bytes() <= dc.limit
    assert dc.get("clean-0") is None and dc.get("clean-3") is not None      # 最久没用的先删
    assert not dc.put("big", np.zeros((1024, 1024), np.float32) )            # 4 MB > 上限：不写
    (dc.root / "clean-9.npy").write_bytes(b"not a npy")
    assert dc.get("clean-9") is None and not (dc.root / "clean-9.npy").exists()
    off = diskcache.DiskCache(root=dc.root, limit_bytes=dc.limit, mode="memory")
    assert off.get("clean-3") is None and not off.put("x", arrs["clean-1"])
    st = dc.stats()
    assert st["files"] >= 1 and "clean" in st["by_kind_gb"]
    dc.clear()
    assert dc.used_bytes() == 0
    GB = 1 << 30
    assert diskcache.recommend(494 * GB, 300 * GB)["recommended_gb"] == 16          # 512 GB 机器
    assert diskcache.recommend(494 * GB, 6 * GB)["recommended_gb"] == 4             # 空间紧张（测试里留空 = 0）
    assert diskcache.recommend(1900 * GB, 1500 * GB)["recommended_gb"] == 48
    f = TMP / "fake.raf"
    f.write_bytes(b"x" * 10)
    k1 = diskcache.make_key("source", diskcache.file_identity(str(f)), "as_shot")
    os.utime(f, (1, 1))
    k2 = diskcache.make_key("source", diskcache.file_identity(str(f)), "as_shot")
    assert k1 != k2 and k1.startswith("source-")
    c = diskcache.configure(root=str(dc.root), limit_gb=8, mode="auto")
    assert c["limit_gb"] == 8 and Path(c["root"]) == dc.root
    sp = diskcache.speed_test(dc.root, size_mb=16)
    assert sp["read_gbps"] > 0 and sp["write_gbps"] > 0


def test_viewer_disk_cache():
    """放大查看 + 磁盘缓冲区：第一次算负片并写盘；换一个 Viewer（相当于重启程序）读回负片，视口结果逐位相同；
    仅用内存模式不写盘。"""
    if not HAVE_MLX:
        return "skip"
    from photo_cull_film import engine
    if not engine.is_gpu_backend(engine.backend_choice()):
        return "skip"
    diskcache, dc = _tmp_cache(limit_bytes=1 << 30)
    diskcache._CACHE = dc
    img = scene(300, 450)

    def viewer():
        v = engine.Viewer()
        v._src = (v._src_key("x.raf", {}), img)
        v.source = lambda path, s: v._src[1]
        v._disk_parts = lambda path, s: [["x.raf", 123, 456], "as_shot", False, "fine"]
        return v
    try:
        v1 = viewer()
        a = v1.render("x.raf", {}, 50, 170, 60, 260)
        assert v1.last["reused"] == ""
        v1.wait_writes()
        assert dc.stats()["by_kind_gb"].get("clean") is not None
        v2 = viewer()
        b = v2.render("x.raf", {"print_exposure": 1.2}, 50, 170, 60, 260)
        assert v2.last["reused"] == "disk", v2.last
        ref = viewer()
        diskcache._CACHE = diskcache.DiskCache(root=dc.root, limit_bytes=1 << 30, mode="memory")
        c = ref.render("x.raf", {"print_exposure": 1.2}, 50, 170, 60, 260)
        assert ref.last["reused"] == ""                     # 仅用内存：不读盘
        assert np.array_equal(b, c)                         # 读回的负片 = 重新算的负片（逐位）
        b2 = v2.render("x.raf", {"print_exposure": 1.2}, 0, 300, 0, 450)
        assert np.array_equal(b2[50:170, 60:260], b)
        assert a.shape == b.shape
    finally:
        diskcache._CACHE = None


def test_metal_kernels():
    if not HAVE_GPU_KERNEL:
        return "skip"
    from photo_cull_film.accel import kernels, mx_ops as O
    rng = np.random.default_rng(1)
    x = (rng.random((700, 500)) + np.linspace(0, 2, 500)[None]).astype(np.float32)
    for s in (3.0, 17.6, 82.0, 150.0):
        gpu_out = mx.to_numpy(O._iir_cols_metal(mx.array(x), s) if HAVE_METAL else kernels.iir_cols_cuda(mx.array(x), s))
        ref = kernels.iir_cols_numpy(x, s)                 # 同一模态算法（numpy，float32）
        assert np.abs(gpu_out - ref).max() / np.abs(ref).max() < 1e-5, s
    lam = np.concatenate([rng.random(200000) * 9.9, 10 + rng.random(200000) * 300]).astype(np.float32)
    for model in ("classic", "emulsion"):
        g = mx.to_numpy(O.poisson(mx.array(lam), 12345, (0, 0, None), model))
        c = kernels.poisson_numba(lam, 12345, (0, 0, None), model)
        assert np.mean(g == c) > 0.999, (model, np.mean(g == c))
    # 分布检验：λ = 3.7 和 120 各 20 万个样本，均值、方差和泊松一致
    for L in (3.7, 120.0):
        for model in ("classic", "emulsion"):
            s = mx.to_numpy(O.poisson(mx.full((200000,), L, dtype=mx.float32), 7, (0, 0, None), model))
            assert abs(s.mean() - L) < 4 * np.sqrt(L / 200000) and abs(s.var() / L - 1) < 0.02, (model, L, s.mean(), s.var())


def test_chroma_nr_edge_safe_and_luma_preserving():
    """Stage 1 RAW 去彩噪：消除暗部拜耳彩噪，同时 100% 保持亮度微细节、等亮度锐利色边零串色，Metal 与 NumPy 一致。"""
    from photo_cull_film.accel import chroma_nr
    rng = np.random.default_rng(7)
    # 1) 暗部彩噪 + 高频亮度棋盘纹理
    H, W = 128, 128
    yy, xx = np.mgrid[0:H, 0:W]
    luma_tex = 0.03 + 0.012 * (((xx // 2 + yy // 2) % 2) - 0.5)
    noisy = np.stack([luma_tex, luma_tex, luma_tex], axis=-1).astype(np.float32)
    c_noise = rng.normal(0.0, 0.008, (H, W, 3)).astype(np.float32)
    c_noise -= c_noise.mean(axis=-1, keepdims=True)         # 纯零亮度彩噪
    noisy += c_noise
    dn_np = chroma_nr._denoise_chroma_numpy(noisy, 0.6)
    dn = chroma_nr.denoise_chroma_linear(noisy, 0.6)
    if HAVE_GPU_KERNEL:
        assert float(np.max(np.abs(dn - dn_np))) < 1e-4
    # 色差显著下降，亮度纹理几乎无损
    c_before = float(np.std(noisy[..., 0] - noisy[..., 1]) + np.std(noisy[..., 2] - noisy[..., 1]))
    c_after = float(np.std(dn[..., 0] - dn[..., 1]) + np.std(dn[..., 2] - dn[..., 1]))
    assert c_after < c_before * 0.45, (c_before, c_after)
    y_before = 0.29 * noisy[..., 0] + 0.61 * noisy[..., 1] + 0.10 * noisy[..., 2]
    y_after = 0.29 * dn[..., 0] + 0.61 * dn[..., 1] + 0.10 * dn[..., 2]
    assert float(np.std(y_after) / np.std(y_before)) > 0.98
    # 2) 等亮度锐利红/绿边界零串色
    edge = np.zeros((96, 96, 3), dtype=np.float32)
    edge[:, :48] = [0.40, 0.06, 0.06]
    edge[:, 48:] = [0.06, 0.22, 0.06]
    edge_dn = chroma_nr.denoise_chroma_linear(edge, 0.8)
    assert float(np.max(np.abs(edge_dn - edge))) < 1e-3, float(np.max(np.abs(edge_dn - edge)))


def test_achromatic_grain_and_luma_sharpen():
    """Stage 2+3 负片残差域纯银盐颗粒 + 亮度锐化：中灰彩噪下降 >85%、锐利色边零串色、放大局部零接缝、暗房档同样生效。"""
    if not (REAL and HAVE_MLX):
        return "skip"
    from scipy.ndimage import uniform_filter
    from photo_cull_film import engine
    from photo_cull_film.accel.gpu_sim import GpuSimulator

    def hf_lc(rgb):
        x = np.clip(rgb, 0, 1).astype(np.float32) * 255.0
        Y = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        Cb, Cr = x[..., 2] - Y, x[..., 0] - Y
        hf = lambda a: float(np.std(a - uniform_filter(a, size=7)))
        return hf(Y), float(np.hypot(hf(Cb), hf(Cr)))

    # 1) 中灰平场：对比 grain_chroma=1.0（原版）vs 0.0（纯银盐）
    mid = np.full((240, 240, 3), 0.18, np.float32)
    p = engine.build_params({"film": "kodak_vision3_250d", "paper": "fujifilm_crystal_archive_typeii",
                             "auto_exposure": False, "grain": True, "sharpen": True})
    p.print_render.glare.active = False
    g_old = GpuSimulator(p, grain_chroma=1.0, luma_sharpen=False)
    g_new = GpuSimulator(p, grain_chroma=0.0, luma_sharpen=True)
    l_old, c_old = hf_lc(g_old.process(mid))
    l_new, c_new = hf_lc(g_new.process(mid))
    assert c_new < c_old * 0.15 and l_new > l_old * 0.75, ((l_old, c_old), (l_new, c_new))

    # 2) 锐利色边零串色 + 局部渲染（grain_chroma=0.0 & 0.25 物理染料云）与整图裁切完全一致
    img = scene(240, 360)
    for gc in (0.0, 0.25):
        g = GpuSimulator(p, grain_chroma=gc, luma_sharpen=True)
        full = np.clip(g.process(img), 0, 1)
        clean = g.process_film_clean(img)
        reg = np.clip(g.process_region_from_clean(clean, 60, 180, 90, 270), 0, 1)
        e = np.abs(reg - full[60:180, 90:270]) * 65535
        assert e.max() < 2.0 and np.mean(e < 1.0) > 0.99, (gc, e.max())

    # 3) 暗房深处理档（CPU float64）同样支持纯银盐颗粒（grain_chroma=0.0）
    r = engine.Renderer()
    out_dr = r.render(mid, {"tier": "darkroom", "film": "kodak_vision3_250d",
                            "paper": "fujifilm_crystal_archive_typeii", "auto_exposure": False,
                            "grain": True, "grain_chroma": 0.0, "sharpen": True}, preview=False)
    assert r.backend == "cpu"
    l_dr, c_dr = hf_lc(out_dr)
    assert c_dr < c_old * 0.25 and l_dr > 0.3, (l_dr, c_dr, c_old)


def test_apple_raw_allows_lens_correction():
    """修复：Apple RAW 解码在开启镜头校正时不再静默跳过，且将 raw_chroma_nr 传给 CIRAWFilter。"""
    if not REAL:
        return "skip"
    from photo_cull_film import engine
    from photo_cull_film.accel import apple_raw
    called = {}
    orig_dec = apple_raw.decode_prophoto
    orig_lc = engine._fast_lens_correction
    orig_meta = engine._cached_exif_meta
    try:
        def fake_dec(path, align_to_libraw=True, chroma_nr=0.0):
            called["chroma_nr"] = chroma_nr
            return np.full((16, 16, 3), 0.18, np.float32)

        def fake_lc(rfp, rgb, meta):
            called["lens"] = True
            return rgb * np.float32(1.0)

        apple_raw.decode_prophoto = fake_dec
        engine._fast_lens_correction = fake_lc
        engine._cached_exif_meta = lambda rfp, p: None
        out = engine.load_raw("fake.arw", wb="as_shot", lens_correction=True, half_size=False,
                              decode="apple", raw_chroma_nr=0.65)
        assert out.shape == (16, 16, 3) and called.get("lens") is True
        assert abs(called.get("chroma_nr", -1) - 0.65) < 1e-6, called
    finally:
        apple_raw.decode_prophoto = orig_dec
        engine._fast_lens_correction = orig_lc
        engine._cached_exif_meta = orig_meta


def main():
    ok = bad = skip = 0
    for name, fn in [(k, v) for k, v in globals().items() if k.startswith("test_") and callable(v)]:
        try:
            r = fn()
            if r == "skip":
                skip += 1
                print(f"  - {name}（跳过）")
            else:
                ok += 1
                print(f"  ✓ {name}")
        except Exception:                                # noqa: BLE001
            bad += 1
            print(f"  ✗ {name}")
            traceback.print_exc()
    print(f"{ok}/{ok + bad} 通过" + (f"，{skip} 项跳过（需要 --real{'、Metal' if REAL else ''}）" if skip else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
