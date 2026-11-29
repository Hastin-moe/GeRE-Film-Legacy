#!/usr/bin/env python3
# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""性能和精度测试：结果打印出来，同时写进 bench-results/（报告 .md 和原始数据 .json）。

    .venv/bin/python tools/bench.py                    # 合成 60MP 图（9504×6336）
    .venv/bin/python tools/bench.py --photo X.ARW      # 再加一张真实照片：读取 → 模拟 → 保存 的完整导出
    .venv/bin/python tools/bench.py --quick            # 只用 24MP，几分钟内结束
    .venv/bin/python tools/bench.py --ref              # 另外让原版（CPU）也跑一次全尺寸（很慢，内存不够会大量用交换空间）

内容：
  ① 本机硬件、推导出的运行参数、首次校准
  ② 测试套件（含 Metal 内核 vs CPU 同算法逐项比对、GPU 管线 vs 原版精度）
  ③ GPU 全尺寸速度：逐阶段计时、内存峰值；三个档位各跑一次（输出必须逐位相同）
  ④ 原版速度：默认在约 2.2MP 上跑，按像素数折算到全尺寸（原版 60MP 需要几十 GB 内存）
  ⑤ 可选：真实照片的完整导出
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
OUT = ROOT / "bench-results"


def synth(H: int, W: int):
    import numpy as np
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    img = np.stack([0.18 * (1 + 0.8 * np.sin(xx / 97.0)) * (1 + 0.5 * np.cos(yy / 131.0)),
                    0.18 * (1 + 0.7 * np.cos(xx / 181.0 + yy / 73.0)), 0.18 * (1.2 + np.sin(yy / 103.0))], -1)
    img[H // 3:H // 3 + H // 40, W // 3:W // 3 + W // 40] = 8.0       # 高光（光晕）
    img[:, : W // 10] *= np.array([1.6, 0.3, 0.2], dtype=np.float32)  # 高饱和
    return img.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", default="")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--ref", action="store_true")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--size", default="", help="测试用：GPU 部分的图像尺寸，如 1200x800")
    a = ap.parse_args()
    import numpy as np
    from photo_cull_film import engine
    from photo_cull_film.accel import hw
    from photo_cull_film.version import VERSION

    OUT.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rep: dict = {"version": VERSION, "time": stamp, "args": vars(a)}
    lines = [f"# 胶片冲印 {VERSION} 性能测试　{time.strftime('%Y-%m-%d %H:%M')}", ""]

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    # ① 硬件
    cfg = hw.config(refresh=True)
    det, der = cfg["detected"], cfg["derived"]
    say("## ① 硬件与参数")
    say(f"- 芯片：{det.get('chip')}，内存 {det.get('mem_bytes', 0) / 2 ** 30:.0f} GB，性能核 {det.get('p_cores')} + 能效核 {det.get('e_cores')}，GPU {det.get('gpu_cores')} 核")
    say(f"- MLX {det.get('mlx') or '未安装'}；Metal {'可用' if det.get('metal') else '不可用'}；GPU 推荐工作集 {det.get('gpu_working_set', 0) / 2 ** 30:.1f} GB")
    say(f"- 推导：后端 {der['backend']}，预算 {der['budget_bytes'] / 2 ** 30:.1f} GB，分块 {der['band_px']} 像素，流水线 {der['pipeline']}，CPU 进程 {der['cpu_workers']}")
    rep["hw"] = {"detected": det, "derived": der}
    if not det.get("metal"):
        say("")
        say("**没有可用的 Metal（或没装 MLX）**。请先双击「安装环境.command」更新运行环境（0.2.0 新增 MLX），再运行本测试。")
    else:
        t = time.time()
        cal = hw.calibrate(force=True).get("calibrated", {})
        say(f"- 校准：{cal.get('gpu_mpx_per_s')} 百万像素/秒（4MP 合成图，{time.time() - t:.1f} 秒含编译）")
        rep["calibrated"] = cal

    # ② 测试套件
    if not a.no_tests:
        say("")
        say("## ② 测试套件（--real）")
        env = dict(os.environ)
        r = subprocess.run([sys.executable, str(ROOT / "tests" / "run.py"), "--real"], capture_output=True, text=True, env=env, cwd=str(ROOT))
        out = (r.stdout + ("\n" + r.stderr if r.returncode else "")).strip()
        lines.append("```")
        print(out)
        lines.append(out[-12000:])
        lines.append("```")
        rep["tests"] = {"returncode": r.returncode, "output": out[-20000:]}

    if det.get("metal"):
        import mlx.core as mx
        from photo_cull_film.accel.gpu_sim import GpuSimulator
        H, W = (4000, 6000) if a.quick else (6336, 9504)
        if a.size:
            W, H = (int(v) for v in a.size.lower().split("x"))
        say("")
        say(f"## ③ GPU 全尺寸：{W}×{H}（{W * H / 1e6:.0f} MP），默认设置（含颗粒、光晕、成色剂）")
        img = synth(H, W)
        params = engine.build_params({})
        res = {}
        ref_out = None
        for prof in ("balanced", "save_memory", "fastest"):
            d = hw.derive(det, prof, cfg.get("override"))
            sim = GpuSimulator(copy.deepcopy(params), band_px=d["band_px"])
            sim.process(img[:512, :512])                # 预热（编译内核）
            mx.reset_peak_memory()
            t = time.perf_counter()
            out = sim.process(img)
            dt = time.perf_counter() - t
            peak = mx.get_peak_memory()
            same = None if ref_out is None else bool(np.array_equal(out, ref_out))
            if ref_out is None:
                ref_out = out
            res[prof] = {"seconds": round(dt, 2), "peak_gb": round(peak / 2 ** 30, 2), "band_px": d["band_px"],
                         "timings": {k: round(v, 3) for k, v in sim.timings.items()}, "identical_to_balanced": same}
            say(f"- {hw.PROFILE_LABELS[prof]}：{dt:.1f} 秒，GPU 内存峰值 {peak / 2 ** 30:.1f} GB，分块 {d['band_px']}"
                + ("" if same is None else f"，输出与「平衡」{'逐位相同' if same else '**不同！**'}"))
            del out, sim
            mx.clear_cache()
        say("- 「平衡」档逐阶段：" + "，".join(f"{k} {v:.2f}s" for k, v in res["balanced"]["timings"].items()))
        rep["gpu"] = res

        # 运算融合（mx.compile）开、关对比：决定默认值用
        from photo_cull_film.accel import mx_ops
        d = hw.derive(det, "balanced", cfg.get("override"))
        comp = {}
        for on in (False, True):
            mx_ops.COMPILE = on
            mx_ops._FIR_FNS.clear()
            sim = GpuSimulator(copy.deepcopy(params), band_px=d["band_px"])
            t = time.perf_counter()
            sim.process(img[: H // 4, : W // 4])          # 第一次：含编译
            first = time.perf_counter() - t
            mx.reset_peak_memory()
            t = time.perf_counter()
            out = sim.process(img)
            dt = time.perf_counter() - t
            comp["on" if on else "off"] = {"seconds": round(dt, 2), "first_small_seconds": round(first, 2),
                                           "peak_gb": round(mx.get_peak_memory() / 2 ** 30, 2),
                                           "timings": {k: round(v, 3) for k, v in sim.timings.items()},
                                           "max_diff_lsb_vs_default": round(float(np.abs(out - ref_out).max()) * 65535, 2)}
            del out, sim
            mx.clear_cache()
        # 关掉颗粒再比一次：编译带来的差异应该只来自颗粒（舍入让个别像素多/少一个粒子）
        p_ng = engine.build_params({"grain": False})
        outs = {}
        for on in (False, True):
            mx_ops.COMPILE = on
            outs[on] = GpuSimulator(copy.deepcopy(p_ng), band_px=d["band_px"]).process(img)
        comp["no_grain_max_diff_lsb"] = round(float(np.abs(outs[True] - outs[False]).max()) * 65535, 2)
        comp["no_grain_identical_pct"] = round(float(np.mean(outs[True] == outs[False])) * 100, 4)
        del outs
        # 换一组设置（不同胶片）第一次运行：看编译是否要重来
        mx_ops.COMPILE = True
        t = time.perf_counter()
        GpuSimulator(engine.build_params({"film": "kodak_gold_200"}), band_px=d["band_px"]).process(img[: H // 4, : W // 4])
        comp["on_new_settings_first_small_seconds"] = round(time.perf_counter() - t, 2)
        mx_ops.COMPILE = False
        mx_ops._FIR_FNS.clear()
        say(f"- 关掉颗粒时，编译开/关：逐位相同 {comp['no_grain_identical_pct']}%，最大差 {comp['no_grain_max_diff_lsb']} 级；"
            f"换一种胶片后第一次（小图）{comp['on_new_settings_first_small_seconds']} 秒（看是否需要重新编译）")
        say(f"- 运算融合：关 {comp['off']['seconds']} 秒，开 {comp['on']['seconds']} 秒（开时首张小图含编译 {comp['on']['first_small_seconds']} 秒；"
            f"开 与默认输出最大差 {comp['on']['max_diff_lsb_vs_default']} 级，颗粒个别像素会因此不同）")
        say("  - 开：" + "，".join(f"{k} {v:.2f}s" for k, v in comp["on"]["timings"].items()))
        rep["compile"] = comp
        del ref_out

        # 体育纪实档「极速近似」：后半段逐像素部分用 3D 查找表（accel/fastlut.py）
        d = hw.derive(det, "balanced", cfg.get("override"))
        fl = {}
        for on in (False, True):
            sim = GpuSimulator(copy.deepcopy(params), band_px=d["band_px"], fast_lut=on)
            sim.process(img[:512, :512])
            t = time.perf_counter()
            out = sim.process(img)
            fl["on" if on else "off"] = {"seconds": round(time.perf_counter() - t, 2),
                                         "timings": {k: round(v, 3) for k, v in sim.timings.items()}}
            if not on:
                exact = out
            else:
                e = np.abs(np.clip(out, 0, 1) - np.clip(exact, 0, 1)) * 65535
                e8 = np.abs((np.clip(exact, 0, 1) * 255 + .5).astype(int) - (np.clip(out, 0, 1) * 255 + .5).astype(int))
                fl["diff16_p99"] = round(float(np.percentile(e, 99)), 1)
                fl["diff16_max"] = round(float(e.max()), 1)
                fl["same8_pct"] = round(float(np.mean(e8 == 0)) * 100, 2)
                fl["diff8_max"] = int(e8.max())
            del out, sim
            mx.clear_cache()
        del exact
        say(f"- 极速近似（体育纪实档）：精确 {fl['off']['seconds']} 秒 → 查找表 {fl['on']['seconds']} 秒；"
            f"误差 16 位 p99 {fl['diff16_p99']} 级、最大 {fl['diff16_max']} 级，8 位相同 {fl['same8_pct']}%、最大差 {fl['diff8_max']} 级")
        say("  - 查找表：" + "，".join(f"{k} {v:.2f}s" for k, v in fl["on"]["timings"].items()))
        rep["fast_lut"] = fl

        # 预览（长边 1600，预览模式）：完整渲染、只改相纸/放大机时的后半段
        say("")
        say("## ③b 预览（长边 1600）")
        pv = synth(1067, 1600)
        r = engine.Renderer()
        s0 = engine.normalize({})
        r.render(pv, s0, preview=True, src_token=1)          # 预热
        t = time.perf_counter(); r.render(pv, dict(s0, exposure_ev=0.3), preview=True, src_token=1); full_ms = (time.perf_counter() - t) * 1000
        t = time.perf_counter(); r.render(pv, dict(s0, exposure_ev=0.3, y_shift=6), preview=True, src_token=1); staged_ms = (time.perf_counter() - t) * 1000
        say(f"- 改拍摄参数（整条重算）：{full_ms:.0f} 毫秒；只改放大机滤色（复用负片结果）：{staged_ms:.0f} 毫秒（复用：{r.last_staged}）")
        t = time.perf_counter(); r.render(pv, dict(s0, exposure_ev=0.3, y_shift=6, grain_size=1.4), preview=True, preview_grain=True, src_token=1)
        r.render(pv, dict(s0, exposure_ev=0.3, y_shift=6, grain_size=1.2), preview=True, preview_grain=True, src_token=1)
        t = time.perf_counter(); r.render(pv, dict(s0, exposure_ev=0.3, y_shift=6, grain_size=1.6), preview=True, preview_grain=True, src_token=1)
        grain_ms = (time.perf_counter() - t) * 1000
        say(f"- 预览含颗粒、只改颗粒大小（复用不含颗粒的负片）：{grain_ms:.0f} 毫秒（复用：{r.last_staged}）")
        rep["preview"] = {"full_ms": round(full_ms), "staged_ms": round(staged_ms), "staged": r.last_staged, "grain_only_ms": round(grain_ms)}

        # 放大查看：60MP 里 2000×1250 的视口（100%）
        #   旧：process_region 每个视口带着整条管线的重叠边（光晕 + 眩光 + 扫描，2000 多像素）从头算
        #   新（engine.Viewer）：整张不含颗粒的负片算一次并缓存，视口只算 颗粒 → 印放 → 扫描，重叠边十来个像素
        sim = GpuSimulator(copy.deepcopy(params), band_px=d["band_px"])
        y0, x0 = H // 3, W // 3
        vh, vw = min(1250, H // 3), min(2000, W // 3)
        dy, dx = vh // 4, vw // 5
        t = time.perf_counter()
        reg = sim.process_region(img, y0, y0 + vh, x0, x0 + vw)
        reg_s = time.perf_counter() - t
        old_halo = sim.region_halo(H, W)
        say(f"- 放大查看（100%，视口 {vw}×{vh}）")
        say(f"- 放大查看·旧方式（每个视口从头算）：{reg_s:.2f} 秒，重叠边 {old_halo} 像素")
        del reg, sim
        v = engine.Viewer()
        v._src = (v._src_key("bench", {}), img)
        v.source = lambda path, s_: v._src[1]
        vt = {}
        t = time.perf_counter(); v.render("bench", {}, y0, y0 + vh, x0, x0 + vw); vt["first_with_clean_s"] = round(time.perf_counter() - t, 2)
        vt["clean_ms"] = v.last.get("clean_ms", 0)
        t = time.perf_counter(); v.render("bench", {}, y0 + dy, y0 + dy + vh, x0 + dx, x0 + dx + vw); vt["pan_ms"] = round((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); v.render("bench", {"print_exposure": 1.3}, y0 + dy, y0 + dy + vh, x0 + dx, x0 + dx + vw); vt["print_change_ms"] = round((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); v.render("bench", {"print_exposure": 1.3, "grain_size": 1.3}, y0 + dy, y0 + dy + vh, x0 + dx, x0 + dx + vw); vt["grain_change_ms"] = round((time.perf_counter() - t) * 1000)
        t = time.perf_counter(); v.render("bench", {"print_exposure": 1.3}, y0, y0 + vh // 2, x0, x0 + vw // 2); vt["half_view_ms"] = round((time.perf_counter() - t) * 1000)
        g2 = GpuSimulator(copy.deepcopy(params), band_px=d["band_px"])
        vt["halo_back"] = g2.region_halo_back(H, W)
        del g2
        say(f"- 放大查看·新方式：第一次（含整张负片 {vt['clean_ms']} 毫秒）{vt['first_with_clean_s']} 秒；"
            f"之后拖动 {vt['pan_ms']} 毫秒，改相纸曝光 {vt['print_change_ms']} 毫秒，改颗粒 {vt['grain_change_ms']} 毫秒，"
            f"半尺寸视口 {vt['half_view_ms']} 毫秒；重叠边 {vt['halo_back']} 像素")
        rep["viewport"] = {"old_seconds": round(reg_s, 2), "old_halo": old_halo, **vt}
        # 磁盘缓冲区：负片写盘、换一个 Viewer（相当于重启或换照片再回来）从盘上读回负片看视口；缓存位置读写速度
        try:
            from photo_cull_film import diskcache
            droot = diskcache.default_root() / "bench-tmp"
            dc = diskcache.DiskCache(root=droot, limit_bytes=8 << 30, mode="all")
            old_cache, diskcache._CACHE = diskcache._CACHE, dc
            parts = [["bench", H, W], "as_shot", False, "fine"]
            clean_np = np.asarray(v._clean[2])
            t = time.perf_counter(); ok = dc.put(diskcache.make_key("clean", parts, engine.clean_key({}), "metal"), clean_np)
            put_s = time.perf_counter() - t
            del clean_np
            v.reset(); del v
            v2 = engine.Viewer()
            v2._src = (v2._src_key("bench", {}), img)
            v2.source = lambda path, s_: v2._src[1]
            v2._disk_parts = lambda path, s_: parts
            t = time.perf_counter(); v2.render("bench", {}, y0, y0 + vh, x0, x0 + vw); disk_first = time.perf_counter() - t
            how = v2.last.get("reused")
            t = time.perf_counter(); v2.render("bench", {}, y0 + dy, y0 + dy + vh, x0 + dx, x0 + dx + vw); disk_pan = time.perf_counter() - t
            sp = diskcache.speed_test(droot, size_mb=512)
            v2.reset(); del v2
            dc.clear()
            try:
                droot.rmdir()
            except OSError:
                pass
            diskcache._CACHE = old_cache
            rep["disk_cache"] = {"written": ok, "put_clean_s": round(put_s, 2), "first_view_from_disk_s": round(disk_first, 2),
                                 "reused": how, "pan_from_disk_ms": round(disk_pan * 1000), "speed": sp, "root": str(droot.parent)}
            if not ok:
                say(f"- 磁盘缓冲区：没有写入（缓存所在硬盘剩余空间不足 {diskcache.RESERVE_BYTES >> 30} GB 预留）")
            say(f"- 磁盘缓冲区（{droot.parent}）：负片写盘 {put_s:.2f} 秒；换一个查看器从盘上读回、第一个视口 {disk_first:.2f} 秒"
                f"（来源：{how}），之后拖动 {disk_pan * 1000:.0f} 毫秒；读写速度 写 {sp['write_gbps']} / 读 {sp['read_gbps']} GB/s"
                + (f"（{sp['warning']}）" if sp["warning"] else ""))
        except Exception as e:                          # noqa: BLE001
            say(f"- 磁盘缓冲区测试没有完成：{type(e).__name__}: {e}")
        # 柔光镜（GPU FFT）：最大的一种（CineBloom）加在放大机下、Pro-Mist 加在镜头前，整张耗时
        try:
            dres = {}
            for pos, fam in (("enlarger", "cinebloom"), ("camera", "pro_mist")):
                pd = engine.build_params({"diffusion": pos, "diff_family": fam, "diff_strength": 1.0})
                gs = GpuSimulator(pd, band_px=d["band_px"])
                mx.reset_peak_memory()
                t = time.perf_counter(); gs.process(img); dt = time.perf_counter() - t
                key = "printing.diffusion" if pos == "enlarger" else "filming.diffusion"
                dres[f"{pos}_{fam}"] = {"seconds": round(dt, 2), "diffusion_s": round(gs.timings.get(key, 0), 2),
                                        "peak_gb": round(mx.get_peak_memory() / 2 ** 30, 2)}
                del gs
                mx.clear_cache()
            rep["diffusion"] = dres
            say("- 柔光镜（整张）：" + "；".join(f"{k} 共 {v['seconds']} 秒（柔光镜 {v['diffusion_s']} 秒，峰值 {v['peak_gb']} GB）"
                                             for k, v in dres.items()))
        except Exception as e:                          # noqa: BLE001
            say(f"- 柔光镜测试没有完成：{type(e).__name__}: {e}")

    # ④ 原版速度
    from spektrafilm.runtime.process import Simulator
    say("")
    if a.ref:
        H, W = (4000, 6000) if a.quick else (6336, 9504)
    else:
        H, W = 1200, 1800                       # 约 2.2MP：原版每像素要几 KB 临时内存（3.4MP 在 7 GB 内存的机器上已被系统杀掉）
    say(f"## ④ 原版（CPU，float64）：{W}×{H}")
    img = synth(H, W)
    sim = Simulator(copy.deepcopy(engine.build_params({})))
    sim.process(img[:256, :256].astype(np.float64))
    t = time.perf_counter()
    sim.process(img.astype(np.float64))
    dt = time.perf_counter() - t
    full = (9504 * 6336) / (W * H) * dt
    say(f"- {dt:.1f} 秒" + ("" if a.ref else f"；按像素数折算 60MP 约 {full:.0f} 秒（还没算上 60MP 时内存不够带来的交换）"))
    rep["reference"] = {"size": [W, H], "seconds": round(dt, 2), "est_60mp_seconds": round(full, 1)}

    # ⑤ 真实照片
    if a.photo:
        say("")
        say(f"## ⑤ 真实照片完整导出：{Path(a.photo).name}")
        from spektrafilm.utils.raw_file_processor import load_and_process_raw_file
        if Path(a.photo).suffix.lower() in engine.RAW_EXT:
            t = time.perf_counter()
            orig = load_and_process_raw_file(a.photo, output_colorspace="ProPhoto RGB", output_cctf_encoding=False)
            t_orig = time.perf_counter() - t
            t = time.perf_counter()
            half = engine.load_source(a.photo, preview=True).image
            t_half = time.perf_counter() - t
            rep["raw_read"] = {"spektrafilm_original": round(t_orig, 2), "half_size_preview": round(t_half, 2)}
            mine = engine.load_raw(a.photo)
            rel = float(np.abs(mine - orig).max() / max(1e-9, float(np.abs(orig).max())))
            a1, a2 = engine.downsize(np.asarray(orig, np.float32), 1600), engine.downsize(half, 1600)
            hh, ww = min(a1.shape[0], a2.shape[0]), min(a1.shape[1], a2.shape[1])   # 缩放取整可能差一个像素
            hdiff = None
            if abs(a1.shape[0] - a2.shape[0]) <= 2 and abs(a1.shape[1] - a2.shape[1]) <= 2:
                a1, a2 = a1[:hh, :ww], a2[:hh, :ww]
                hdiff = float(np.mean(np.abs(a1 - a2)) / max(1e-9, float(np.mean(a1))))
            rep["raw_read"].update(max_rel_diff_new_vs_original=rel, preview_half_vs_full_mean_rel=hdiff,
                                   half_shape=list(half.shape), full_shape=list(orig.shape))
            say(f"- RAW 读取：spektrafilm 原函数 {t_orig:.1f} 秒；预览半尺寸解码 {t_half:.1f} 秒（{half.shape[1]}×{half.shape[0]}）")
            say(f"- 新读取函数和原函数最大相对差 {rel:.1e}；预览（长边 1600）半尺寸 vs 完整解码：平均相对差 "
                + (f"{hdiff:.2e}" if hdiff is not None else f"尺寸不同 {a2.shape} vs {a1.shape}"))
            # 解码方式对比：X-Trans 快速（1-pass），Apple 系统解码
            import rawpy
            with rawpy.imread(a.photo) as _r:
                xt = engine.is_xtrans(_r)
            rep["raw_read"]["xtrans"] = xt
            if xt:
                t = time.perf_counter()
                fast = engine.load_raw(a.photo, decode="fast")
                t_fast = time.perf_counter() - t
                d = float(np.mean(np.abs(fast - orig)) / max(1e-9, float(np.mean(orig))))
                rep["raw_read"].update(xtrans_fast=round(t_fast, 2), xtrans_fast_mean_rel_diff=d)
                say(f"- X-Trans 快速解码（1-pass）：{t_fast:.1f} 秒，和精细解码平均相对差 {d:.2e}")
                del fast
            else:
                say("- 这张不是 X-Trans（拜耳传感器）：快速解码和精细解码相同")
            from photo_cull_film.accel import apple_raw
            if apple_raw.available():
                try:
                    t = time.perf_counter()
                    ap = apple_raw.decode_prophoto(a.photo)
                    t_ap = time.perf_counter() - t
                    info = {"seconds": round(t_ap, 2), "shape": list(ap.shape)}
                    if ap.shape == orig.shape:
                        o = np.asarray(orig, np.float32)
                        info["mean_rel_diff"] = float(np.mean(np.abs(ap - o)) / max(1e-9, float(np.mean(o))))
                        ch = [float(np.median(ap[..., c]) / max(1e-9, float(np.median(o[..., c])))) for c in range(3)]
                        info["median_ratio_rgb"] = [round(v, 4) for v in ch]
                    rep["raw_read"]["apple"] = info
                    say(f"- Apple 系统解码：{t_ap:.1f} 秒（含亮度对齐），尺寸 {ap.shape[1]}×{ap.shape[0]}"
                        + (f"，和 LibRaw 平均相对差 {info['mean_rel_diff']:.2e}，各通道中位数比 {info['median_ratio_rgb']}"
                           if "mean_rel_diff" in info else f"（LibRaw 是 {orig.shape[1]}×{orig.shape[0]}，尺寸不同）"))
                    del ap
                except Exception as e:                    # noqa: BLE001
                    rep["raw_read"]["apple"] = {"error": f"{type(e).__name__}: {e}"}
                    say(f"- Apple 系统解码失败：{type(e).__name__}: {e}")
            else:
                say("- Apple 系统解码不可用（需要 macOS + PyObjC，请重新运行「安装环境」）")
            del orig, half, mine
        r = engine.Renderer()
        t0 = time.perf_counter()
        src = engine.load_source(a.photo)
        t1 = time.perf_counter()
        s = engine.normalize({})
        out = r.render(src.image, s)
        t2 = time.perf_counter()
        dest = Path(tempfile.mkdtemp(prefix="film-bench-")) / "bench.tif"
        engine.save_output(out, a.photo, dest, "tiff")
        t3 = time.perf_counter()
        say(f"- {src.size[0]}×{src.size[1]}：读取 {t1 - t0:.1f} 秒，模拟 {t2 - t1:.1f} 秒（{r.backend}），保存 16 位 TIFF {t3 - t2:.1f} 秒")
        rep["photo"] = {"size": src.size, "read": round(t1 - t0, 2), "simulate": round(t2 - t1, 2), "write": round(t3 - t2, 2),
                        "backend": r.backend, "timings": {k: round(v, 3) for k, v in r.last_timings.items()}}

    md = OUT / f"report-{stamp}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / f"report-{stamp}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\n报告已写到 {md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
