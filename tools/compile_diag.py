# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""运算融合（mx.compile）诊断：4 次基准里 3 次开了快约 20%，1 次没区别——查清是真提速还是测量顺序／降频造成的。

做法：每一轮都开一个新进程（避免进程内缓存互相影响），按 关、开、开、关、关、开 的顺序交替，各跑：
  首张小图（含编译）→ 60MP 整张两次（取第二次）。每轮前后记录 macOS 的散热状态（pmset -g therm）。
结果写到 bench-results/compile-diag-时间.md。约 3～4 分钟。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "bench-results"

CHILD = r'''
import json, os, sys, time, copy
sys.path.insert(0, os.environ["PCF_ROOT"])
sys.path.insert(0, os.path.join(os.environ["PCF_ROOT"], "tools"))
import numpy as np, mlx.core as mx
from bench import synth
from photo_cull_film import engine
from photo_cull_film.accel.gpu_sim import GpuSimulator
H, W = [int(v) for v in os.environ["PCF_SIZE"].split("x")]
img = synth(H, W)
p = engine.build_params({})
t = time.perf_counter(); sim = GpuSimulator(copy.deepcopy(p)); build = time.perf_counter() - t
t = time.perf_counter(); sim.process(img[: H // 4, : W // 4]); first = time.perf_counter() - t
runs = []
for _ in range(2):
    t = time.perf_counter(); out = sim.process(img); runs.append(time.perf_counter() - t)
print("RESULT" + json.dumps({"build": build, "first_small": first, "runs": runs,
                             "timings": {k: round(v, 3) for k, v in sim.timings.items()},
                             "checksum": float(np.asarray(out, dtype=np.float64).sum())}))
'''


def therm() -> str:
    if sys.platform != "darwin":
        return ""
    try:
        r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=10)
        lines = [ln.strip() for ln in r.stdout.splitlines() if "CPU_Speed_Limit" in ln or "Thermal" in ln or "level" in ln]
        return "；".join(lines) or r.stdout.strip().replace("\n", "；")[:200]
    except Exception as e:                              # noqa: BLE001
        return f"读取失败：{e}"


def main() -> int:
    size = sys.argv[1] if len(sys.argv) > 1 else "6336x9504"
    order = [False, True, True, False, False, True]
    py = sys.executable
    rows = []
    print(f"运算融合诊断：{size}，顺序 " + " ".join("开" if o else "关" for o in order), flush=True)
    for i, on in enumerate(order, 1):
        env = dict(os.environ, PCF_ROOT=str(ROOT), PCF_SIZE=size, PCF_COMPILE="1" if on else "0")
        before = therm()
        t = time.perf_counter()
        r = subprocess.run([py, "-c", CHILD], env=env, capture_output=True, text=True)
        wall = time.perf_counter() - t
        res = None
        for ln in r.stdout.splitlines():
            if ln.startswith("RESULT"):
                res = json.loads(ln[6:])
        if res is None:
            print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
            rows.append({"i": i, "on": on, "error": (r.stderr or r.stdout)[-500:]})
            continue
        res.update(i=i, on=on, wall=wall, therm_before=before, therm_after=therm())
        rows.append(res)
        print(f"  第 {i} 轮 {'开' if on else '关'}：建模拟器 {res['build']:.2f} 秒，首张小图 {res['first_small']:.2f} 秒，"
              f"整张 {res['runs'][0]:.2f} / {res['runs'][1]:.2f} 秒", flush=True)
    ok = [r for r in rows if "runs" in r]
    on_t = [r["runs"][1] for r in ok if r["on"]]
    off_t = [r["runs"][1] for r in ok if not r["on"]]
    lines = [f"# 运算融合诊断　{time.strftime('%Y-%m-%d %H:%M')}", "", f"图像 {size}；每轮一个新进程；取每轮第二次整张的时间。", "",
             "| 轮 | 编译 | 建模拟器 | 首张小图（含编译） | 整张 第1次 | 整张 第2次 | 散热状态（前 → 后） |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if "runs" not in r:
            lines.append(f"| {r['i']} | {'开' if r['on'] else '关'} | 出错 | | | | {r.get('error', '')[:80]} |")
            continue
        lines.append(f"| {r['i']} | {'开' if r['on'] else '关'} | {r['build']:.2f} | {r['first_small']:.2f} | {r['runs'][0]:.2f} | "
                     f"{r['runs'][1]:.2f} | {r['therm_before']} → {r['therm_after']} |")
    if on_t and off_t:
        lines += ["", f"- 关：平均 {sum(off_t) / len(off_t):.2f} 秒（{', '.join(f'{v:.2f}' for v in off_t)}）",
                  f"- 开：平均 {sum(on_t) / len(on_t):.2f} 秒（{', '.join(f'{v:.2f}' for v in on_t)}）",
                  f"- 开 / 关 = {sum(on_t) / len(on_t) / (sum(off_t) / len(off_t)):.3f}"]
        same_on = len({round(r['checksum'], 3) for r in ok if r['on']}) == 1
        same_off = len({round(r['checksum'], 3) for r in ok if not r['on']}) == 1
        lines.append(f"- 输出校验和：关的几轮{'一致' if same_off else '不一致'}，开的几轮{'一致' if same_on else '不一致'}")
        lines.append("- 各阶段（最后一轮开 / 关）：")
        for flag in (True, False):
            last = [r for r in ok if r["on"] == flag][-1]
            lines.append(f"  - {'开' if flag else '关'}：" + "，".join(f"{k} {v:.2f}s" for k, v in last["timings"].items()))
    OUT.mkdir(exist_ok=True)
    md = OUT / f"compile-diag-{time.strftime('%Y%m%d-%H%M%S')}.md"
    md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    (md.with_suffix(".json")).write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines[-8:]))
    print(f"\n报告：{md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
