# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""硬件检测 → 参数推导 → 首次校准 → 缓存 → 用户覆盖。

不按机型写死（「M4 Pro 用 A 套」），而是按检测到的数字推导：
  · GPU 预算 = MLX 报告的 GPU 推荐工作集 × 档位比例（照片工具主程序、窗口、系统也要内存）
  · 逐像素分块大小：光谱计算每像素要 81 个波长 × 4 字节 × 约 3 份临时数组，按预算的一部分反推
  · 导出流水线深度：内存够就「解码下一张 / GPU 算这一张 / 写上一张」三级并行，紧张就两级、一级
  · 进程/线程数：按性能核数

档位：auto（默认，等于 balanced，但会参考校准结果）、save_memory、balanced、fastest。
档位和覆盖只影响速度和内存，不影响像素（分块和流水线都不改变计算结果，测试里检查）。

缓存：~/.photo-cull/film-hw.json，按「芯片|内存|GPU 核|MLX 版本|本程序版本」做指纹，变了就重新检测、校准。
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from ..version import VERSION

PROFILES = {
    #               预算比例  分块占预算  流水线上限
    "save_memory": {"budget": 0.30, "band_share": 0.08, "pipeline": 2},
    "balanced":    {"budget": 0.50, "band_share": 0.15, "pipeline": 3},
    "fastest":     {"budget": 0.70, "band_share": 0.25, "pipeline": 3},
}
PROFILE_LABELS = {"auto": "自动", "save_memory": "省内存", "balanced": "平衡", "fastest": "最快"}
OVERRIDE_KEYS = ("backend", "band_px", "pipeline", "budget_fraction", "cpu_workers")

BYTES_PER_PX_FULL = 160           # 整图部分每像素峰值（实测约 160 字节，含 numba 后备时的 float64 副本，偏保守）
BYTES_PER_PX_BAND = 81 * 4 * 3        # 光谱计算每像素的临时数组


def cache_path() -> Path:
    return Path.home() / ".photo-cull" / "film-hw.json"


def _sysctl(name: str) -> str:
    try:
        return subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, timeout=3).stdout.strip()
    except Exception:
        return ""


def _gpu_cores_mac() -> int:
    try:
        out = subprocess.run(["ioreg", "-rc", "AGXAccelerator", "-d1"], capture_output=True, text=True, timeout=3).stdout
        for line in out.splitlines():
            if '"gpu-core-count"' in line:
                return int(line.split("=")[-1].strip())
    except Exception:
        pass
    return 0


def detect() -> dict:
    """检测本机。只读系统信息，不跑计算。"""
    d = {"os": sys.platform, "arch": platform.machine(), "chip": platform.processor() or platform.machine(),
         "mem_bytes": 0, "p_cores": os.cpu_count() or 1, "e_cores": 0, "gpu_cores": 0,
         "metal": False, "mlx": "", "cuda": False, "cupy": "", "gpu_name": "", "gpu_working_set": 0}
    if sys.platform == "darwin":
        d["chip"] = _sysctl("machdep.cpu.brand_string") or d["chip"]
        d["mem_bytes"] = int(_sysctl("hw.memsize") or 0)
        p, e = _sysctl("hw.perflevel0.physicalcpu"), _sysctl("hw.perflevel1.physicalcpu")
        if p.isdigit():
            d["p_cores"] = int(p)
            d["e_cores"] = int(e) if e.isdigit() else 0
        d["gpu_cores"] = _gpu_cores_mac()
    elif os.name == "nt":
        try:
            import psutil
            d["mem_bytes"] = int(psutil.virtual_memory().total)
            phys = psutil.cpu_count(logical=False)
            if phys:
                d["p_cores"] = int(phys)
        except Exception:
            try:
                import ctypes
                class _MEMSTAT(ctypes.Structure):
                    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                                ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                                ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
                ms = _MEMSTAT(dwLength=ctypes.sizeof(_MEMSTAT))
                if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                    d["mem_bytes"] = int(ms.ullTotalPhys)
            except Exception:
                pass
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                brand, _ = winreg.QueryValueEx(k, "ProcessorNameString")
                if brand:
                    d["chip"] = str(brand).strip()
        except Exception:
            pass
    else:
        try:
            for line in Path("/proc/meminfo").read_text().splitlines():
                if line.startswith("MemTotal:"):
                    d["mem_bytes"] = int(line.split()[1]) * 1024
        except OSError:
            pass
    try:
        import mlx.core as mx
        d["mlx"] = getattr(mx, "__version__", "")
        if mx.metal.is_available():
            d["metal"] = True
            info = getattr(mx, "device_info", mx.metal.device_info)()
            d["gpu_working_set"] = int(info.get("max_recommended_working_set_size", 0))
            d["gpu_name"] = str(info.get("device_name", info.get("architecture", "")))
    except Exception:
        pass
    if not d["metal"]:
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() > 0:
                props = cp.cuda.runtime.getDeviceProperties(0)
                d["cuda"] = True
                d["cupy"] = getattr(cp, "__version__", "")
                d["gpu_name"] = props["name"].decode("utf-8", errors="ignore") if isinstance(props["name"], bytes) else str(props["name"])
                d["gpu_cores"] = int(props.get("multiProcessorCount", 0))
                d["gpu_working_set"] = int(props.get("totalGlobalMem", 0))
        except Exception:
            pass
    return d


def fingerprint(det: dict) -> str:
    gb = round(det.get("mem_bytes", 0) / 2 ** 30)
    gpu_tag = f"mlx{det.get('mlx')}" if det.get("metal") else (f"cuda{det.get('cupy')}" if det.get("cuda") else "cpu")
    return f"{det.get('chip')}|{gb}GB|gpu{det.get('gpu_cores')}|{gpu_tag}|film{VERSION}"


def derive(det: dict, profile: str = "auto", override: dict | None = None, calibrated: dict | None = None) -> dict:
    """由检测结果推导运行参数。纯函数，测试里用来模拟各种机器。"""
    auto_mode = profile in ("auto", "", None)
    mem = det.get("mem_bytes") or 8 * 2 ** 30
    gb = mem / 2 ** 30
    # Apple M1 8GB 统一内存自动降档保护：与主程序、WebView 同驻时不抢爆物理内存，杜绝剧烈 Swap
    low_mem_auto = auto_mode and gb <= 10.5
    prof = PROFILES["balanced" if auto_mode else profile]
    default_budget = 0.35 if low_mem_auto else prof["budget"]
    default_band_share = 0.10 if low_mem_auto else prof["band_share"]
    override = {k: v for k, v in (override or {}).items() if k in OVERRIDE_KEYS and v not in (None, "")}
    ws = det.get("gpu_working_set") or int(mem * 0.66)
    frac = float(override.get("budget_fraction", default_budget))
    budget = int(ws * min(0.9, max(0.1, frac)))
    # 逐像素分块：M4 Pro 实测 26 万像素/块最快（60MP：26 万 15.4 秒、105 万 16.7 秒、210 万 19.2 秒），内存峰值三者相同
    # （峰值来自整图数组）。所以默认取 2^18，只有预算特别小的机器才更小。
    band_px = int(budget * default_band_share / BYTES_PER_PX_BAND)
    band_px = 1 << max(16, min(18, band_px.bit_length() - 1))
    if "band_px" in override:
        band_px = int(max(1 << 16, min(1 << 24, int(override["band_px"]))))
    pipeline = 3 if gb >= 16 else (2 if gb >= 12 else 1)
    pipeline = min(pipeline, 1 if low_mem_auto else prof["pipeline"])
    if "pipeline" in override:
        pipeline = int(max(1, min(3, int(override["pipeline"]))))
    backend = "metal" if det.get("metal") else ("cuda" if det.get("cuda") else "cpu")
    if override.get("backend") in ("metal", "cuda", "cpu"):
        want = override["backend"]
        if want == "cpu" or (want == "metal" and det.get("metal")) or (want == "cuda" and det.get("cuda")):
            backend = want
        else:
            backend = "cpu"
    p_cores = max(1, int(det.get("p_cores") or 1))
    max_full_mpx = budget / BYTES_PER_PX_FULL / 1e6
    # CPU 后备（没有 Apple GPU，或 GPU 出错）：印放、扫描按横条分给多个进程；原版每像素约 2 KB 临时数组，按内存的 40% 封顶
    cpu_workers = max(1, p_cores - 1) if "cpu_workers" not in override else max(1, int(override["cpu_workers"]))
    cpu_band_px = int(mem * 0.4 / cpu_workers / 2048)
    cpu_band_px = 1 << max(17, min(20, cpu_band_px.bit_length() - 1))
    out = {
        "backend": backend,
        "budget_bytes": budget,
        "band_px": band_px,
        "pipeline": pipeline,
        "io_workers": 1 if pipeline < 3 else 2,
        "cpu_threads": max(1, p_cores - 1),
        "cpu_workers": cpu_workers,
        "cpu_band_px": cpu_band_px,
        "max_full_mpx": round(max_full_mpx, 1),
        "profile": profile or "auto",
    }
    if calibrated and calibrated.get("gpu_mpx_per_s"):
        out["est_60mp_seconds"] = round(60 / calibrated["gpu_mpx_per_s"], 1)
    return out


def load() -> dict:
    try:
        return json.loads(cache_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def save(data: dict) -> None:
    f = cache_path()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(f)


_CONFIG: dict | None = None


def config(refresh: bool = False) -> dict:
    """当前生效的配置（检测结果和推导参数）。指纹变了会重新检测；校准在后台第一次导出前做。"""
    global _CONFIG
    if _CONFIG is not None and not refresh:
        return _CONFIG
    data = load()
    det = detect()
    fp = fingerprint(det)
    if data.get("fingerprint") != fp:
        data = {"fingerprint": fp, "profile": data.get("profile", "auto"), "override": data.get("override", {}),
                "calibrated": {}}
    data["detected"] = det
    data["derived"] = derive(det, data.get("profile", "auto"), data.get("override"), data.get("calibrated"))
    try:
        save(data)
    except OSError:
        pass
    _CONFIG = data
    return data


def set_profile(profile: str | None = None, override: dict | None = None) -> dict:
    data = config()
    if profile is not None:
        data["profile"] = profile if profile in PROFILE_LABELS else "auto"
    if override is not None:
        data["override"] = {k: v for k, v in override.items() if k in OVERRIDE_KEYS and v not in (None, "")}
    data["derived"] = derive(data["detected"], data["profile"], data["override"], data.get("calibrated"))
    save(data)
    return data


def calibrate(force: bool = False) -> dict:
    """首次校准：用一张约 4 MP 的合成图跑一遍 GPU 管线，量出吞吐（MP/s），存进缓存。只在有 Metal/CUDA 时做。"""
    data = config()
    if data["derived"]["backend"] not in ("metal", "cuda"):
        return data
    if data.get("calibrated", {}).get("gpu_mpx_per_s") and not force:
        return data
    import numpy as np
    from .. import engine
    from .gpu_sim import GpuSimulator
    H, W = 1600, 2400
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.stack([0.18 * (1 + 0.5 * np.sin(xx / 50.0)), 0.18 * (1 + 0.5 * np.cos(yy / 40.0)),
                    np.full((H, W), 0.18)], -1).astype(np.float32)
    sim = GpuSimulator(engine.build_params({}), band_px=data["derived"]["band_px"])
    sim.process(img[:256, :256])                     # 预热：编译 GPU 内核
    t0 = time.perf_counter()
    sim.process(img)
    dt = time.perf_counter() - t0
    data["calibrated"] = {"gpu_mpx_per_s": round(H * W / 1e6 / dt, 2), "at": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "timings": {k: round(v, 3) for k, v in sim.timings.items()}}
    data["derived"] = derive(data["detected"], data["profile"], data["override"], data["calibrated"])
    save(data)
    return data


def clear_gpu_cache() -> None:
    """主动将 MLX Metal 或 CuPy CUDA 显存缓冲池归还给系统。无 GPU 时静默跳过。"""
    try:
        import mlx.core as mx
        fn = getattr(mx, "clear_cache", None) or getattr(getattr(mx, "metal", None), "clear_cache", None)
        if callable(fn):
            fn()
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import cupy as cp
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:                                   # noqa: BLE001
        pass


def memory_mb() -> int:
    """本进程当前常驻内存（MB，供 /ping 健康探针回报主程序做内存协同）。"""
    if os.name == "nt":
        try:
            import psutil
            return max(1, int(psutil.Process().memory_info().rss // (1024 * 1024)))
        except Exception:                               # noqa: BLE001
            pass
    try:
        if sys.platform == "darwin":
            out = subprocess.run(["ps", "-o", "rss=", "-p", str(os.getpid())],
                                 capture_output=True, text=True, timeout=1).stdout.strip()
            if out.isdigit():
                return max(1, int(out) // 1024)
    except Exception:                                   # noqa: BLE001
        pass
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return max(1, int(rss // (1024 * 1024 if sys.platform == "darwin" else 1024)))
    except Exception:                                   # noqa: BLE001
        return 0


def summary(data: dict | None = None) -> dict:
    """给界面用的说明。"""
    data = data or config()
    det, der = data["detected"], data["derived"]
    gb = det.get("mem_bytes", 0) / 2 ** 30
    be = der["backend"]
    gpu_name = det.get("gpu_name") or ""
    if be == "metal":
        label = "GPU（Metal）"
    elif be == "cuda":
        label = f"GPU（CUDA · {gpu_name}）" if gpu_name else "GPU（CUDA）"
    else:
        label = "CPU（spektrafilm 原版）"
    return {
        "chip": det.get("chip"), "memory_gb": round(gb), "gpu_cores": det.get("gpu_cores"),
        "gpu_name": gpu_name,
        "metal": det.get("metal"), "cuda": det.get("cuda", False), "backend": be,
        "backend_label": label,
        "profile": data.get("profile", "auto"), "profiles": PROFILE_LABELS, "override": data.get("override", {}),
        "derived": der, "calibrated": data.get("calibrated", {}),
    }
