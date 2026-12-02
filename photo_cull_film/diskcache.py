# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""磁盘缓冲区：在硬盘上预留一块空间，存放算起来慢、但之后还会用到的大数组。

存什么（都是 numpy 数组，.npy 文件，读出来和存进去逐位相同）：
  · source  RAW 完整解码结果（线性 ProPhoto，float32，60MP 约 0.7 GB）。富士 X-Trans 精细解码要 12～13 秒，
            从内置 SSD 读回不到 0.3 秒。默认只缓存「解码慢」的（解码超过 SLOW_DECODE_S 秒）。
  · clean   不含颗粒的负片密度（3×H×W float32，60MP 约 0.7 GB，GPU 上算一次约 4 秒）。
  · print   冲洗成片（以后用）。
文件按需用内存映射打开：只读用到的那几行，不会一次占满内存。

规则：
  · 上限（limit）由用户设定，超过就按「最近使用」从旧到新删；系统盘剩余空间少于 RESERVE 时自动少用。
  · 写入先写临时文件再改名，程序中途退出不会留下半个文件；读到坏文件就当没有。
  · 键里带 FORMAT_VERSION 和源文件的大小、修改时间：算法或照片变了，旧缓存自然失效（之后被清理）。
  · Windows：打开中的映射文件不能删除，删除失败的跳过，下次再清。
平台无关；设置存在 ~/.photo-cull/film/cache.json。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import paths

FORMAT_VERSION = 1                 # 缓存内容的算法版本：负片/解码算法变了就加一
SETTINGS_FILE = paths.CONFIG_DIR / "film" / "cache.json"
GB = 1 << 30
LIMIT_CHOICES_GB = (4, 8, 16, 32, 48, 64, 128)
RESERVE_BYTES = 30 * GB            # 系统盘（缓存所在盘）至少留这么多空闲
SLOW_DECODE_S = 2.5                # 解码超过这么久才缓存原图（auto 模式）
MODES = {"auto": "自动（推荐）", "all": "全部缓存", "memory": "仅用内存（不写硬盘）"}
SUFFIX = ".npy"


def default_root() -> Path:
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / "photo-cull-film"
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "photo-cull" / "film-cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "photo-cull-film"


def recommend(total_bytes: int, free_bytes: int) -> dict:
    """按缓存所在盘的容量推荐上限（GB）：
      ≤ 256 GB 的盘：最小 4、推荐 4、充裕 8
      ≤ 512 GB：4 / 16 / 32
      ≤ 1 TB：8 / 32 / 64
      更大：16 / 48 / 128
    推荐值不超过（空闲 − 30 GB）的一半，最少 4 GB。"""
    t = total_bytes / GB
    if t <= 300:
        lo, mid, hi = 4, 4, 8
    elif t <= 600:
        lo, mid, hi = 4, 16, 32
    elif t <= 1200:
        lo, mid, hi = 8, 32, 64
    else:
        lo, mid, hi = 16, 48, 128
    room = max(0.0, (free_bytes - RESERVE_BYTES) / GB / 2)
    mid = max(4, min(mid, int(room))) if room >= 4 else 4
    return {"min_gb": lo, "recommended_gb": mid, "max_gb": hi, "disk_total_gb": round(t), "disk_free_gb": round(free_bytes / GB)}


def _load_settings() -> dict:
    try:
        return json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except Exception:                                  # noqa: BLE001
        return {}


def _save_settings(d: dict):
    SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = SETTINGS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, SETTINGS_FILE)


def make_key(kind: str, *parts) -> str:
    """kind + 任意可 JSON 化的部分 → 文件名用的键（kind-哈希）。"""
    h = hashlib.sha1(json.dumps([FORMAT_VERSION, kind, *parts], sort_keys=True, default=str,
                                ensure_ascii=False).encode("utf-8")).hexdigest()[:24]
    return f"{kind}-{h}"


def file_identity(path: str) -> list:
    """照片的身份：绝对路径 + 大小 + 修改时间（纳秒）。照片被改过，缓存就对不上。"""
    p = Path(path)
    try:
        st = p.stat()
        return [str(p.resolve()), st.st_size, st.st_mtime_ns]
    except OSError:
        return [str(p), 0, 0]


class DiskCache:
    def __init__(self, root: str | Path | None = None, limit_bytes: int | None = None, mode: str | None = None):
        s = _load_settings()
        self.root = Path(root or s.get("root") or default_root())
        self.mode = mode or s.get("mode") or "auto"
        if self.mode not in MODES:
            self.mode = "auto"
        if limit_bytes is None:
            gb = s.get("limit_gb")
            limit_bytes = int(gb * GB) if gb else self._recommended_limit()
        self.limit = int(limit_bytes)
        self._lock = threading.Lock()
        self.hits = self.misses = self.writes = 0

    # ── 设置
    def _disk(self) -> tuple[int, int]:
        p = self.root
        while not p.exists() and p != p.parent:
            p = p.parent
        u = shutil.disk_usage(p)
        return u.total, u.free

    def _recommended_limit(self) -> int:
        try:
            return recommend(*self._disk())["recommended_gb"] * GB
        except OSError:
            return 4 * GB

    @property
    def enabled(self) -> bool:
        return self.mode != "memory"

    def effective_limit(self) -> int:
        """实际可用上限：用户上限，但保证盘上至少留 RESERVE_BYTES 空闲。"""
        try:
            total, free = self._disk()
        except OSError:
            return 0
        used = self.used_bytes()
        return max(0, min(self.limit, used + free - RESERVE_BYTES))

    # ── 读写
    def _file(self, key: str) -> Path:
        return self.root / (key + SUFFIX)

    def get(self, key: str, mmap: bool = True):
        """有就返回数组（默认内存映射，只读），没有或坏了返回 None。读到就更新「最近使用」时间。"""
        if not self.enabled:
            return None
        f = self._file(key)
        try:
            arr = np.load(f, mmap_mode="r" if mmap else None, allow_pickle=False)
        except (OSError, ValueError, EOFError):
            self.misses += 1
            if f.exists():
                self._unlink(f)
            return None
        try:
            os.utime(f, None)
        except OSError:
            pass
        self.hits += 1
        return arr

    def put(self, key: str, arr: np.ndarray) -> bool:
        """写入（覆盖同键）。写之前先腾地方；放不下（数组比可用上限还大）就不写。"""
        if not self.enabled:
            return False
        if hasattr(arr, "get") and not isinstance(arr, np.ndarray):
            arr = arr.get()
        arr = np.asarray(arr)
        need = int(arr.nbytes) + 4096
        with self._lock:
            if need > self.effective_limit():
                return False
            self.root.mkdir(parents=True, exist_ok=True)
            self._evict(self.effective_limit() - need, keep=key)
            fd, tmp = tempfile.mkstemp(prefix=".tmp-", suffix=SUFFIX, dir=self.root)
            try:
                with os.fdopen(fd, "wb") as fh:
                    np.lib.format.write_array(fh, np.ascontiguousarray(arr), allow_pickle=False)
                os.replace(tmp, self._file(key))
            except BaseException:
                self._unlink(Path(tmp))
                raise
            self.writes += 1
            return True

    def has(self, key: str) -> bool:
        return self.enabled and self._file(key).exists()

    # ── 清理
    def entries(self) -> list[tuple[Path, int, float]]:
        out = []
        try:
            it = list(self.root.iterdir())
        except OSError:
            return out
        for f in it:
            if f.suffix == SUFFIX:
                try:
                    st = f.stat()
                except OSError:
                    continue
                if f.name.startswith(".tmp-") and time.time() - st.st_mtime < 3600:
                    continue                           # 可能正在写
                out.append((f, st.st_size, st.st_mtime))
        return out

    def used_bytes(self) -> int:
        return sum(s for _, s, _ in self.entries())

    def _evict(self, target: int, keep: str | None = None):
        """删到总量 ≤ target（从最久没用的开始；半截的临时文件先删）。"""
        ents = sorted(self.entries(), key=lambda e: (not e[0].name.startswith(".tmp-"), e[2]))
        total = sum(s for _, s, _ in ents)
        for f, s, _ in ents:
            if total <= target:
                break
            if keep and f.name == keep + SUFFIX:
                continue
            if self._unlink(f):
                total -= s

    def trim(self):
        with self._lock:
            self._evict(self.effective_limit())

    def clear(self):
        with self._lock:
            for f, _, _ in self.entries():
                self._unlink(f)

    @staticmethod
    def _unlink(f: Path) -> bool:
        try:
            f.unlink()
            return True
        except FileNotFoundError:
            return True
        except OSError:                                # Windows：映射中的文件删不掉，下次再清
            return False

    # ── 信息
    def stats(self) -> dict:
        ents = self.entries()
        by = {}
        for f, s, _ in ents:
            k = f.name.split("-")[0] if not f.name.startswith(".tmp-") else "tmp"
            by[k] = by.get(k, 0) + s
        try:
            total, free = self._disk()
            rec = recommend(total, free)
        except OSError:
            rec = {}
        return {"root": str(self.root), "default_root": str(default_root()), "mode": self.mode, "modes": MODES,
                "limit_gb": round(self.limit / GB, 1), "effective_limit_gb": round(self.effective_limit() / GB, 1),
                "used_gb": round(sum(by.values()) / GB, 2), "files": len(ents),
                "by_kind_gb": {k: round(v / GB, 2) for k, v in by.items()},
                "choices_gb": list(LIMIT_CHOICES_GB), "recommend": rec,
                "hits": self.hits, "misses": self.misses, "writes": self.writes}


# ───────────────────────── 读写速度 ─────────────────────────

def speed_test(root: str | Path, size_mb: int = 256) -> dict:
    """在缓存位置写、读一个测试文件，返回 GB/s。macOS 上读取时关掉系统文件缓存（F_NOCACHE），
    其他系统读到的可能部分来自内存，偏乐观。低于 1 GB/s 时提示：读回缓存可能比重新计算还慢。"""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    f = root / f".speedtest-{os.getpid()}"
    block = np.random.default_rng(0).integers(0, 255, 8 << 20, dtype=np.uint8).tobytes()
    n = max(1, size_mb // 8)
    try:
        t = time.perf_counter()
        with open(f, "wb") as fh:
            for _ in range(n):
                fh.write(block)
            fh.flush()
            os.fsync(fh.fileno())
        tw = time.perf_counter() - t
        t = time.perf_counter()
        with open(f, "rb", buffering=0) as fh:
            if sys.platform == "darwin":
                try:
                    import fcntl
                    fcntl.fcntl(fh.fileno(), 48, 1)    # F_NOCACHE
                except Exception:                      # noqa: BLE001
                    pass
            while fh.read(8 << 20):
                pass
        tr = time.perf_counter() - t
    finally:
        DiskCache._unlink(f)
    gb = n * 8 / 1024
    w, r = gb / tw, gb / tr
    warn = ""
    if r < 1.0:
        warn = "读取速度低于 1 GB/s：机械硬盘、网络盘或慢速 U 盘上，读回缓存可能比重新计算还慢，建议换到内置 SSD 或雷雳外接 SSD。"
    return {"write_gbps": round(w, 2), "read_gbps": round(r, 2), "size_mb": n * 8, "warning": warn}


# ───────────────────────── 全局实例和设置 ─────────────────────────

_CACHE: DiskCache | None = None
_CLOCK = threading.Lock()


def get_cache() -> DiskCache:
    global _CACHE
    with _CLOCK:
        if _CACHE is None:
            _CACHE = DiskCache()
        return _CACHE


def configure(root: str | None = None, limit_gb: float | None = None, mode: str | None = None) -> dict:
    """界面改设置：位置（空 = 默认）、上限（GB）、模式。换位置时旧位置的缓存不搬，留给系统或用户清理。"""
    global _CACHE
    s = _load_settings()
    if root is not None:
        r = str(root).strip()
        if r:
            p = Path(os.path.expanduser(r))
            p.mkdir(parents=True, exist_ok=True)
            if not os.access(p, os.W_OK):
                raise ValueError("这个位置不能写入")
            s["root"] = str(p)
        else:
            s.pop("root", None)
    if limit_gb is not None:
        if limit_gb in ("", 0):
            s.pop("limit_gb", None)
        else:
            s["limit_gb"] = max(1.0, float(limit_gb))
    if mode is not None:
        if mode not in MODES:
            raise ValueError("未知的缓存模式")
        s["mode"] = mode
    _save_settings(s)
    with _CLOCK:
        _CACHE = DiskCache()
    _CACHE.trim()
    return _CACHE.stats()
