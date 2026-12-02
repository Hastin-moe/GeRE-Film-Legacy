# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""本机网页服务：只监听 127.0.0.1，界面在 web/，接口在 /api。

和照片工具（photo-cull）的配合：
  · 启动后写 ~/.photo-cull/apps/film.json（端口、令牌、进程号），照片工具的一体窗口据此把「胶片冲印」页签接进来；
  · 安装位置写在 ~/.photo-cull/apps/film-install.json，照片工具需要时可以用它把本程序启动起来；
  · 在一体窗口里时（地址带 shell=1），页面通过 postMessage 和外层通信（切换页签）。
两边是两个独立的程序（各自的进程、各自的许可证），只通过 HTTP 通信。
"""
from __future__ import annotations

import argparse
import atexit
import json
import mimetypes
import os
import secrets
import signal
import subprocess
import sys
import threading
import time
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

from . import engine, paths, plugin, session, stocks
from .version import SPEKTRAFILM_COMMIT, VERSION

TOKEN = os.environ.get("PHOTO_CULL_FILM_TOKEN") or secrets.token_urlsafe(16)
STATIC = {".css", ".js", ".png", ".svg", ".woff2", ".json"}
LANGS = ("zh-CN", "zh-TW", "en", "ja", "ko")


def read_lang() -> str:
    """读取与照片工具共用的界面语言（优先 ~/.photo-cull-gere/lang.json，再 ~/.photo-cull/lang.json）。"""
    for f in (paths.GERE_LANG_FILE, paths.LANG_FILE):
        try:
            v = json.loads(f.read_text(encoding="utf-8")).get("lang", "")
            if v in LANGS:
                return v
        except Exception:
            pass
    return "zh-CN"


def write_lang(lang: str) -> str:
    v = lang if lang in LANGS else "zh-CN"
    for f in (paths.LANG_FILE, paths.GERE_LANG_FILE):
        try:
            f.parent.mkdir(parents=True, exist_ok=True)
            tmp = f.with_suffix(".tmp")
            tmp.write_text(json.dumps({"lang": v}, ensure_ascii=False), encoding="utf-8")
            tmp.replace(f)
        except Exception:
            pass
    return v


def register(port: int):
    paths.APPS_DIR.mkdir(parents=True, exist_ok=True)
    for f, data in ((paths.REGISTRY, {"port": port, "token": TOKEN, "pid": os.getpid(), "app": "film", "version": VERSION}),
                    (paths.INSTALL, {"python": sys.executable, "root": str(paths.ROOT), "version": VERSION})):
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(f)
    plugin.register()                                  # 照片工具的插件说明（~/.photo-cull/plugins/film.json）

    def bye():
        try:
            if json.loads(paths.REGISTRY.read_text(encoding="utf-8")).get("pid") == os.getpid():
                paths.REGISTRY.unlink()
        except Exception:
            pass
    atexit.register(bye)


def choose(start: str = "", prompt: str = "选择照片文件夹") -> str:
    if sys.platform == "darwin":
        script = f'POSIX path of (choose folder with prompt "{prompt}"'
        if start and Path(start).is_dir():
            script += f' default location (POSIX file "{start}")'
        r = subprocess.run(["osascript", "-e", script + ")"], capture_output=True, text=True)
        return r.stdout.strip().rstrip("/") if r.returncode == 0 else ""
    if os.name == "nt":
        # Windows：在独立无黑框子进程中弹出系统文件夹选择框，避免 HTTP 工作线程调用 Tk/COM 死锁
        init_dir = str(Path(start)) if (start and Path(start).is_dir()) else str(Path.home())
        ps_script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$d = New-Object System.Windows.Forms.FolderBrowserDialog; "
            f"$d.Description = '{prompt.replace(chr(39), chr(39)*2)}'; "
            f"$d.SelectedPath = '{init_dir.replace(chr(39), chr(39)*2)}'; "
            "if ($d.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { [Console]::Out.Write($d.SelectedPath) }"
        )
        try:
            r = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", ps_script],
                capture_output=True, text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            return r.stdout.strip() if r.returncode == 0 else ""
        except Exception:
            pass
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        return filedialog.askdirectory(initialdir=start or str(Path.home())) or ""
    except Exception:
        raise RuntimeError("这个系统上没有文件夹选择框，请直接粘贴路径")


def reveal(path: str):
    p = Path(path)
    if sys.platform == "darwin":
        subprocess.run(["open", "-R", str(p)] if p.is_file() else ["open", str(p)])
    elif os.name == "nt":
        subprocess.run(["explorer", "/select,", str(p)] if p.is_file() else ["explorer", str(p)])
    else:
        subprocess.run(["xdg-open", str(p.parent if p.is_file() else p)])


def perf_summary() -> dict:
    """性能设置（硬件检测、档位、推导出的参数、校准结果）。没装 MLX 时只报告 CPU。"""
    try:
        from .accel import hw
        d = hw.summary()
    except Exception as e:                              # noqa: BLE001
        return {"backend": "cpu", "backend_label": "CPU（spektrafilm 原版）", "metal": False, "error": f"{type(e).__name__}: {e}",
                "profiles": {"auto": "自动"}, "profile": "auto", "derived": {}, "calibrated": {}, "override": {}}
    if engine._GPU_BROKEN["error"]:
        d["backend"], d["backend_label"] = "cpu", "CPU（GPU 出错，本次运行改用原版）"
        d["gpu_error"] = engine._GPU_BROKEN["error"]
    return d


def warm_up_later(delay: float = 0.15):
    """启动后立即用 8×12 微缩图预热 spektrafilm 光谱表与 Metal 着色器（消除首张照片 ~1.3s 的冷启动编译停顿）。"""
    def run():
        try:
            import numpy as np
            dummy = np.full((8, 12, 3), 0.18, dtype=np.float32)
            session.SESSION.renderer.render(dummy, engine.DEFAULTS, preview=True)
        except Exception:                               # noqa: BLE001
            pass
    threading.Timer(delay, run).start()


def calibrate_later(delay: float = 12.0):
    """启动后在后台做首次校准（仅在空闲无用户点选时执行，绝不抢占首张照片打开与预览的 GPU 算力）。"""
    def run():
        try:
            if time.monotonic() - session.LAST_USER_TS < 12.0:
                calibrate_later(15.0)
                return
            from .accel import hw
            cfg = hw.config()
            if cfg["derived"]["backend"] in ("metal", "cuda") and not cfg.get("calibrated", {}).get("gpu_mpx_per_s"):
                hw.calibrate()
        except Exception as e:                          # noqa: BLE001
            print("GPU 校准没有完成：", e, flush=True)
    t = threading.Timer(delay, run)
    t.daemon = True
    t.start()


class Handler(BaseHTTPRequestHandler):
    server_version = "photo-cull-film/" + VERSION

    def log_message(self, *a):
        pass

    # ── 工具
    def _send(self, code: int, body: bytes, ctype: str, extra: dict | None = None, cache_ctrl: str = "no-store"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache_ctrl)
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code: int = 200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

    def _ok(self, q) -> bool:
        tok = self.headers.get("X-Token") or (q.get("t") or [""])[0]
        return secrets.compare_digest(tok, TOKEN)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n > 2_000_000:
            raise ValueError("请求太大")
        return json.loads(self.rfile.read(n) or b"{}") if n else {}

    # ── GET
    def do_GET(self):
        url = urlparse(self.path)
        q = parse_qs(url.query)
        try:
            if url.path == "/ping":
                mem = 0
                try:
                    from .accel import hw
                    mem = hw.memory_mb()
                except Exception:
                    pass
                return self._json({"app": "film", "version": VERSION, "protocol_minor": 1,
                                   "busy": session.is_busy(), "backend": engine.backend_choice(),
                                   "memory_mb": mem, "peer_busy": session.peer_busy()})
            if url.path.startswith("/static/"):
                f = (paths.WEB / url.path[len("/static/"):]).resolve()
                if paths.WEB.resolve() not in f.parents or f.suffix not in STATIC or not f.is_file():
                    return self._send(404, b"", "text/plain")
                return self._send(200, f.read_bytes(), mimetypes.guess_type(f.name)[0] or "application/octet-stream")
            if url.path in ("/", "/viewer"):
                if not self._ok(q):
                    return self._send(403, "链接已过期，请重新打开胶片冲印。".encode(), "text/plain; charset=utf-8")
                name = "viewer.html" if url.path == "/viewer" else "index.html"
                page = (paths.WEB / name).read_text(encoding="utf-8").replace("__VER__", VERSION)
                return self._send(200, page.encode("utf-8"), "text/html; charset=utf-8")
            if not self._ok(q):
                return self._json({"error": "令牌无效"}, 403)
            if url.path == "/api/status":
                st = engine.spektrafilm_status()
                cat = stocks.catalog(set(st["profiles"]) if st["ok"] else None)
                s = session.load_settings()
                rb = session.read_batch_file()
                return self._json({"version": VERSION, "protocol_minor": 1, "lang": read_lang(),
                                   "spektrafilm": {**st, "commit": SPEKTRAFILM_COMMIT, "profiles": None},
                                   "catalog": cat, "defaults": engine.DEFAULTS, "ranges": engine.RANGES,
                                   "folder": s.get("folder", ""), "recent_folders": session.recent_folders(),
                                   "recent_batch": {"title": rb["title"], "count": len(rb["items"])} if rb else None,
                                   "peer_busy": session.peer_busy(),
                                   "last": engine.normalize(s.get("last")),
                                   "perf": perf_summary(),
                                   "export_formats": __import__("photo_cull_film.export", fromlist=["x"]).formats(),
                                   "export_subsamplings": __import__("photo_cull_film.export", fromlist=["x"]).subsamplings(),
                                   "tiers": [{"id": k, "label": v["label"], "note": v["note"], "decode": v["decode"],
                                              "group": v.get("group", "")}
                                             for k, v in engine.TIERS.items()],
                                   "decode_labels": engine.DECODE_LABELS})
            if url.path == "/api/list":
                folder = (q.get("folder") or [""])[0]
                items = session.list_folder(folder)
                session.save_settings(folder=folder)
                return self._json({"folder": folder, "items": items, "card_safe": paths.is_camera_card(folder)})
            if url.path == "/api/batch":
                fpath = (q.get("file") or [""])[0] or None
                batch = session.read_batch_file(fpath)
                return self._json(batch or {"title": "精选卷轴", "folder": "", "card_safe": False, "items": []})
            if url.path == "/api/thumb":
                side = int((q.get("side") or ["320"])[0] or 320)
                sub = (q.get("subsampling") or ["444"])[0] or "444"
                return self._send(200, session.thumbnail((q.get("path") or [""])[0], side=side, subsampling=sub),
                                  "image/jpeg", cache_ctrl="private, max-age=3600")
            if url.path == "/api/jobs":
                return self._json({"jobs": session.exporter().status()})
            if url.path == "/api/perf":
                return self._json(perf_summary())
            if url.path == "/api/cache":
                from . import diskcache
                return self._json(diskcache.get_cache().stats())
            if url.path == "/api/view/sync":
                st = session.get_viewer_state()
                since = int((q.get("since") or ["0"])[0] or 0)
                if since > 0 and st["seq"] == since:
                    self.send_response(204)
                    self.end_headers()
                    return
                return self._json(st)
            return self._send(404, b"", "text/plain")
        except Exception as e:                          # noqa: BLE001
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)

    # ── POST
    def do_POST(self):
        url = urlparse(self.path)
        if not self._ok(parse_qs(url.query)):
            return self._json({"error": "令牌无效"}, 403)
        try:
            body = self._body()
            path = url.path
            if path == "/api/lang":
                return self._json({"lang": write_lang(str(body.get("lang") or "zh-CN"))})
            if path == "/api/lock_exposure":
                photo = str(body.get("path") or session.SESSION.path or "")
                return self._json(session.SESSION.lock_exposure(photo, body.get("settings") or {}))
            if path == "/api/batch":
                if body.get("file"):
                    batch = session.read_batch_file(str(body.get("file")))
                    return self._json(batch or {"title": "精选卷轴", "folder": "", "card_safe": False, "items": []})
                items_in = body.get("items") or body.get("paths") or []
                return self._json(session.list_batch(items_in, title=str(body.get("title") or "")))
            if path == "/api/open":
                import base64
                photo = str(body.get("path") or "")
                if not Path(photo).is_file():
                    return self._json({"error": "找不到这张照片"}, 404)
                saved = session.load_record(photo)
                s = engine.normalize(saved or body.get("settings") or session.load_settings().get("last"))
                if body.get("defer"):
                    info = session.inspect_photo(photo)
                    session.set_viewer_state(photo, s)
                    return self._json({**info, "settings": s, "saved": bool(saved)})
                info = session.SESSION.open(photo, s)
                session.set_viewer_state(photo, s)
                resp = {**info, "settings": s, "saved": bool(saved)}
                if body.get("with_preview"):
                    try:
                        jpg, ms = session.SESSION.preview(s, bool(body.get("grain")), fast=False)
                        if jpg is not None:
                            resp["preview"] = "data:image/jpeg;base64," + base64.b64encode(jpg).decode("ascii")
                            resp["render_ms"] = ms
                            resp["label"] = engine.describe(s)
                            resp["preview_from"] = session.SESSION.preview_from
                    except Exception:
                        pass
                nxt = str(body.get("next_path") or "")
                if nxt:
                    t_pre = threading.Timer(0.35, lambda: session.SESSION.prefetch(nxt, s))
                    t_pre.daemon = True
                    t_pre.start()
                return self._json(resp)
            if path == "/api/preview":
                photo = str(body.get("path") or session.SESSION.path or "")
                if not photo or not Path(photo).is_file():
                    return self._json({"error": "请先打开一张照片"}, 400)
                s = engine.normalize(body.get("settings"))
                fast = bool(body.get("fast"))
                jpg, ms = session.SESSION.preview(
                    s,
                    bool(body.get("grain")),
                    fast=fast,
                    seq=int(body.get("seq") or 0),
                    client=str(body.get("client") or "")[:32],
                    path=photo,
                )
                if jpg is None:
                    self.send_response(204)
                    self.end_headers()
                    return
                if not fast:
                    threading.Thread(target=lambda: session.save_settings(last=s), daemon=True).start()
                    nxt = str(body.get("next_path") or "")
                    if nxt:
                        t_pre = threading.Timer(0.35, lambda: session.SESSION.prefetch(nxt, s))
                        t_pre.daemon = True
                        t_pre.start()
                load_ms = getattr(session.SESSION, "last_load_ms", 0)
                return self._send(200, jpg, "image/jpeg", {
                    "X-Load-Ms": str(load_ms),
                    "X-Render-Ms": str(ms),
                    "X-Label": quote(engine.describe(s)),
                    "X-Preview-From": session.SESSION.preview_from,
                })
            if path == "/api/view/info":
                photo = str(body.get("path") or session.SESSION.path or "")
                if not Path(photo).is_file():
                    return self._json({"error": "找不到这张照片"}, 404)
                s = engine.normalize(body.get("settings") or session.load_settings().get("last"))
                w, h = session.VIEWER.size(photo, s)
                return self._json({"path": photo, "width": w, "height": h, "max_side": engine.Viewer.MAX_SIDE,
                                   "label": engine.describe(s)})
            if path == "/api/view/develop":                    # 冲洗：整张按原图分辨率生成一次
                photo = str(body.get("path") or session.SESSION.path or "")
                if not Path(photo).is_file():
                    return self._json({"error": "找不到这张照片"}, 404)
                s = engine.normalize(body.get("settings") or session.load_settings().get("last"))
                meta = session.VIEWER.develop(photo, s)
                return self._json({**meta, "label": engine.describe(s)})
            if path == "/api/view/state":
                photo = str(body.get("path") or session.SESSION.path or "")
                s = engine.normalize(body.get("settings") or session.load_settings().get("last"))
                return self._json({"developed": bool(photo) and session.VIEWER.developed(photo, s)})
            if path == "/api/view":
                photo = str(body.get("path") or session.SESSION.path or "")
                if not Path(photo).is_file():
                    return self._json({"error": "找不到这张照片"}, 404)
                s = engine.normalize(body.get("settings") or session.load_settings().get("last"))
                if body.get("mode") == "developed":         # 冲洗模式：从成片裁切、按比例缩小
                    try:
                        x0, y0, x1, y1 = (int(body[k]) for k in ("x0", "y0", "x1", "y1"))
                    except (KeyError, TypeError, ValueError):
                        return self._json({"error": "需要视口坐标 x0,y0,x1,y1"}, 400)
                    t0 = time.time()
                    a = session.VIEWER.view_developed(photo, s, y0, y1, x0, x1, int(body.get("out_w") or 0),
                                                      int(body.get("out_h") or 0))
                    if a is None:
                        return self._json({"error": "这组设置还没有冲洗", "need_develop": True}, 409)
                    from PIL import Image
                    import io as _io
                    b = _io.BytesIO()
                    Image.fromarray(a).save(b, "JPEG", quality=max(60, min(95, int(body.get("quality") or 90))))
                    meta = {"x0": x0, "y0": y0, "x1": x1, "y1": y1, "developed": True, "out": [a.shape[1], a.shape[0]],
                            "total_ms": int((time.time() - t0) * 1000), "path": photo, "label": engine.describe(s)}
                    return self._send(200, b.getvalue(), "image/jpeg",
                                      {"X-View-Meta": quote(json.dumps(meta, ensure_ascii=False), safe="")})
                try:
                    x0, y0 = int(body["x0"]), int(body["y0"])
                    x1, y1 = int(body["x1"]), int(body["y1"])
                except (KeyError, TypeError, ValueError):
                    return self._json({"error": "需要视口坐标 x0,y0,x1,y1"}, 400)
                rgb = session.VIEWER.render(photo, s, y0, y1, x0, x1)
                jpg = engine.to_jpeg_bytes(rgb, quality=max(60, min(95, int(body.get("quality") or 90))))
                meta = {**session.VIEWER.last, "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                        "path": photo, "label": engine.describe(s)}
                session.save_settings(last=s)
                return self._send(200, jpg, "image/jpeg",
                                  {"X-View-Meta": quote(json.dumps(meta, ensure_ascii=False), safe="")})
            if path == "/api/view/reset":
                session.VIEWER.reset()
                return self._json({"ok": True})
            if path == "/api/view/sync":
                photo = str(body.get("path") or session.SESSION.path or "")
                s_in = body.get("settings")
                theme_in = body.get("theme")
                return self._json(session.set_viewer_state(photo, s_in if isinstance(s_in, dict) else None, theme=theme_in))
            if path.startswith("/api/presets"):              # 胶片预设（presets.py）
                from . import presets
                if path == "/api/presets":
                    return self._json(presets.listing(bool(body.get("all_tiers"))))
                if path == "/api/presets/save":
                    d = presets.save(str(body.get("name") or ""), engine.normalize(body.get("settings")),
                                     str(body.get("tier") or ""), str(body.get("parent") or ""), str(body.get("note") or ""),
                                     str(body.get("id") or ""))
                    return self._json({**presets.listing(bool(body.get("all_tiers"))), "saved": d})
                if path == "/api/presets/delete":
                    presets.delete(str(body.get("id") or ""))
                    return self._json(presets.listing(bool(body.get("all_tiers"))))
                if path == "/api/presets/rename":
                    presets.rename(str(body.get("id") or ""), str(body.get("name") or ""))
                    return self._json(presets.listing(bool(body.get("all_tiers"))))
                if path == "/api/presets/import":
                    d = presets.import_text(str(body.get("text") or ""))
                    return self._json({**presets.listing(bool(body.get("all_tiers"))), "saved": d})
                if path == "/api/presets/export":
                    folder = choose(str(body.get("start") or ""), "选择导出预设的文件夹")
                    if not folder:
                        return self._json({"path": ""})
                    return self._json({"path": str(presets.export_file(str(body.get("id") or ""), folder))})
            if path == "/api/contact_sheet":
                photo = str(body.get("path") or session.SESSION.path or "")
                if not photo or not Path(photo).is_file():
                    return self._json({"error": "请先打开一张照片"}, 400)
                from . import presets
                base = engine.normalize(body.get("settings") or session.load_settings().get("last"))
                session.SESSION.open(photo, base)
                scope = str(body.get("scope") or "tier")
                items = body.get("items")
                if not isinstance(items, list) or not items:
                    all_p = presets.all_presets(all_tiers=True)
                    if scope == "mine":
                        items = [{"id": p["id"], "name": p["name"], "group": p.get("group", "我的预设"),
                                  "note": p.get("note", ""), "settings": presets.apply(p, base)}
                                 for p in presets.library()[:12]]
                    elif scope == "stocks":
                        picks = [
                            ("stock-portra-400", "Portra 400", "专业负片", "kodak_portra_400", "kodak_portra_endura", "人像与街景通用基准"),
                            ("stock-portra-160", "Portra 160", "专业负片", "kodak_portra_160", "kodak_portra_endura", "低反差柔和肤色"),
                            ("stock-pro-400h", "Pro 400H", "专业负片", "fujifilm_pro_400h", "fujifilm_crystal_archive_typeii", "清透青绿暗部"),
                            ("stock-gold-200", "Gold 200", "民用负片", "kodak_gold_200", "kodak_supra_endura", "经典暖黄日光"),
                            ("stock-fuji-c200", "Fujifilm C200", "民用负片", "fujifilm_c200", "fujifilm_crystal_archive_typeii", "清爽绿调街拍"),
                            ("stock-ektar-100", "Ektar 100", "专业负片", "kodak_ektar_100", "kodak_supra_endura", "高饱和细颗粒"),
                            ("stock-vision3-500t", "Vision3 500T", "电影负片", "kodak_vision3_500t", "kodak_2383", "灯光型电影片配 2383"),
                            ("stock-velvia-100", "Velvia 100", "反转片", "fujifilm_velvia_100", "kodak_portra_endura", "高饱和风光反转片"),
                        ]
                        items = [{"id": pid, "name": nm, "group": grp, "note": nt,
                                  "settings": {**base, "film": f, "paper": p}}
                                 for pid, nm, grp, f, p, nt in picks]
                    else:
                        tier = base.get("tier") or "street"
                        fit = [p for p in all_p if p.get("tier") == tier]
                        items = [{"id": p["id"], "name": p["name"], "group": p.get("group", ""),
                                  "note": p.get("note", ""), "settings": presets.apply(p, base)}
                                 for p in fit[:14]]
                t0 = time.time()
                cards = session.SESSION.contact_sheet(items, int(body.get("side") or 360))
                return self._json({"path": session.SESSION.path, "scope": scope, "items": cards,
                                   "total_ms": int((time.time() - t0) * 1000)})
            if path == "/api/save":
                return self._json({"saved": session.save_record(str(body["path"]), body.get("settings") or {})})
            if path == "/api/export":
                photo = str(body.get("path") or "")
                if not Path(photo).is_file():
                    return self._json({"error": "找不到这张照片"}, 404)
                job = session.exporter().add(photo, body.get("settings") or {}, str(body.get("fmt") or "jpeg"),
                                             int(body.get("long_edge") or 0), str(body.get("space") or ""),
                                             subsampling=str(body.get("subsampling") or "444"))
                return self._json({"job": {k: v for k, v in job.items() if k != "settings"}})
            if path == "/api/export/batch":
                folder = str(body.get("folder") or "")
                mode = str(body.get("mode") or "edited")
                fmt = str(body.get("fmt") or "jpeg")
                long_edge = int(body.get("long_edge") or 0)
                space = str(body.get("space") or "")
                subsampling = str(body.get("subsampling") or "444")
                cur_s = engine.normalize(body.get("settings"))
                items = session.list_folder(folder) if folder else []
                jobs = []
                for it in items:
                    p = it["path"]
                    if mode == "edited":
                        rec = session.load_record(p)
                        if not rec:
                            continue
                        s_use = rec
                    else:
                        s_use = cur_s
                    j = session.exporter().add(p, s_use, fmt, long_edge, space, subsampling=subsampling)
                    jobs.append({k: v for k, v in j.items() if k != "settings"})
                return self._json({"queued": len(jobs), "jobs": jobs})
            if path == "/api/perf":
                from .accel import hw
                hw.set_profile(body.get("profile"), body.get("override") if "override" in body else None)
                session.SESSION.renderer.reset()
                ex = session.EXPORTER
                if ex is not None and not any(j["state"] in ("waiting", "running") for j in ex.jobs):
                    session.EXPORTER = None                # 空闲时重建导出队列，新的流水线深度马上生效
                return self._json(perf_summary())
            if path == "/api/perf/calibrate":
                from .accel import hw
                hw.calibrate(force=True)
                return self._json(perf_summary())
            if path == "/api/cache":
                from . import diskcache
                return self._json(diskcache.configure(body.get("root"), body.get("limit_gb"), body.get("mode")))
            if path == "/api/cache/clear":
                from . import diskcache
                dc = diskcache.get_cache()
                dc.clear()
                return self._json(dc.stats())
            if path == "/api/cache/speedtest":
                from . import diskcache
                dc = diskcache.get_cache()
                return self._json({**dc.stats(), "speed": diskcache.speed_test(dc.root)})
            if path == "/api/choose":
                return self._json({"folder": choose(str(body.get("start") or ""))})
            if path == "/api/reveal":
                reveal(str(body.get("path") or ""))
                return self._json({"ok": True})
            if path == "/api/quit":
                self._json({"ok": True})
                threading.Timer(0.3, lambda: os._exit(0)).start()
                return None
            return self._json({"error": "未知接口"}, 404)
        except Exception as e:                          # noqa: BLE001
            print(traceback.format_exc(), file=sys.stderr, flush=True)
            return self._json({"error": f"{type(e).__name__}: {e}"}, 400)


def running() -> str | None:
    """已经有一份在运行：返回它的地址。"""
    try:
        d = json.loads(paths.REGISTRY.read_text(encoding="utf-8"))
        import urllib.request
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with op.open(f"http://127.0.0.1:{int(d['port'])}/ping", timeout=0.6) as r:
            if json.loads(r.read()).get("app") == "film":
                return f"http://127.0.0.1:{int(d['port'])}/?t={quote(d['token'])}"
    except Exception:
        pass
    return None


class _ReuseHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def serve(port: int = 0) -> tuple[ThreadingHTTPServer, str]:
    srv = _ReuseHTTPServer(("127.0.0.1", port), Handler)
    srv.daemon_threads = True
    register(srv.server_address[1])
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/?t={quote(TOKEN)}"


def _selftest() -> int:
    """独立应用与打包后自检：核对网页资源、spektrafilm 光谱库、Metal GPU、保边去彩噪、lensfun 与端到端渲染。"""
    import numpy as np
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, fn):
        try:
            info = fn()
            checks.append((name, True, str(info or "ok")))
        except Exception as e:                          # noqa: BLE001
            checks.append((name, False, f"{type(e).__name__}: {e}"))

    check("web 资源", lambda: (
        [f for f in ("index.html", "app.js", "i18n.js", "viewer.html", "viewer.js", "app.css", "tokens.css")
         if not (paths.WEB / f).is_file()] and (_ for _ in ()).throw(FileNotFoundError("缺少网页文件")),
        str(paths.WEB),
    )[1])
    check("spektrafilm 光谱库", lambda: (
        (st := engine.spektrafilm_status()),
        st["ok"] or (_ for _ in ()).throw(RuntimeError(st["error"])),
        f"v{st['version'] or '?'} · {len(st['profiles'])} profiles",
    )[2])
    if sys.platform == "darwin":
        check("MLX Metal GPU", lambda: (
            (mx := __import__("mlx.core", fromlist=["metal"])),
            f"metal={mx.metal.is_available()} backend={engine.backend_choice()}",
        )[1])
    else:
        def _check_win_gpu():
            be = engine.backend_choice()
            if be == "cuda":
                import cupy as cp
                props = cp.cuda.runtime.getDeviceProperties(0)
                name = props["name"].decode("utf-8", errors="ignore") if isinstance(props["name"], bytes) else str(props["name"])
                vram = props["totalGlobalMem"] / (1024 ** 3)
                return f"cuda={name} ({vram:.1f} GB VRAM) backend={be}"
            return f"backend={be} (CPU fallback)"
        check("GPU 加速后端 (CUDA / CPU)", _check_win_gpu)
    check("RAW 保边去彩噪内核", lambda: (
        (cnr := __import__("photo_cull_film.accel.chroma_nr", fromlist=["denoise_chroma_linear"])),
        (arr := cnr.denoise_chroma_linear(np.full((32, 32, 3), 0.18, np.float32), 0.5)),
        f"shape={arr.shape} dtype={arr.dtype}",
    )[2])
    check("rawpy / pillow-heif / OpenImageIO / exiv2", lambda: (
        __import__("rawpy"), __import__("pillow_heif"), __import__("OpenImageIO"), __import__("exiv2"),
        "全部可导入",
    )[4])
    check("lensfunpy 镜头数据库", lambda: (
        (lf := __import__("lensfunpy")),
        (db := lf.Database()),
        (len(db.cameras) > 0 and len(db.lenses) > 0) or (_ for _ in ()).throw(RuntimeError("数据库为空")),
        f"{len(db.cameras)} cameras / {len(db.lenses)} lenses",
    )[3])
    if sys.platform == "darwin":
        check("Apple Core Image RAW", lambda: (
            (ar := __import__("photo_cull_film.accel.apple_raw", fromlist=["available"])),
            f"available={ar.available()}",
        )[1])
    check("端到端纯银盐模拟渲染", lambda: (
        (r := engine.Renderer()),
        (out := r.render(np.full((64, 96, 3), 0.18, np.float32),
                         {"film": "kodak_vision3_250d", "paper": "fujifilm_crystal_archive_typeii",
                          "grain": True, "grain_chroma": 0.0, "sharpen": True}, preview=True, preview_grain=True)),
        (out.shape == (64, 96, 3) and np.isfinite(out).all()) or (_ for _ in ()).throw(RuntimeError("渲染输出异常")),
        f"backend={r.backend} {r.last_ms}ms",
    )[3])
    def _check_http():
        srv = _ReuseHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        srv.server_close()
        return f"127.0.0.1:{port}"

    check("本机 HTTP 服务绑定", _check_http)

    bad = 0
    for name, ok, info in checks:
        print(f"  {'✓' if ok else '✗'} {name}：{info}", flush=True)
        if not ok:
            bad += 1
    print(f"自检结果：{len(checks) - bad}/{len(checks)} 通过", flush=True)
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="photo-cull-film", description="胶片冲印：用 spektrafilm 做光谱级的胶片模拟")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PHOTO_CULL_FILM_PORT", "0")))
    ap.add_argument("--no-browser", action="store_true", help="不自动打开浏览器（由照片工具启动时用）")
    ap.add_argument("--version", action="version", version=VERSION)
    ap.add_argument("--register", action="store_true", help="登记为照片工具的插件后退出（安装环境时用）")
    ap.add_argument("--unregister", action="store_true", help="从照片工具里移除（删掉插件说明）后退出")
    ap.add_argument("--selftest", action="store_true", help="运行依赖、光谱库、Metal GPU 与端到端渲染自检后退出")
    a = ap.parse_args(argv)
    if a.selftest:
        return _selftest()
    if a.register or a.unregister:
        ok = plugin.register() if a.register else plugin.unregister()
        print(("已登记为照片工具的插件：" if a.register else "已从照片工具移除：") + str(plugin.MANIFEST) if ok else "失败", flush=True)
        return 0 if ok else 1
    for sig in (signal.SIGTERM, getattr(signal, "SIGHUP", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: sys.exit(0))
    browser = not (a.no_browser or os.environ.get("PHOTO_CULL_NO_BROWSER"))
    url = running()
    if url:
        print("胶片冲印已经在运行：", url, flush=True)
        if browser:
            webbrowser.open(url)
        return 0
    session.save_settings(folder="")    # 每次启动从头选照片文件夹（和照片工具的「Let's start」一致；上次的文件夹常常已经不在了）
    srv, url = serve(a.port)
    st = engine.spektrafilm_status()
    print(f"胶片冲印 {VERSION} 已启动：", url, flush=True)
    if not st["ok"]:
        print("注意：spektrafilm 没有装好（", st["error"], "），请先运行「安装环境」。", flush=True)
    print("关闭这个终端窗口即可退出。", flush=True)
    if st["ok"]:
        warm_up_later()
        calibrate_later()
    if browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0
