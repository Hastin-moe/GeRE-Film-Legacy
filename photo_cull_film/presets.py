# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""胶片预设：文件格式 v1、内置预设（体育纪实 14 套组合 + 分档表、人像 5 套）、本地预设库。

预设文件（.pcfilm，UTF-8 JSON）：
{
  "format": "pcfilm", "version": 1,
  "id": "sport-daylight-news",            # 小写字母、数字、连字符；本地库里唯一
  "name": "日光新闻", "group": "日光",      # 显示用
  "tier": "sport",                        # 适用的处理档位（空 = 任何档位）
  "settings": {"film": …, "paper": …, …}, # 只写和默认不同的设置（engine.DEFAULTS 的键）；读入时补默认、截断越界
  "steps": {…},                           # 可选：分档滑块（体育纪实档），见 SPORT_STEPS
  "author": "", "license": "CC BY-SA 4.0", "parent": "",   # 以后社区分享用：作者、许可、从哪个预设改来
  "note": ""
}
以后的社区版本只会加字段，v1 的读取规则（未知字段忽略）保证旧程序能读新文件。

本地预设库：~/.photo-cull/film/presets/<id>.pcfilm。内置预设不写进库里，随程序更新。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from . import engine, paths

FORMAT, VERSION = "pcfilm", 1
LICENSE = "CC BY-SA 4.0"
LIBRARY = paths.CONFIG_DIR / "film" / "presets"
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")

# 体育纪实档的分档滑块：每个滑块只能停在这些档位上（每档是一组设置）。
# 11-09 用户要求档与档拉开：相邻两档的间距约为 11-05 第一版的两倍（倍数类按对数等距），最两端仍在引擎范围内；
# 中间那档（默认）仍等于引擎默认值。旧档位：曝光 ±½／±1；明暗 0.7～1.4；冷暖、绿–品红 ±5／±10；
# 饱和与反差 0.5～1.5；颗粒 0.7～1.6；光晕 0.5～1.6。冷暖、绿–品红、饱和与反差随后改为 9 档（见下）。用「档位对比.command」出对比图看效果。
SPORT_STEPS = {
    "exposure": {"label": "曝光补偿", "names": ["−2", "−1", "0", "+1", "+2"],
                 "values": [{"exposure_ev": v} for v in (-2.0, -1.0, 0.0, 1.0, 2.0)], "default": 2},
    "brightness": {"label": "成片明暗", "names": ["更暗", "暗", "标准", "亮", "更亮"],
                   "values": [{"print_exposure": v} for v in (0.5, 0.7, 1.0, 1.4, 2.0)], "default": 2},
    # 11-09 方案 D：冷暖、绿–品红改为「色温＋色调」（engine.color_filter_shift）。色温沿黑体轨迹走（暖 = 黄为主带一点品红），
    # 每档 20 mired（约 1/8 色温纸）；色调只管绿–品红，每档 5 CC。都是 9 档，中间一档 = 不偏。
    "temp": {"label": "色温", "names": [f"冷 {n}" for n in (4, 3, 2, 1)] + ["标准"] + [f"暖 {n}" for n in (1, 2, 3, 4)],
             "values": [{"cct_shift": float(v)} for v in range(-80, 81, 20)], "default": 4},
    "tint": {"label": "色调", "names": [f"绿 {v}" for v in (20, 15, 10, 5)] + ["标准"] + [f"品红 {v}" for v in (5, 10, 15, 20)],
             "values": [{"tint_shift": float(v)} for v in range(-20, 21, 5)], "default": 4},
    # 饱和与反差：9 档，每 0.2 一档（11-09 用户要求更多档位）
    "punch": {"label": "饱和与反差", "names": [f"{v}%" for v in (20, 40, 60, 80)] + ["标准"] + [f"{v}%" for v in (120, 140, 160, 180)],
              "values": [{"couplers": round(v / 100, 2)} for v in range(20, 181, 20)], "default": 4},
    "grain": {"label": "颗粒", "names": ["关", "细", "标准", "粗", "很粗"],
              "values": [{"grain": False}] + [{"grain": True, "grain_size": v} for v in (0.5, 1.0, 1.5, 2.0)], "default": 2},
    "halation": {"label": "光晕", "names": ["关", "弱", "标准", "强"],
                 "values": [{"halation": False}] + [{"halation": True, "halation_amount": v} for v in (0.4, 1.0, 2.2)], "default": 2},
}

# (id, 场景, 名称, 胶片, 相纸, 说明；反转片的相纸用不到)
_SPORT = [
    ("sport-daylight-news", "日光", "日光新闻", "kodak_ultramax_400", "kodak_supra_endura", "明快暖调，适合户外运动与新闻抓拍"),
    ("sport-vivid-outdoor", "日光", "高饱和户外", "kodak_ektar_100", "kodak_supra_endura", "高饱和细颗粒，阳光赛场色彩鲜明"),
    ("sport-family-classic", "日光", "经典家庭感", "kodak_gold_200", "kodak_ektacolor_edge", "温暖怀旧的柯达金胶卷日常感"),
    ("sport-outdoor-cine", "日光", "户外电影感", "kodak_vision3_250d", "kodak_2383", "日光电影负片配影院拷贝，宽容度高"),
    ("sport-fine-daylight-cine", "日光", "细腻日光电影", "kodak_vision3_50d", "kodak_2393", "极细颗粒低感电影片，高反差放映感"),
    ("sport-indoor-arena", "室内／弱光", "室内场馆", "kodak_portra_800_push1", "kodak_endura_premier", "按 1600 增感一档，适合室内体育馆"),
    ("sport-push-dark", "室内／弱光", "极暗增感", "kodak_portra_800_push2", "kodak_endura_premier", "按 3200 增感两档，弱光高反差粗颗粒"),
    ("sport-fuji-live", "室内／弱光", "富士现场", "fujifilm_xtra_400", "fujifilm_crystal_archive_typeii", "富士高感民用卷，演出与室内现场"),
    ("sport-night-game", "夜间灯光", "夜赛灯光", "kodak_vision3_500t", "kodak_2383", "3200K 灯光高感电影片，夜赛与霓虹"),
    ("sport-tungsten-cine", "夜间灯光", "灯光电影", "kodak_vision3_200t", "kodak_2393", "细腻灯光型电影负片，暖光环境色彩干净"),
    ("sport-fresh-green", "纪实风格", "清爽绿调", "fujifilm_c200", "fujifilm_crystal_archive_typeii", "清爽青绿偏色，户外街头纪实"),
    ("sport-doc-cine", "纪实风格", "纪实电影", "kodak_verita_200d", "kodak_2383", "柔和日光电影色调，叙事感强"),
    ("sport-standard-slide", "纪实风格", "标准正片", "fujifilm_provia_100f", "kodak_portra_endura", "色彩忠实的反转片，直扫通透"),
    ("sport-classic-slide", "纪实风格", "经典正片", "kodak_kodachrome_64", "kodak_portra_endura", "传奇柯达克罗姆反转片，厚重浓郁"),
]
_STREET = [
    ("street-daily-gold", "街头日光", "日常暖街", {"film": "kodak_gold_200", "paper": "kodak_supra_endura"}, "经典暖黄街头日光，明快自然"),
    ("street-fuji-snap", "街头日光", "富士街拍", {"film": "fujifilm_c200", "paper": "fujifilm_crystal_archive_typeii"}, "偏青绿的清爽日系街头色调"),
    ("street-doc-400", "人文纪实", "人文纪实", {"film": "kodak_portra_400", "paper": "kodak_endura_premier"}, "宽容度大、肤色与街景兼顾的经典组合"),
    ("street-rainy-push", "人文纪实", "阴雨增感", {"film": "kodak_portra_800_push1", "paper": "kodak_endura_premier"}, "按 1600 增感一档，阴雨弱光下反差与颗粒更有质感"),
    ("street-neon-night", "夜街灯光", "霓虹夜街", {"film": "kodak_vision3_500t", "paper": "kodak_2383", "halation_amount": 1.35}, "灯光电影负片配影院拷贝，强化夜景高光红晕"),
    ("street-kodachrome", "人文纪实", "复古克罗姆", {"film": "kodak_kodachrome_64", "paper": "kodak_portra_endura"}, "经典 Kodachrome 64 反转片，色彩浓郁厚重"),
]
_PORTRAIT = [
    ("portrait-soft-skin", "柔和肤色", "kodak_portra_160", "kodak_portra_endura", "低反差细腻肤色，适合柔光与棚拍人像"),
    ("portrait-standard", "标准人像", "kodak_portra_400", "kodak_portra_endura", "最常用的人像基准，宽容度与肤色平衡"),
    ("portrait-airy", "清淡日系", "fujifilm_pro_400h", "fujifilm_crystal_archive_typeii", "清透青绿暗部与柔和肤色，适合自然光写真"),
    ("portrait-indoor-warm", "室内暖光", "kodak_portra_800", "kodak_endura_premier", "高感暖调，咖啡馆与室内环境人像"),
    ("portrait-warm-life", "暖调生活", "kodak_gold_200", "kodak_supra_endura", "阳光生活感人像，暖黄氛围浓郁"),
]
_LANDSCAPE = [
    ("landscape-velvia-vivid", "自然风光", "浓烈山水", {"film": "fujifilm_velvia_100", "paper": "kodak_portra_endura", "format": "120"}, "中画幅 Velvia 100 反转片，高饱和、高反差风光经典"),
    ("landscape-ektar-fine", "自然风光", "晴空大地", {"film": "kodak_ektar_100", "paper": "kodak_supra_endura", "format": "120"}, "中画幅 Ektar 100 细颗粒高饱和负片，蓝天与山岩层次分明"),
    ("landscape-provia-natural", "自然风光", "自然山川", {"film": "fujifilm_provia_100f", "paper": "kodak_portra_endura", "format": "120"}, "中画幅 Provia 100F 标准反转片，色彩忠实耐看"),
    ("landscape-golden-hour", "光影氛围", "暮光暖霞", {"film": "kodak_portra_160", "paper": "kodak_portra_endura", "format": "4x5", "cct_shift": 25.0, "preflash": 0.015}, "4×5 大画幅配微暖色温与预闪，保留夕照高光渐变"),
    ("landscape-mist-forest", "光影氛围", "晨雾林间", {"film": "fujifilm_pro_400h", "paper": "fujifilm_crystal_archive_typeii", "format": "120", "diffusion": "camera", "diff_family": "glimmerglass", "diff_strength": 0.25}, "中画幅 Pro 400H 清冷青绿调，镜头前加 1/4 Glimmerglass 柔化林雾"),
]
_DARKROOM = [
    ("darkroom-master-portra", "暗房精放", "暗房基准人像", {"film": "kodak_portra_400", "paper": "kodak_portra_endura", "format": "120", "preflash": 0.01}, "120 中画幅＋微量预闪，原版 float64 管线柔和基准"),
    ("darkroom-large-format", "暗房精放", "4×5 大画幅精放", {"film": "kodak_portra_160", "paper": "kodak_endura_premier", "format": "4x5", "preflash": 0.015}, "4×5 页片极细颗粒与平顺高光，适合大幅面收藏级输出"),
    ("darkroom-cinema-print", "暗房精放", "放大机柔光印放", {"film": "kodak_vision3_250d", "paper": "kodak_2383", "diffusion": "enlarger", "diff_family": "black_pro_mist", "diff_strength": 0.25}, "放大机镜头下加 Black Pro-Mist 印放，暗部通透、高光微散"),
    ("darkroom-slide-archive", "暗房精放", "反转片原版基准", {"film": "kodak_ektachrome_100", "paper": "kodak_portra_endura", "format": "120"}, "中画幅 Ektachrome 100 原版 float64 扫描基准"),
]


def _preset(pid, name, group, tier, settings, steps=None, note="") -> dict:
    d = {"format": FORMAT, "version": VERSION, "id": pid, "name": name, "group": group, "tier": tier,
         "settings": settings, "author": "photo-cull-film", "license": LICENSE, "parent": "", "note": note, "builtin": True}
    if steps:
        d["steps"] = steps
    return d


def builtin(all_tiers: bool = False) -> list[dict]:
    out = [_preset(pid, name, group, "sport", {"film": f, "paper": p}, steps=SPORT_STEPS, note=note)
           for pid, group, name, f, p, note in _SPORT]
    out += [_preset(pid, name, "人像", "portrait", {"film": f, "paper": p}, note=note) for pid, name, f, p, note in _PORTRAIT]
    if all_tiers:
        out += [_preset(pid, name, group, "street", dict(st), note=note) for pid, group, name, st, note in _STREET]
        out += [_preset(pid, name, group, "landscape", dict(st), note=note) for pid, group, name, st, note in _LANDSCAPE]
        out += [_preset(pid, name, group, "darkroom", dict(st), note=note) for pid, group, name, st, note in _DARKROOM]
    return out


# ───────────────────────── 读写、校验 ─────────────────────────

def validate(d: dict) -> dict:
    """读入的预设 → 合法的 v1 预设（未知字段丢掉，设置补默认、截断越界，只保留和默认不同的项）。不合格抛 ValueError。"""
    if not isinstance(d, dict) or d.get("format") != FORMAT:
        raise ValueError("不是胶片冲印的预设文件")
    if int(d.get("version") or 0) > VERSION:
        pass                                           # 新版本的文件：按 v1 能理解的部分读
    pid = str(d.get("id") or "").strip().lower()
    if not _ID.match(pid):
        raise ValueError("预设的 id 不合规（小写字母、数字、连字符）")
    full = engine.normalize(d.get("settings") or {})
    settings = {k: v for k, v in full.items() if v != engine.DEFAULTS[k] and k not in ("tier", "fast_lut")}   # 极速近似是性能设置，不进预设
    tier = str(d.get("tier") or "")
    out = {"format": FORMAT, "version": VERSION, "id": pid, "name": str(d.get("name") or pid)[:60],
           "group": str(d.get("group") or "")[:30], "tier": tier if tier in engine.TIERS else "",
           "settings": settings, "author": str(d.get("author") or "")[:60],
           "license": str(d.get("license") or LICENSE)[:40], "parent": str(d.get("parent") or "")[:64],
           "note": str(d.get("note") or "")[:500]}
    if isinstance(d.get("steps"), dict):
        out["steps"] = _valid_steps(d["steps"])
    return out


def _valid_steps(steps: dict) -> dict:
    out = {}
    for k, v in steps.items():
        if not isinstance(v, dict) or not isinstance(v.get("values"), list) or not v["values"]:
            continue
        vals = [{kk: engine.normalize(x)[kk] for kk in x if kk in engine.DEFAULTS} for x in v["values"] if isinstance(x, dict)]
        if not vals:
            continue
        names = [str(n) for n in (v.get("names") or [])][:len(vals)]
        names += [str(i + 1) for i in range(len(names), len(vals))]
        out[str(k)[:30]] = {"label": str(v.get("label") or k)[:30], "names": names, "values": vals,
                            "default": min(max(int(v.get("default") or 0), 0), len(vals) - 1)}
    return out


KEEP_ON_APPLY = ("tier", "raw_decode", "wb", "lens_correction", "raw_chroma_nr", "grain_model", "auto_exposure", "ae_method", "fast_lut")


def apply(preset: dict, current: dict | None = None, step_choice: dict | None = None) -> dict:
    """预设 → 完整设置：保留当前档位、RAW 解码和测光等工作流设置，其余回到默认后盖上预设与分档滑块。"""
    cur = engine.normalize(current or {})
    s = dict(engine.DEFAULTS)
    for k in KEEP_ON_APPLY:
        s[k] = cur[k]
    s.update(preset.get("settings") or {})
    if preset.get("tier") in engine.TIERS:
        s["tier"] = preset["tier"]
    steps = preset.get("steps") or {}
    for k, st in steps.items():
        i = (step_choice or {}).get(k, st.get("default", 0))
        i = min(max(int(i), 0), len(st["values"]) - 1)
        s.update(st["values"][i])
    return engine.normalize(s)


def snap(steps: dict, s: dict) -> dict:
    """当前设置在分档表里最接近的档位（每个滑块一个下标）：从自由设置切到分档模式时用。"""
    s = engine.normalize(s)
    out = {}
    for k, st in steps.items():
        def dist(v):
            return sum(abs(float(s[kk]) - float(vv)) if isinstance(vv, (int, float)) and not isinstance(vv, bool)
                       else (0.0 if s[kk] == vv else 100.0) for kk, vv in v.items())
        out[k] = min(range(len(st["values"])), key=lambda i: dist(st["values"][i]))
    return out


def dumps(preset: dict) -> str:
    d = validate(preset)
    return json.dumps(d, ensure_ascii=False, indent=1)


def loads(text: str) -> dict:
    try:
        return validate(json.loads(text))
    except json.JSONDecodeError as e:
        raise ValueError(f"预设文件格式不对：{e}") from None


# ───────────────────────── 本地预设库 ─────────────────────────

def _file(pid: str) -> Path:
    if not _ID.match(pid or ""):
        raise ValueError("预设的 id 不合规")
    return LIBRARY / f"{pid}.pcfilm"


def library() -> list[dict]:
    """本地预设（按名称排序）。读不了的文件跳过。"""
    out = []
    try:
        files = sorted(LIBRARY.glob("*.pcfilm"))
    except OSError:
        return out
    for f in files:
        try:
            out.append(loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    out.sort(key=lambda d: d["name"])
    return out


def all_presets(all_tiers: bool = True) -> list[dict]:
    return builtin(all_tiers=all_tiers) + library()


def new_id(name: str) -> str:
    """按名称生成一个库里还没有的 id（中文名用 user-序号）。"""
    base = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:40] or "user"
    pid, n = base, 2
    taken = {d["id"] for d in all_presets(all_tiers=True)}
    while pid in taken:
        pid, n = f"{base}-{n}", n + 1
    return pid


def save(name: str, settings: dict, tier: str = "", parent: str = "", note: str = "", pid: str = "",
         steps: dict | None = None) -> dict:
    """把当前设置存成本地预设（只记和默认不同的项）。pid 给了就覆盖同 id 的本地预设。"""
    if any(b["id"] == pid for b in builtin(all_tiers=True)):
        raise ValueError("不能覆盖内置预设，请换个名字另存")
    d = validate({"format": FORMAT, "version": VERSION, "id": pid or new_id(name), "name": name.strip() or "我的预设",
                  "tier": tier, "settings": settings, "parent": parent, "note": note, **({"steps": steps} if steps else {})})
    LIBRARY.mkdir(parents=True, exist_ok=True)
    f = _file(d["id"])
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(f)
    return d


def rename(pid: str, name: str) -> dict:
    d = loads(_file(pid).read_text(encoding="utf-8"))
    d["name"] = name.strip()[:60] or d["name"]
    _file(pid).write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    return d


def delete(pid: str) -> bool:
    try:
        _file(pid).unlink()
        return True
    except FileNotFoundError:
        return False


def import_file(path: str | Path) -> dict:
    """导入 .pcfilm：id 和本地／内置冲突时自动换一个，parent 记下原 id。"""
    d = loads(Path(path).read_text(encoding="utf-8"))
    taken = {x["id"] for x in all_presets(all_tiers=True)}
    if d["id"] in taken:
        d["parent"] = d["parent"] or d["id"]
        d["id"] = new_id(d["name"] if re.search(r"[a-z0-9]", d["name"].lower()) else d["id"])
    return save(d["name"], d["settings"], d["tier"], d["parent"], d["note"], d["id"], d.get("steps"))


def export_file(pid: str, dest: str | Path) -> Path:
    d = next((x for x in all_presets(all_tiers=True) if x["id"] == pid), None)
    if d is None:
        raise ValueError("找不到这个预设")
    dest = Path(dest)
    if dest.is_dir():
        dest = dest / f"{d['id']}.pcfilm"
    dest.write_text(dumps(d), encoding="utf-8")
    return dest


def import_text(text: str) -> dict:
    """导入预设文件的内容（网页里选文件后读成文字传过来）。"""
    import tempfile
    d = loads(text)
    with tempfile.NamedTemporaryFile("w", suffix=".pcfilm", delete=False, encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False))
        tmp = f.name
    try:
        return import_file(tmp)
    finally:
        Path(tmp).unlink(missing_ok=True)


def listing(all_tiers: bool = False) -> dict:
    """界面用：全部预设（内置 + 本地，本地的 builtin=False）和体育纪实的分档表。"""
    lib = [dict(d, builtin=False) for d in library()]
    return {"presets": builtin(all_tiers=all_tiers) + lib, "sport_steps": SPORT_STEPS}
