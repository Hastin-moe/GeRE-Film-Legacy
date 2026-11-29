# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""胶片和相纸的目录：spektrafilm 自带的配置（data/profiles/*.json）在界面里怎么分组、怎么称呼。

配置名（如 kodak_portra_400）就是 spektrafilm 的 profile 名，原样传给它。
这里只补中文说明和分组；配置的数据本身来自 spektrafilm（CC BY-SA 4.0，作者 Andrea Volpato）。
"""
from __future__ import annotations

# (配置名, 显示名, 说明)
FILMS = {
    "专业负片": [
        ("kodak_portra_160", "Kodak Portra 160", "低感人像负片，肤色柔和、反差低"),
        ("kodak_portra_400", "Kodak Portra 400", "最常用的人像负片，宽容度大"),
        ("kodak_portra_800", "Kodak Portra 800", "高感人像负片，颗粒更明显"),
        ("kodak_portra_800_push1", "Kodak Portra 800（增感 1 档）", "按 1600 拍、增感冲洗：反差和颗粒增加"),
        ("kodak_portra_800_push2", "Kodak Portra 800（增感 2 档）", "按 3200 拍、增感冲洗"),
        ("kodak_ektar_100", "Kodak Ektar 100", "高饱和、细颗粒，风光常用"),
        ("fujifilm_pro_400h", "Fujifilm Pro 400H", "偏青绿的清淡色调（已停产）"),
    ],
    "民用负片": [
        ("kodak_gold_200", "Kodak Gold 200", "暖黄色调，经典家庭胶卷"),
        ("kodak_ultramax_400", "Kodak UltraMax 400", "暖调、饱和，颗粒较粗"),
        ("fujifilm_c200", "Fujifilm C200", "偏绿的清爽色调"),
        ("fujifilm_xtra_400", "Fujifilm X-Tra 400", "富士民用高感"),
    ],
    "电影负片": [
        ("kodak_vision3_50d", "Kodak Vision3 50D", "日光电影负片，极细颗粒"),
        ("kodak_vision3_250d", "Kodak Vision3 250D", "日光电影负片"),
        ("kodak_verita_200d", "Kodak Verita 200D", "日光电影负片"),
        ("kodak_vision3_200t", "Kodak Vision3 200T", "灯光型（3200K）电影负片"),
        ("kodak_vision3_500t", "Kodak Vision3 500T", "灯光型高感电影负片，夜景常用"),
    ],
    "反转片（正片）": [
        ("kodak_ektachrome_100", "Kodak Ektachrome 100", "中性偏冷的反转片"),
        ("kodak_kodachrome_64", "Kodak Kodachrome 64", "经典柯达克罗姆（已停产）"),
        ("fujifilm_velvia_100", "Fujifilm Velvia 100", "高饱和、高反差，风光反转片"),
        ("fujifilm_provia_100f", "Fujifilm Provia 100F", "色彩准确的标准反转片"),
    ],
}

PAPERS = {
    "相纸": [
        ("kodak_portra_endura", "Kodak Portra Endura", "人像相纸，柔和"),
        ("kodak_supra_endura", "Kodak Supra Endura", "通用相纸，饱和度稍高"),
        ("kodak_ultra_endura", "Kodak Ultra Endura", "高饱和相纸（上游注明效果有待改进）"),
        ("kodak_endura_premier", "Kodak Endura Premier", "新一代通用相纸"),
        ("kodak_ektacolor_edge", "Kodak Ektacolor Edge", "冲印店常用的经济型相纸"),
        ("fujifilm_crystal_archive_typeii", "Fujifilm Crystal Archive Type II", "富士通用相纸"),
    ],
    "电影正片（拷贝片）": [
        ("kodak_2383", "Kodak Vision 2383", "影院放映拷贝，搭配电影负片出「电影感」"),
        ("kodak_2393", "Kodak Vision Premier 2393", "高端放映拷贝，反差更高"),
    ],
}

POSITIVE = {"kodak_ektachrome_100", "kodak_kodachrome_64", "fujifilm_velvia_100", "fujifilm_provia_100f"}
DEFAULT_FILM = "kodak_portra_400"
DEFAULT_PAPER = "kodak_portra_endura"

FILM_IDS = {fid for items in FILMS.values() for fid, _, _ in items}
PAPER_IDS = {pid for items in PAPERS.values() for pid, _, _ in items}


def is_positive(film: str) -> bool:
    """反转片直接扫描胶片本身，不经过相纸。"""
    return film in POSITIVE


def catalog(available: set[str] | None = None) -> dict:
    """给界面用的目录。available 是本机 spektrafilm 实际有的配置名；不在里面的不列出。"""
    def pack(groups):
        out = []
        for g, items in groups.items():
            rows = [{"id": i, "name": n, "note": d} for i, n, d in items if available is None or i in available]
            if rows:
                out.append({"group": g, "items": rows})
        return out
    extra = sorted((available or set()) - FILM_IDS - PAPER_IDS)
    return {"films": pack(FILMS), "papers": pack(PAPERS), "positive": sorted(POSITIVE),
            "other": extra, "default_film": DEFAULT_FILM, "default_paper": DEFAULT_PAPER}
