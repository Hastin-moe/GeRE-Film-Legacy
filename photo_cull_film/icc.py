# 胶片冲印（photo-cull-film）© 2026 Hastin-moe · GPL-3.0-or-later · 胶片模拟由 spektrafilm（© Andrea Volpato，GPLv3）提供
"""自己生成 ICC 配置文件（矩阵 + 曲线型，ICC v4），嵌进导出的 JPEG／HEIF。

为什么自己生成：不随程序附带 Apple／Adobe 的配置文件（版权），各平台都能用；
内容只由色彩空间的公开定义决定（三原色、白点、传输曲线），和 colour-science 的定义一致：
  · sRGB          IEC 61966-2-1：Rec.709 原色，D65，分段 sRGB 曲线
  · Display P3    DCI-P3 原色，D65，sRGB 曲线（Apple 的定义）
  · Adobe RGB     Adobe RGB (1998)：D65，纯幂函数 γ = 563/256
ICC 的连接空间是 D50：原色按 Bradford 适应到 D50，并写 chad 标签（v4 要求）。
测试里用 littleCMS（Pillow 的 ImageCms）按这些文件做转换，和 colour-science 的结果对比。
"""
from __future__ import annotations

import datetime
import hashlib
import struct

import numpy as np

# 色彩空间：内部名 → (colour-science 名, 显示名, 曲线, 三原色 xy, 白点 xy)
_D65 = (0.3127, 0.3290)
SPACES = {
    "srgb": ("sRGB", "sRGB IEC61966-2.1", "srgb", ((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)), _D65),
    "p3": ("Display P3", "Display P3", "srgb", ((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)), _D65),
    "adobe": ("Adobe RGB (1998)", "Adobe RGB (1998)", 563.0 / 256.0, ((0.64, 0.33), (0.21, 0.71), (0.15, 0.06)), _D65),
}
D50 = np.array([0.9642, 1.0, 0.8249])
_BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])


def _adapt(src_white_xyz: np.ndarray, dst_white_xyz: np.ndarray) -> np.ndarray:
    a = _BRADFORD @ src_white_xyz
    b = _BRADFORD @ dst_white_xyz
    return np.linalg.inv(_BRADFORD) @ np.diag(b / a) @ _BRADFORD


def _s15f16(v: float) -> bytes:
    return struct.pack(">i", int(round(v * 65536)))


def _xyz_tag(xyz) -> bytes:
    return b"XYZ " + b"\0" * 4 + b"".join(_s15f16(v) for v in xyz)


def _mluc(text: str) -> bytes:
    s = text.encode("utf-16-be")
    return b"mluc" + b"\0" * 4 + struct.pack(">II", 1, 12) + b"enUS" + struct.pack(">II", len(s), 28) + s


def _sf32(m: np.ndarray) -> bytes:
    return b"sf32" + b"\0" * 4 + b"".join(_s15f16(v) for v in m.reshape(-1))


def _trc(curve) -> bytes:
    if curve == "srgb":       # 参数曲线类型 3：Y = (aX+b)^g（X ≥ d），Y = cX（X < d）
        g, a, b, c, d = 2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045
        return b"para" + b"\0" * 4 + struct.pack(">HH", 3, 0) + b"".join(_s15f16(v) for v in (g, a, b, c, d))
    return b"para" + b"\0" * 4 + struct.pack(">HH", 0, 0) + _s15f16(float(curve))


def _pad4(b: bytes) -> bytes:
    return b + b"\0" * (-len(b) % 4)


def profile(space: str) -> bytes:
    """生成 ICC v4 配置文件（字节）。space：srgb／p3／adobe。"""
    _, desc, curve, prim, wxy = SPACES[space]
    xyz = lambda xy: np.array([xy[0] / xy[1], 1.0, (1 - xy[0] - xy[1]) / xy[1]])
    white = xyz(wxy)
    P = np.stack([xyz(c) for c in prim], axis=1)                     # 三原色（列），按白点归一化
    M = P * np.linalg.solve(P, white)[None, :]                       # RGB → XYZ（自身白点；和 colour 的 normalised primary matrix 相同）
    chad = _adapt(white, D50)
    M50 = chad @ M                                                   # RGB → XYZ(D50)
    trc = _pad4(_trc(curve))
    tags = [(b"desc", _pad4(_mluc(desc))), (b"cprt", _pad4(_mluc("No copyright, use freely"))),
            (b"wtpt", _xyz_tag(D50)), (b"chad", _sf32(chad)),
            (b"rXYZ", _xyz_tag(M50[:, 0])), (b"gXYZ", _xyz_tag(M50[:, 1])), (b"bXYZ", _xyz_tag(M50[:, 2])),
            (b"rTRC", trc), (b"gTRC", trc), (b"bTRC", trc)]
    n = len(tags)
    offset = 128 + 4 + 12 * n
    table, data, seen = b"", b"", {}
    for sig, body in tags:
        if body in seen:                                             # 三条曲线共用一份数据
            off = seen[body]
        else:
            off = offset + len(data)
            seen[body] = off
            data += body
        table += sig + struct.pack(">II", off, len(body))
    size = offset + len(data)
    now = datetime.datetime(2026, 1, 1)                              # 固定日期：同一色彩空间每次生成的文件逐字节相同
    header = struct.pack(">I4sI4s4s4s6H4s4sI4s4sQI", size, b"lcms", 0x04300000, b"mntr", b"RGB ", b"XYZ ",
                         now.year, now.month, now.day, 0, 0, 0, b"acsp", b"APPL", 0, b"\0\0\0\0", b"\0\0\0\0", 0, 0)
    header += _s15f16(D50[0]) + _s15f16(D50[1]) + _s15f16(D50[2]) + b"pcfm"
    header += b"\0" * 16 + b"\0" * 28                                # 配置文件 ID（下面填 MD5）＋保留
    assert len(header) == 128, len(header)
    prof = bytearray(header + struct.pack(">I", n) + table + data)
    # 配置文件 ID：把 flags、rendering intent、ID 清零后求 MD5（ICC v4）
    tmp = bytearray(prof)
    tmp[44:48] = b"\0" * 4
    tmp[64:68] = b"\0" * 4
    tmp[84:100] = b"\0" * 16
    prof[84:100] = hashlib.md5(bytes(tmp)).digest()
    return bytes(prof)


_CACHE: dict = {}


def get(space: str) -> bytes:
    if space not in _CACHE:
        _CACHE[space] = profile(space)
    return _CACHE[space]
