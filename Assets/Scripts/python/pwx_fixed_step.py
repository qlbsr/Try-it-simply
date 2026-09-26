# -*- coding: utf-8 -*-
"""pwx_fixed_step.py —— 修正后的整步：Vss1 → 弧 → 弦 → 能量 → 锚点移动

只替换【几何】部分（弧的构建/求交/能量），旋转与球面搜索沿用已验证的实现，
以便把差异完全归因到几何修正上。

用法:
    from pwx_fixed_step import step
    out = step(axis, res, zLength=0.7, scale=1.31)
"""
import math

import numpy as np

from pwx_anchor_loop import nz, rot_from_to, axis_angle, angle, search_anchor
from pwx_fixed_geom import make_arc, find_intersections, bend_energy, endpoint_residual


def vss1_fixed(axis, dirv, zLength=0.7):
    """与原 Vss1 完全相同的构造（已验证），额外返回弦两端 v_c / v_c1。"""
    v_flat = nz(axis)
    v_2 = np.asarray(dirv, dtype=float)
    R_ray = rot_from_to([0, 0, 1.0], v_flat)
    v_bent = nz(R_ray.T @ v_2)
    R_space = rot_from_to(v_flat, v_bent)
    R_total = R_ray @ R_space
    ax = nz(np.cross(v_flat, v_bent))
    R = axis_angle(ax, angle(v_flat, v_bent))
    ex_bent = R @ np.array([1.0, 0, 0])
    ey_bent = R @ np.array([0, 1.0, 0])
    ez_bent = R @ np.array([0, 0, 1.0])

    a = np.abs(v_flat)
    idx = int(np.argmax(a))
    zLength = float(min(max(zLength, 1e-3), 0.999))
    z2 = 1.0 - zLength
    if idx == 0:
        v_final = R_space @ (ex_bent * zLength)
    elif idx == 1:
        v_final = R_space @ (ey_bent * zLength)
    else:
        v_final = R_space @ (ez_bent * zLength)

    V_3 = nz(np.cross(v_final, v_2))
    V_A = V_3 * z2
    V_D = -V_A
    V = v_final
    V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2
    V_q2 = v_final + v_2 + V_A
    v_c = V - V_A - nz(V) * z2
    v_c1 = V + V_A
    return dict(V=V, V_A=V_A, V_D=V_D, V_q1=V_q1, V_q2=V_q2, V_3=V_3,
                v_c=v_c, v_c1=v_c1, z2=z2, zLength=zLength, R_total=R_total)


def step(axis, res, zLength=0.7, scale=1.31, coarse=2000, refine=60):
    """一整步：几何 + 求交 + 锚点能量搜索。返回 dict。"""
    s = vss1_fixed(axis, res, zLength)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    arc2 = make_arc(s["V"], s["V_q1"], s["V_q2"])
    if arc1 is None or arc2 is None:
        return dict(ok=False, reason="arc degenerate", geom=s)
    junctions, status = find_intersections(arc1, s["v_c"], s["v_c1"])
    # 第二层：锚点在半径 scale 的球面上最小化 arc2 的弯曲能量
    anchor, en2 = search_anchor(scale, s["V_q1"], s["V_q2"], coarse=coarse, refine=refine)
    if anchor is None:
        return dict(ok=False, reason="anchor search failed", geom=s)
    arc2_anchor = make_arc(anchor, s["V_q1"], s["V_q2"])
    if arc2_anchor is not None:
        en2 = bend_energy(arc2_anchor, 4001)
    out = dict(ok=True, geom=s, arc1=arc1, arc2=arc2, arc2_anchor=arc2_anchor,
               junctions=junctions, junction_status=status,
               en1=bend_energy(arc1), en2=en2, anchor=anchor,
               ep_res1=endpoint_residual(arc1))
    # 局部基下的不变量（用于判定是否刚体）
    e1 = nz(s["V"])
    e2 = nz(np.cross(nz(s["V_3"]), e1))
    out["local"] = dict(
        chord=float(np.linalg.norm(s["v_c1"] - s["v_c"])),
        Z1=arc1["Z"], Z2=arc2["Z"], alpha1=arc1["alpha"], alpha2=arc2["alpha"],
        anchor_e1=float(np.dot(anchor, e1)), anchor_e2=float(np.dot(anchor, e2)),
        vc_angle=math.atan2(float(np.dot(s["v_c"], e2)), float(np.dot(s["v_c"], e1))),
    )
    return out


if __name__ == "__main__":
    import sys
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    V3 = nz([0.160096, 0.0, 0.987101])
    print("自检：修正后的整步")
    for tag, res in (("res0", nz([0.6, 0.3, 0.74])), ("res1", nz([0.1, -0.9, 0.4]))):
        o = step(V3, res)
        print("  %s  ok=%s  交点=%s (%s)  en1=%.8f  en2=%.8f  Z1=%.6f Z2=%.6f"
              % (tag, o["ok"], [round(x, 6) for x in o["junctions"]],
                 o["junction_status"], o["en1"], o["en2"],
                 o["local"]["Z1"], o["local"]["Z2"]))
