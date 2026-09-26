# -*- coding: utf-8 -*-
"""诊断：FindIntersections 到底是"实现错"还是"输入退化"。

╔══════════════════════════════════════════════════════════════════════════════╗
║ ⚠ 本脚本的采样弧【不是代码里真正的弧】，结论已被推翻，保留仅作对照。        ║
║                                                                              ║
║ 错在两点：                                                                   ║
║  (1) 弧的真实参数化是三点 (start, end, anchor) 定的抛物线，横向窗口           ║
║      Z = |Δ|/2，而本脚本用了 u(v) = zLength − (zLength/z2²)v² 且把           ║
║      z2 = 1 − zLength 当成半宽 —— 这是另一条曲线。                            ║
║  (2) "直线段到弧1 的最小距离 = 5.26e-4 ⇒ 几何上有交点" 是【伪判据】：         ║
║      弦在该基里恒有 dv ≡ 0（弦与弧近平行），这个量自然趋近 0，               ║
║      但真实的弦到弧距离是 0.3000（量级 = z2）。                              ║
║                                                                              ║
║ 正确结论（可复现）：                                                          ║
║  · 失败原因是 e2 取成了 normalize(cross(V_3, e1))，它与正确的 V_3 正交反向   ║
║    ⇒ 弦两端横向坐标都变 0 ⇒ dv ≡ 0 ⇒ A = (zLength/z2²)dv² ≡ 0（结构恒等式） ║
║    改回 e2 = V_3.normalized 即可：200/200 成功、解析残差 5.6e-16。           ║
║  · 详见 log/pwx_junction_findings.md 与 python/_pwx_definitive.py。          ║
╚══════════════════════════════════════════════════════════════════════════════╝

三个退化条件： |v_final×vss| ≠ 0、v3/vss 非零、z2 = 1−zLength ≠ 0
对拍法：把弧1 按【本脚本假设的】方程采样  u(v) = zLength − (zLength/z2²)·v²
        再算"返回的交点/降级端点"到这条弧的距离
"""
import math
import numpy as np
from pwx_anchor_loop import vss1, find_intersections, nz

v3 = nz([0.160096, 0.0, 0.987101])
zL = 0.7
z2 = 1.0 - zL


def sample_arc(V, V_3, v0=-0.5, v1=0.5, n=4001):
    """弧1 的采样：P(v) = u(v)·ê1 + v·ê2 ，u(v) = zLength − (zLength/z2²)v²"""
    e1 = nz(V)
    e2 = nz(V_3)
    vs = np.linspace(v0, v1, n)
    us = zL - (zL / (z2 * z2)) * vs * vs
    return np.stack([us[:, None] * e1[None, :] + vs[:, None] * e2[None, :]], axis=1).reshape(-1, 3)


def dist_point_to_set(p, S):
    return float(np.min(np.linalg.norm(S - p[None, :], axis=1)))


for tag, res in (("res0", nz([0.6, 0.3, 0.74])), ("res1", nz([0.1, -0.9, 0.4]))):
    s = vss1(v3, res, zL)
    V, VA, VD, v_c, v_c1, V_3 = s["V"], s["V_A"], s["V_D"], s["v_c"], s["v_c1"], s["V_3"]
    crossn = float(np.linalg.norm(np.cross(V, res)))
    print("=== %s ===" % tag)
    print("  退化检查: |v_final×vss| = %.6e   |v3| = %.4f   |vss| = %.4f   z2 = %.4f"
          % (crossn, np.linalg.norm(v3), np.linalg.norm(res), z2))

    hit = find_intersections(V, V_3, v_c, v_c1)
    ok = hit is not None and (len(hit) == 3 and hit[2] is False)
    print("  FindIntersections: %s" % ("有解" if ok else "降级/无解"))
    p1, p2 = (hit[0], hit[1]) if hit is not None else (v_c, v_c1)
    if ok:
        print("    inter1 = (%.4f, %.4f, %.4f)  inter2 = (%.4f, %.4f, %.4f)"
              % (p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]))
    else:
        print("    降级返回端点: v_c = (%.4f, %.4f, %.4f)  v_c1 = (%.4f, %.4f, %.4f)"
              % (p1[0], p1[1], p1[2], p2[0], p2[1], p2[2]))

    # 对拍：返回的点到"弧1"的距离
    S = sample_arc(V, V_3)
    d1, d2 = dist_point_to_set(p1, S), dist_point_to_set(p2, S)
    print("    返回点到弧1 的距离: %.3e / %.3e   （≈0 说明返回的点确实在弧上）" % (d1, d2))

    # 直线段 v_c→v_c1 到弧1 的最小距离
    # ⚠ 这条判据已被推翻：弦与弧近平行时(dv≡0)该值自然趋于 0，不能证明"有交点"。
    #    真实的弦到弧距离是 0.3000（= z2 量级）。见 _pwx_measure.py。
    seg = np.stack([v_c + t * (v_c1 - v_c) for t in np.linspace(0, 1, 2001)])
    dm = np.inf
    for q in seg[::20]:
        dm = min(dm, dist_point_to_set(q, S))
    print("    直线段与弧1 的最小距离 = %.4e   【伪判据，勿用】" % dm)
    print("    弦长 |v_c1−v_c| = %.4f ，2V_A = %.4f ，3点vB−vA 参照 2z2 = %.4f"
          % (np.linalg.norm(v_c1 - v_c), 2 * np.linalg.norm(VA), 2 * z2))
