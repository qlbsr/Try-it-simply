# -*- coding: utf-8 -*-
"""定论探针：代码里的"弧1"到底是什么曲线？弦与它交不交？FindIntersections 为何返回 false？

全部量都在【弧1 自己的 e1/e2 基】里核对，并直接验证参数曲线是否穿过 V_A / V_D。

运行: python _pwx_definitive.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import vss1, nz

ZL = 0.7
Z2 = 1.0 - ZL
V3 = nz([0.160096, 0.0, 0.987101])
s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
V, VA, VD, vc, vc1 = s["V"], s["V_A"], s["V_D"], s["v_c"], s["v_c1"]


def basis(v_final, start, end):
    e1 = nz(v_final)
    d = np.asarray(end) - np.asarray(start)
    perp = d - float(np.dot(d, e1)) * e1
    e2 = perp / np.linalg.norm(perp)
    return e1, e2


def show_arc(name, v_final, start, end):
    e1, e2 = basis(v_final, start, end)
    Z = 0.5 * float(np.linalg.norm(np.asarray(end) - np.asarray(start)))
    zL = float(np.linalg.norm(v_final))
    a = zL / (Z * Z)
    print()
    print("-" * 78)
    print("  %s :  v_final = |%.4f|   Z = |Δ|/2 = %.6f   u(v) = %.4f − %.6f·v²"
          % (name, zL, Z, zL, a))
    print("-" * 78)
    print("     e1·e2 = %+.3e （正交）   e1·V_3 = %+.6f" %
          (float(np.dot(e1, e2)), float(np.dot(e1, nz(s["V_3"])))))
    for nm, p in (("start", start), ("end", end), ("v_c", vc), ("v_c1", vc1),
                  ("V", v_final)):
        u, v = float(np.dot(p, e1)), float(np.dot(p, e2))
        resid = u - (zL - a * v * v)
        print("     %-6s (u,v) = (%+.6f, %+.6f)   u − u(v) = %+.6f   |P| = %.6f"
              % (nm, u, v, resid, np.linalg.norm(p)))
    return e1, e2, Z, zL, a


print("=" * 78)
print("输入")
print("=" * 78)
print("  zLength = %.4f   z2 = 1 − zLength = %.4f" % (ZL, Z2))
print("  |V| = %.6f   |V_A| = %.6f   |V_D| = %.6f   |v_c| = %.6f   |v_c1| = %.6f"
      % (np.linalg.norm(V), np.linalg.norm(VA), np.linalg.norm(VD),
         np.linalg.norm(vc), np.linalg.norm(vc1)))

print()
print("=" * 78)
print("A. 两条弧各自的参数化，以及各点是否真的落在弧上")
print("=" * 78)
e1a, e2a, Za, zLa, aa = show_arc("弧1 = (V_A, V_D)", V, VA, VD)
e1b, e2b, Zb, zLb, ab = show_arc("弧2 = (V_q1, V_q2)", V, s["V_q1"], s["V_q2"])

print()
print("=" * 78)
print("B. 弦 v_c→v_c1 与弧1 的交点（在弧1 自己的基里严格求解）")
print("=" * 78)
u0, v0 = float(np.dot(vc, e1a)), float(np.dot(vc, e2a))
u1, v1 = float(np.dot(vc1, e1a)), float(np.dot(vc1, e2a))
print("  弦两端:  (u0,v0) = (%+.6f, %+.6f)   (u1,v1) = (%+.6f, %+.6f)" % (u0, v0, u1, v1))
du, dv = u1 - u0, v1 - v0
print("  du = %+.6f   dv = %+.6f   ⇒ A = (zL/Z²)·dv² = %.6e" %
      (du, dv, (zLa / (Za * Za)) * dv * dv))
print()
print("  求交（代入弧方程 (zL/Z²)v² + (du/dv)v + (u0 − (du/dv)v0 − zL) = 0）：")
m = du / dv
A2 = zLa / (Za * Za)
B2 = m
C2 = u0 - m * v0 - zLa
disc = B2 * B2 - 4 * A2 * C2
print("    A2 = %.6f   B2 = %+.6f   C2 = %+.6f   disc = %+.6f" % (A2, B2, C2, disc))
if disc >= 0:
    sq = math.sqrt(disc)
    roots = sorted([(-B2 - sq) / (2 * A2), (-B2 + sq) / (2 * A2)])
    print("    v 根 = %+.6f , %+.6f" % (roots[0], roots[1]))
    vlo, vhi = sorted([v0, v1])
    print("    弦的 v 区间 = [%+.6f, %+.6f]" % (vlo, vhi))
    for r in roots:
        P = (zLa - A2 * r * r) * e1a + r * e2a
        t = (r - v0) / dv
        d = float(np.linalg.norm(P - (vc + t * (vc1 - vc))))
        print("    v = %+.6f ⇒ 在弦 v 区间内? %-5s   对应 3D 点到线段距离 = %.3e   |P| = %.6f"
              % (r, str(vlo <= r <= vhi), d, np.linalg.norm(P)))
else:
    print("    disc < 0 ⇒ 无实根 ⇒ 弦与弧1 在【实平面内】不相交")

print()
print("=" * 78)
print("C. FindIntersections 内部的基（e2 = V_3 × e1）与弧1 的基是否相同")
print("=" * 78)
e1f = nz(V)
e2f = nz(np.cross(nz(s["V_3"]), e1f))
print("  FindIntersections: e2 = normalize(V_3 × e1) = %s" %
      np.array2string(e2f, precision=6))
print("  弧1 (GetParabolaSegmentPoints): e2 = normalize(Δ−(Δ·e1)e1) = %s" %
      np.array2string(e2a, precision=6))
print("  两者夹角 = %.6f°  （相同 ⇒ 局部系一致；不同 ⇒ 两个不同的平面）" %
      math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(e2f, e2a)))))))
print()
print("  在 FindIntersections 的基里重算弦两端：")
uu0, vv0 = float(np.dot(vc, e1f)), float(np.dot(vc, e2f))
uu1, vv1 = float(np.dot(vc1, e1f)), float(np.dot(vc1, e2f))
print("    (u0,v0) = (%+.6f, %+.6e)   (u1,v1) = (%+.6f, %+.6e)" % (uu0, vv0, uu1, vv1))
print("    dv = %+.3e  ⇒ A = %.3e（代码判据 |A| < 1e-12 ⇒ return false）" %
      (vv1 - vv0, (ZL / (Z2 * Z2)) * (vv1 - vv0) ** 2))
