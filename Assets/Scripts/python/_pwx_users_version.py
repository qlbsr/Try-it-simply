# -*- coding: utf-8 -*-
"""核对你给的 FindIntersections 版本：它能救回交点吗？在能量预算下能走更远吗？

逐行复刻你给的新版（e2 = V_3.normalized、A 退化走线性、放宽 disc/s、显式 return false），
接在真实几何上跑，看：
  (1) 它到底返回 true 还是 false；
  (2) 若 true，返回的点在不在弧上；
  (3) 预算 B 能推多远（走更远 = 位移随 B 增大而增大且不早饱和）。

运行: python _pwx_users_version.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections as find_intersections_fixed, bend_energy

ZL = 0.7
R = 1.31
V3 = nz([0.160096, 0.0, 0.987101])


def find_intersections_user(v_final, V_A, V_3, v_c, v_c1):
    """逐行复刻用户给的新版 C#"""
    zLength = float(np.linalg.norm(v_final))
    z2 = float(np.linalg.norm(V_A))
    if zLength < 1e-6 or z2 < 1e-6:
        return None, "退化(zLength/z2)"
    if float(np.dot(V_3, V_3)) < 1e-12:
        return None, "退化(V_3=0)"
    e1 = nz(v_final)
    e2 = nz(V_3)
    u0 = float(np.dot(v_c, e1)); v0 = float(np.dot(v_c, e2))
    u1 = float(np.dot(v_c1, e1)); v1 = float(np.dot(v_c1, e2))
    du, dv = u1 - u0, v1 - v0
    k = zLength / (z2 * z2)
    A = k * dv * dv
    B = k * 2.0 * v0 * dv + du
    C = k * v0 * v0 + u0 - zLength
    DISC_EPS, S_EPS, A_EPS = 1e-9, 1e-6, 1e-12
    if abs(A) < A_EPS:
        if abs(B) < A_EPS:
            return None, "退化(A=B=0)"
        s = -C / B
        if s < -S_EPS or s > 1.0 + S_EPS:
            return None, "线性根在 [0,1] 外 (s=%.6f)" % s
        s = min(max(s, 0.0), 1.0)
        p = v_c + s * (v_c1 - v_c)
        return (p, p), "单根 s=%.6f" % s
    disc = B * B - 4.0 * A * C
    if disc < -DISC_EPS:
        return None, "真无解 disc=%.3e" % disc
    sq = math.sqrt(max(0.0, disc))
    s1 = (-B - sq) / (2.0 * A)
    s2 = (-B + sq) / (2.0 * A)
    sv = []
    if -S_EPS <= s1 <= 1.0 + S_EPS:
        sv.append(min(max(s1, 0.0), 1.0))
    if -S_EPS <= s2 <= 1.0 + S_EPS:
        sv.append(min(max(s2, 0.0), 1.0))
    sv.sort()
    if len(sv) < 2:
        return None, "只剩 %d 个根" % len(sv)
    return (v_c + sv[0] * (v_c1 - v_c), v_c + sv[1] * (v_c1 - v_c)), "双根"


print("=" * 78)
print("1. 你给的版本在真实几何上的表现")
print("=" * 78)
for tag, res in (("res0", nz([0.6, 0.3, 0.74])), ("res1", nz([0.1, -0.9, 0.4]))):
    s = vss1(V3, res, ZL)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    e1 = nz(s["V"]); e2 = nz(s["V_3"])
    u0, v0 = float(np.dot(s["v_c"], e1)), float(np.dot(s["v_c"], e2))
    u1, v1 = float(np.dot(s["v_c1"], e1)), float(np.dot(s["v_c1"], e2))
    resu, why = find_intersections_user(s["V"], s["V_A"], s["V_3"], s["v_c"], s["v_c1"])
    print()
    print("  [%s]" % tag)
    print("    (u0,v0) = (%+.6f, %+.3e)   (u1,v1) = (%+.6f, %+.3e)" % (u0, v0, u1, v1))
    print("    du = %+.6f  dv = %+.3e" % (u1 - u0, v1 - v0))
    k = float(np.linalg.norm(s["V"])) / float(np.linalg.norm(s["V_A"])) ** 2
    print("    A = k·dv² = %.3e   B = %+.6f   C = %+.6f   （k = %.4f）"
          % (k * (v1 - v0) ** 2, k * 2 * v0 * (v1 - v0) + (u1 - u0),
             k * v0 * v0 + u0 - float(np.linalg.norm(s["V"])), k))
    print("    ⇒ 返回 %s   （%s）" % ("true" if resu else "false", why))
    if resu:
        for nm, p in zip(("inter1", "inter2"), resu):
            print("       %s = %s   到弧1 的距离 = %.4e"
                  % (nm, np.array2string(p, precision=6),
                     min(np.linalg.norm(arc1["P"](v) - p)
                         for v in np.linspace(arc1["vA"], arc1["vB"], 20001))))
    roots, st = find_intersections_fixed(arc1, s["v_c"], s["v_c1"])
    print("    （正确解法的结果：v = %s，状态 %s）"
          % (", ".join("%+.6f" % x for x in roots), st))

print()
print("=" * 78)
print("2. 为什么 dv 恒为 0：两套基正交")
print("=" * 78)
s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
e1 = nz(s["V"])
e2_user = nz(s["V_3"])                       # 你用的
e2_arc = nz(s["V_D"] - s["V_A"])             # 弧真正所在的横向
print("  e1 · V_3      = %+.3e" % float(np.dot(e1, e2_user)))
print("  e1 · e2_arc   = %+.3e" % float(np.dot(e1, e2_arc)))
print("  V_3 · e2_arc  = %+.3e   ⇒ 两者【正交】" % float(np.dot(e2_user, e2_arc)))
print("  ⇒ 在 (e1, V_3) 基里，弦的两端横向坐标都是 0 ⇒ dv ≡ 0 ⇒ A ≡ 0：")
print("     这不是『浮点级别的负值』，是【结构恒等式】，放宽任何容差都救不回来。")
print("     走 A≈0 的线性分支后，解出的是【弦延长线】与一条【不在该平面里的抛物线】的交，")
print("     那个方程本身没有几何意义。")

print()
print("=" * 78)
print("3. 按正确基算：『交点近乎相切、判别式只是浮点负值』是否成立")
print("=" * 78)
o = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
a1 = make_arc(o["V"], o["V_A"], o["V_D"])
qq = (o["v_c"], o["v_c1"])
zL = a1["L"]; z2 = float(np.linalg.norm(o["V_A"])); Z = a1["Z"]
u0, v0 = float(np.dot(qq[0], a1["e1"])), float(np.dot(qq[0], a1["e2"]))
u1, v1 = float(np.dot(qq[1], a1["e1"])), float(np.dot(qq[1], a1["e2"]))
k = zL / (z2 * z2)
A = k * (v1 - v0) ** 2
B = k * 2 * v0 * (v1 - v0) + (u1 - u0)
C = k * v0 * v0 + u0 - zL
disc = B * B - 4 * A * C
print("  在弧自己的基里： u0=%+.6f v0=%+.6f   u1=%+.6f v1=%+.6f" % (u0, v0, u1, v1))
print("  A = %.6f   B = %+.6f   C = %+.6f   disc = %+.6f （= %.4f²，远大于 0）"
      % (A, B, C, disc, math.sqrt(abs(disc))))
print("  ⇒ 判别式是【正的大数】，交点根本不是相切，而是横穿。")
print("     『近乎相切』是 5.26e-4 那个伪小量造成的误判：真实弦到弧的距离是 %.4f。"
      % (abs(float(np.dot(qq[0], a1["e1"])) - zL) + 0.0))

print()
print("=" * 78)
print("4. 能量预算『想走更远』：总预算 = 锚点处的能量值，先量一下")
print("=" * 78)


def E_arc(anchor, q1, q2):
    a = make_arc(anchor, q1, q2)
    if a is None or not math.isfinite(a["k"]):
        return float("inf")
    return bend_energy(a, 2001)


print("  弦 = 弧1 与 弦 的真实交点")
for tag, res in (("res0", nz([0.6, 0.3, 0.74])), ("res1", nz([0.1, -0.9, 0.4]))):
    s = vss1(V3, res, ZL)
    a1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, st = find_intersections_fixed(a1, s["v_c"], s["v_c1"])
    qq = tuple(a1["P"](v) for v in roots[:2]) if len(roots) >= 2 else (s["v_c"], s["v_c1"])
    print()
    print("  [%s] 弦长 = %.6f   E(起点) = %.6f"
          % (tag, np.linalg.norm(qq[1] - qq[0]), E_arc(nz(V3) * R, *qq)))
    print("     %8s %14s %14s %10s" % ("|a|", "E(a)", "E(起点)−E(a)", "能否作预算"))
    u = nz(V3)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    E0 = E_arc(u * R, *qq)
    for sc in (0.6, 0.8, 1.0, 1.31, 1.6, 2.0, 2.6):
        E = E_arc(nz(u) * sc, *qq)
        print("     %8.2f %14.6f %14.6f %10s"
              % (sc, E, E0 - E, "✓" if E0 - E > 1e-6 else "✗"))
    print("     ⇒ 起点 E = %.6f ⇒ 【总可用预算上限 = %.6f】" % (E0, E0))
