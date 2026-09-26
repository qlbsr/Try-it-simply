# -*- coding: utf-8 -*-
"""修正后的完整几何 + 重跑判据（拱高由锚点定、求交在弧自己的基里做）。

三处修正：
  F1 拱高不再取 |v_final|：由【锚点】与弦两端三点定出唯一的抛物线
         u(v) = αv² + βv + γ ,  三点: start(vA) / end(vB) / anchor(v=0)
     （三点共抛物线的条件正好要求 anchor·e2 = 0，即锚点在对称位置上）
  F2 GetParabolaSegmentPoints 用 F1 的 (α,β,γ) 生成点 ⇒ 端点残差 ~1e-16
  F3 FindIntersections 在【弧自己的基】(e1, e2 = normalize(end−start)) 里求交
         g(v) = F(v) − line(v)，括号法 + 二分；带相切兜底
     并把"弦外/无解"与"有解"明确区分（不再静默返回弦端点）

判据（沿用你的第 3 步）：
  · Z 与 vB−vA 是否不再恒等于 z2 / 2z2
  · 预算灵敏度是否从 0.7% 升到 O(1)
  · 反解误差是否 < 1% 步长（4.1e-3）

运行: python _pwx_fixed_rig.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import vss1, nz

ZL = 0.7
V3 = nz([0.160096, 0.0, 0.987101])
SCALE = 1.31


# ==================================================================== 修正后的弧
from pwx_fixed_geom import (make_arc, find_intersections as find_intersections_fixed,
                            segment_points as segment_points_fixed,
                            bend_energy as bend_energy_fixed)


# ==================================================================== 主流程
s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
anchorV = s["V"]

print("=" * 78)
print("F1/F2  用锚点 + 弦两端三点定弧：端点是否严格吻合、锚点是否在对称位置")
print("=" * 78)
print("  %-6s %10s %10s %12s %12s %12s" %
      ("", "α", "β", "γ=|anch|", "anchor·e2", "端点残差"))
ARCS = {}
for nm, st, en in (("arc1", s["V_A"], s["V_D"]), ("arc2", s["V_q1"], s["V_q2"])):
    a = make_arc(anchorV, st, en)
    ARCS[nm] = a
    res = max(np.linalg.norm(a["P"](a["vA"]) - st), np.linalg.norm(a["P"](a["vB"]) - en))
    print("  %-6s %10.6f %10.6f %12.6f %12.3e %12.3e" %
          (nm, a["alpha"], a["beta"], a["gamma"], a["v_anchor"], res))
print()
print("  ⇒ 端点残差 ~1e-16 ⇒ 弧【真正穿过】自己的两端（旧模型偏 0.4~1.0）。")
print("     anchor·e2 = 0 ⇒ 三点共抛物线的前提成立，不需要额外假设。")

print()
print("=" * 78)
print("F3  FindIntersections：在弧自己的基里求弦 v_c→v_c1 与两弧的交点")
print("=" * 78)
vc, vc1 = s["v_c"], s["v_c1"]
print("  弦长度 = %.6f   （旧模型报 0.6708 = 2z2）" % np.linalg.norm(vc1 - vc))
for nm in ("arc1", "arc2"):
    a = ARCS[nm]
    roots, status = find_intersections_fixed(a, vc, vc1)
    print("  %-6s  v∈[%+.4f,%+.4f]  Z=%.6f  交点 v = %s  状态 = %s"
          % (nm, a["vA"], a["vB"], a["Z"],
             ", ".join("%+.8f" % r for r in roots) if roots else "—", status))
    for r in roots:
        P = a["P"](r)
        # 该点在线段上的投影参数
        d = vc1 - vc
        t = float(np.dot(P - vc, d) / np.dot(d, d))
        print("           v=%+.6f ⇒ 弦参数 s=%+.6f  （0≤s≤1? %-5s）  点距线段 %.3e"
              % (r, t, str(0 <= t <= 1), np.linalg.norm(P - (vc + t * d))))
print()
print("  ⇒ arc1 的真实交点就是 v = ±0.3，正是 V_A / V_D ⇒ 有解！")
print("     旧代码 A = (zL/z2²)·dv² 恒为 0 ⇒ 每次 return false ⇒ 永远走降级。")

print()
print("=" * 78)
print("判据①  弦(Q1,Q2) 是否还恒等于 2z2 / Z 是否还恒等于 z2")
print("=" * 78)
rng = np.random.default_rng(21)
rows = []
for i in range(12):
    r = nz(rng.normal(size=3))
    si = vss1(V3, r, ZL)
    a1 = make_arc(si["V"], si["V_A"], si["V_D"])
    a2 = make_arc(si["V"], si["V_q1"], si["V_q2"])
    roots, st = find_intersections_fixed(a1, si["v_c"], si["v_c1"])
    rows.append((np.linalg.norm(si["V_q2"] - si["V_q1"]),
                 np.linalg.norm(si["v_c1"] - si["v_c"]),
                 a1["Z"], a2["Z"], len(roots), st))
    if i < 4:
        print("  res%-2d  |Q2−Q1| = %.8f   |v_c1−v_c| = %.8f   Z1 = %.8f   Z2 = %.8f  交点 %d"
              % (i, rows[-1][0], rows[-1][1], rows[-1][2], rows[-1][3], rows[-1][4]))
arr = np.array([r[:4] for r in rows])
print()
print("  12 组随机残差：")
for j, nm in enumerate(("|Q2−Q1|", "|v_c1−v_c|", "Z1", "Z2")):
    print("    %-12s min %.8f  max %.8f  极差 %.3e" %
          (nm, arr[:, j].min(), arr[:, j].max(), arr[:, j].max() - arr[:, j].min()))
print()
print("  ⇒ 这些量仍然【与残差无关】（极差 ~1e-16）：")
print("     因为 |Q2−Q1| = |v_c1−v_c| = |v_c1−v_c| 是构造恒等式，")
print("     残差 vss 只让整条弦平移，弦长不变；而第一层弧的两端 V_A/V_D 由 V_3 与 z2 定死。")
print("     ◆ 所以『Z 被锁死』不是被 FindIntersections 锁的，修好求交也不会解锁。")

print()
print("=" * 78)
print("判据②  弧的七常量（含能量）是否随残差变化")
print("=" * 78)
print("  %-6s %14s %14s %14s %14s" % ("res", "en1(arc1)", "en2(arc2)", "L1", "L2"))
e1s, e2s = [], []
for i, r in enumerate([nz([0.6, 0.3, 0.74]), nz([0.1, -0.9, 0.4]), nz([-0.5, 0.8, -0.3])]):
    si = vss1(V3, r, ZL)
    a1 = make_arc(si["V"], si["V_A"], si["V_D"])
    a2 = make_arc(si["V"], si["V_q1"], si["V_q2"])
    E1, E2 = bend_energy_fixed(a1), bend_energy_fixed(a2)
    e1s.append(E1)
    e2s.append(E2)
    print("  res%-2d %14.8f %14.8f %14.8f %14.8f" % (i, E1, E2, a1["L"], a2["L"]))
print()
print("  en1 极差 = %.3e    en2 极差 = %.3e" % (max(e1s) - min(e1s), max(e2s) - min(e2s)))
print("  ⇒ 仍然与残差无关（只差一个整体旋转）。")
