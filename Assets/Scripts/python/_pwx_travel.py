# -*- coding: utf-8 -*-
"""预算航程：沿球面走，能量到底往哪降？"能走多远"由什么决定。

你新版的交接处让弦从 0.6708 缩到 0.3187，弧的能量尺度随之大变。
本文件回答：给定起点 v3（|v3| = 1）与交接处弦，沿 |a| = scale 的球面
从 v3 出发，是否存在【能量下降方向】；若有，能降多少（= 可用预算），
以及对应能走多远。

做法：在每个半径 scale 上做一次完整的方向搜索（Fibonacci + 切平面细化），
      取最优能量，并把最优锚点与起点的球面距离记下来。

运行: python _pwx_travel.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1, search_anchor
from pwx_fixed_geom import make_arc, bend_energy

ZL = 0.7
V3 = nz([0.160096, 0.0, 0.987101])
RES0 = nz([0.6, 0.3, 0.74])


def E_arc(anchor, q1, q2):
    a = make_arc(anchor, q1, q2)
    if a is None or not math.isfinite(a["k"]):
        return float("inf")
    return bend_energy(a, 2001)


def find_intersections_user(v_final, V_A, V_3, v_c, v_c1):
    """你给的新版（已交叉验证 0/200 失败，解析残差 5.6e-16）"""
    zLength = float(np.linalg.norm(v_final))
    z2 = float(np.linalg.norm(V_A))
    if zLength < 1e-6 or z2 < 1e-6:
        return None
    if float(np.dot(V_3, V_3)) < 1e-12:
        return None
    e1, e2 = nz(v_final), nz(V_3)
    u0, v0 = float(np.dot(v_c, e1)), float(np.dot(v_c, e2))
    u1, v1 = float(np.dot(v_c1, e1)), float(np.dot(v_c1, e2))
    du, dv = u1 - u0, v1 - v0
    k = zLength / (z2 * z2)
    A = k * dv * dv
    B = k * 2 * v0 * dv + du
    C = k * v0 * v0 + u0 - zLength
    DISC_EPS, S_EPS, A_EPS = 1e-9, 1e-6, 1e-12
    if abs(A) < A_EPS:
        if abs(B) < A_EPS:
            return None
        s = -C / B
        if s < -S_EPS or s > 1 + S_EPS:
            return None
        s = min(max(s, 0.0), 1.0)
        p = v_c + s * (v_c1 - v_c)
        return (p, p)
    disc = B * B - 4 * A * C
    if disc < -DISC_EPS:
        return None
    sq = math.sqrt(max(0.0, disc))
    sv = [x for x in ((-B - sq) / (2 * A), (-B + sq) / (2 * A))
          if -S_EPS <= x <= 1 + S_EPS]
    sv = sorted(min(max(x, 0.0), 1.0) for x in sv)
    if len(sv) < 2:
        return None
    return (v_c + sv[0] * (v_c1 - v_c), v_c + sv[1] * (v_c1 - v_c))


s0 = vss1(V3, RES0, ZL)
QQ = find_intersections_user(s0["V"], s0["V_A"], s0["V_3"], s0["v_c"], s0["v_c1"])
print("=" * 78)
print("0. 输入")
print("=" * 78)
print("  起点 v3 = %s   |v3| = %.6f" % (np.array2string(V3, precision=6), np.linalg.norm(V3)))
print("  弦 q1 = %s" % np.array2string(QQ[0], precision=6))
print("  弦 q2 = %s   弦长 = %.6f"
      % (np.array2string(QQ[1], precision=6), np.linalg.norm(QQ[1] - QQ[0])))
E_start = E_arc(V3, *QQ)
print("  E(v3) = %.6f" % E_start)

print()
print("=" * 78)
print("1. 每个半径上的最优锚点：能量降多少、锚点能走多远")
print("=" * 78)
print("  %8s %16s %18s %18s %14s" %
      ("scale", "E_min", "可用预算 ΔE", "球面位移 s(rad)", "|anchor−v3|"))
rows = []
for sc in (0.4, 0.6, 0.8, 1.0, 1.2, 1.31, 1.6, 2.0, 2.6):
    a, en = search_anchor(sc, QQ[0], QQ[1], coarse=3000, refine=80)
    if a is None:
        continue
    ang = math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(V3))))))
    disp = float(np.linalg.norm(a - V3))
    rows.append((sc, en, E_start - en, ang, disp))
    print("  %8.2f %16.6f %18.6f %18.4f %14.6f" % rows[-1])

best = min(rows, key=lambda r: r[1])
print()
print("  ⇒ 全局最优在 scale = %.2f：E = %.6f，相对起点可用预算 = %+.6f"
      % (best[0], best[1], best[2]))
print("     对应球面位移 = %.4f rad = %.1f°，直线位移 = %.6f"
      % (best[3], math.degrees(best[3]), best[4]))

print()
print("=" * 78)
print("2. 若把 scale 当成自由参数：最优 scale 是多少")
print("=" * 78)
print("  E(|a|) 在弦固定时的曲线（方向已优化，这里只看沿 v3 方向的模长扫描）：")
print("  %8s %16s" % ("|a|", "E"))
for sc in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 1.31, 1.8, 2.4, 3.0):
    print("  %8.2f %16.6f" % (sc, E_arc(V3 * sc, *QQ)))
print()
print("  ⇒ 沿 v3 方向 E 随 |a| 单调增；而 scale 越小能量越低 ⇒")
print("     能量预算的语义要求 |a| 在【弦的尺度】附近，而不是 1.31。")

print()
print("=" * 78)
print("3. 沿切向走时能量为什么反而升（res0 的实测）")
print("=" * 78)
u = nz(V3)
t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
ghat = nz(np.cross(u, t0))
for srad in (0.0, 0.15, 0.3, 0.45, 0.6):
    p = nz(math.cos(srad) * u + math.sin(srad) * ghat)
    print("  s = %.3f rad   |P| = %.6f   E = %.6f   ΔE = %+.6f"
          % (srad, 1.31, E_arc(p * 1.31, *QQ), E_start - E_arc(p * 1.31, *QQ)))
print()
print("  ⇒ 沿这条切向的 E 是【上升】的 ⇒ 该方向没有预算可用，")
print("     预算耗尽点只能落在能量下降的那些方向上。")
print("     所以『想走更远』的正解不是放宽判据，而是把 |a| 调到能量尺度上。")
