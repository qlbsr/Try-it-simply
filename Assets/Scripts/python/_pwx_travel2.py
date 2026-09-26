# -*- coding: utf-8 -*-
"""预算航程（用修正后的能量，一致口径）。

E2(a) = 弧(anchor=a, 弦 q1q2) 的弯曲能量，用【闭式原函数】。
弦 = 你新版 FindIntersections 给出的真交点。

测三件事：
  A. E2 对方向的完整搜索（不是只看沿 v3 方向）
  B. 从起点出发，沿各方向的能量下降曲线 ⇒ 可用预算能推多远
  C. 起点能量 E(v3) 有多少"可花"（B 的上限）

运行: python _pwx_travel2.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, bend_energy

ZL = 0.7
R = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
RES0 = nz([0.6, 0.3, 0.74])


def fiu(v_final, V_A, V_3, v_c, v_c1):
    zL = float(np.linalg.norm(v_final)); z2 = float(np.linalg.norm(V_A))
    e1, e2 = nz(v_final), nz(V_3)
    u0, v0 = float(np.dot(v_c, e1)), float(np.dot(v_c, e2))
    u1, v1 = float(np.dot(v_c1, e1)), float(np.dot(v_c1, e2))
    du, dv = u1 - u0, v1 - v0
    k = zL / (z2 * z2)
    A = k * dv * dv; B = k * 2 * v0 * dv + du; C = k * v0 * v0 + u0 - zL
    disc = B * B - 4 * A * C
    sq = math.sqrt(max(0.0, disc))
    sv = sorted([(-B - sq) / (2 * A), (-B + sq) / (2 * A)])
    return tuple(v_c + x * (v_c1 - v_c) for x in sv)


def E2(a, q1, q2):
    arc = make_arc(a, q1, q2)
    if arc is None or not math.isfinite(arc["k"]):
        return float("inf")
    return bend_energy(arc)


def search_sphere(scale, q1, q2, coarse=4000, refine=90):
    best, bd = float("inf"), None
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(coarse):
        z = 1 - 2 * (i + 0.5) / coarse
        rr = math.sqrt(max(0.0, 1 - z * z))
        th = ga * i
        d = np.array([rr * math.cos(th), rr * math.sin(th), z])
        e = E2(d * scale, q1, q2)
        if e < best:
            best, bd = e, d
    if bd is None:
        return None, float("inf")
    cur, h = bd, 0.5
    t0 = np.array([1.0, 0, 0]) if abs(cur[0]) < 0.9 else np.array([0, 1.0, 0])
    tang = nz(np.cross(cur, t0))
    for _ in range(refine):
        imp = False
        for s in range(8):
            ang = s * math.pi / 4
            cand = nz(math.cos(h) * cur + math.sin(h) *
                      (math.cos(ang) * tang + math.sin(ang) * np.cross(cur, tang)))
            e = E2(cand * scale, q1, q2)
            if e < best * (1 - 1e-12):
                best, cur, imp = e, cand, True
        if not imp:
            h *= 0.7
        if h < 1e-7:
            break
    return cur * scale, best


s0 = vss1(V3, RES0, ZL)
QQ = fiu(s0["V"], s0["V_A"], s0["V_3"], s0["v_c"], s0["v_c1"])
print("=" * 78)
print("输入")
print("=" * 78)
print("  起点 v3 = %s" % np.array2string(V3, precision=6))
print("  弦 q1 = %s" % np.array2string(QQ[0], precision=6))
print("  弦 q2 = %s   弦长 = %.6f" % (np.array2string(QQ[1], precision=6),
                                     np.linalg.norm(QQ[1] - QQ[0])))
print("  弦中点 |Pmid| = %.6f" % np.linalg.norm(0.5 * (QQ[0] + QQ[1])))

print()
print("=" * 78)
print("A. E2 在球面上的全局最优（每个半径）")
print("=" * 78)
print("  %8s %16s %16s %14s %14s" %
      ("scale", "E_min", "E(v3 同半径)", "可花预算", "最优锚点位移"))
tab = []
for sc in (0.3, 0.5, 0.8, 1.0, 1.31, 1.6, 2.0, 2.6, 3.2):
    a, e = search_sphere(sc, *QQ, coarse=3000, refine=70)
    if a is None:
        continue
    e0 = E2(V3 * sc, *QQ)
    disp = float(np.linalg.norm(a - V3 * sc))
    tab.append((sc, e, e0, e0 - e, disp))
    print("  %8.2f %16.8f %16.8f %14.8f %14.8f" % tab[-1])
print()
print("  ⇒ E_min 随 scale 单调增（弧越长越弯）；但『可花预算』看起来基本恒定。")

print()
print("=" * 78)
print("B. 从 v3 出发沿各方向：能走多远（预算耗尽点）")
print("=" * 78)
u = nz(V3)
t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
t1 = nz(np.cross(u, t0))
t2 = nz(np.cross(u, t1))
E_start = E2(u * R, *QQ)
print("  scale = %.2f 处 E(起点) = %.8f" % (R, E_start))
print()
print("  %6s %14s %14s %14s" % ("方位°", "最远 s(rad)", "位移", "终点 ΔE"))
for k in range(12):
    ang = k * math.pi / 6
    ghat = nz(math.cos(ang) * t1 + math.sin(ang) * t2)
    # 沿这条大圆，找 E 的最小值（= 预算耗尽的最远点）
    ss = np.linspace(0.0, math.pi / 2, 721)
    Es = np.array([E2(nz(math.cos(s) * u + math.sin(s) * ghat) * R, *QQ) for s in ss])
    i = int(np.argmin(Es))
    print("  %6.0f %14.4f %14.6f %14.8f"
          % (math.degrees(ang), ss[i], R * ss[i], E_start - Es[i]))
print()
print("  ⇒ 每条方向的最大 |ΔE| 决定该方向能承载的预算上限；")
print("     取全体方向的 max ⇒ 就是 B 的可用上限。")

print()
print("=" * 78)
print("C. B 的可用上限与对应航程")
print("=" * 78)
best = (0.0, 0.0, None)
for k in range(36):
    ang = k * math.pi / 18
    ghat = nz(math.cos(ang) * t1 + math.sin(ang) * t2)
    ss = np.linspace(0.0, math.pi / 2, 361)
    Es = np.array([E2(nz(math.cos(s) * u + math.sin(s) * ghat) * R, *QQ) for s in ss])
    i = int(np.argmin(Es))
    drop = E_start - Es[i]
    if drop > best[0]:
        best = (drop, ss[i], ghat)
print("  最大可用预算 B_max = %.8f" % best[0])
print("  对应球面位移 s = %.4f rad = %.1f°，直线距离 = %.6f"
      % (best[1], math.degrees(best[1]), R * best[1]))
print()
print("  ⇒ 这才叫『走更远』：B 上限 %.4f，最大航程 %.4f（弦长 %.4f 的 %.1f 倍）"
      % (best[0], R * best[1], np.linalg.norm(QQ[1] - QQ[0]),
         R * best[1] / np.linalg.norm(QQ[1] - QQ[0])))
