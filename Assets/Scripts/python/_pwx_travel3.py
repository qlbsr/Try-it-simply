# -*- coding: utf-8 -*-
"""「能量预算下想走更远」的定量表。

你的新版求交给出真交点后，弦从 0.6708 变成 0.3187，能量尺度随之大变。
本文件给出三张可直接用的表：

  T1  半径尺度 table：|a| ⇒ E(起点) ⇒ 单步最大航程 ⇒ 平均能效 (位移/预算)
  T2  归一化写法：B_frac = B / E(起点) ⇒ 航程（摆脱绝对尺度）
  T3  多步：把起点放到最优锚点上继续走，总预算 B 能覆盖多少总路程

全部用【闭式能量】(pwx_fixed_geom.bend_energy)，弦 = 你新版给的真交点。

运行: python _pwx_travel3.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, bend_energy

ZL = 0.7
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


def tangents(u):
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def best_walk(u, scale, q1, q2, nang=72, ns=361):
    """返回 (最大可用预算, 最大航程, 该方向)"""
    E0 = E2(u * scale, q1, q2)
    t1, t2 = tangents(u)
    best = (0.0, 0.0, None)
    ss = np.linspace(0.0, math.pi / 2, ns)
    for k in range(nang):
        ang = k * math.pi / nang
        gh = nz(math.cos(ang) * t1 + math.sin(ang) * t2)
        Es = np.array([E2(nz(math.cos(s) * u + math.sin(s) * gh) * scale, q1, q2) for s in ss])
        i = int(np.argmin(Es))
        drop = E0 - Es[i]
        if drop > best[0]:
            best = (drop, scale * ss[i], gh)
    return E0, best[0], best[1], best[2]


s0 = vss1(V3, RES0, ZL)
QQ = fiu(s0["V"], s0["V_A"], s0["V_3"], s0["v_c"], s0["v_c1"])
chord = float(np.linalg.norm(QQ[1] - QQ[0]))
print("=" * 78)
print("0. 输入")
print("=" * 78)
print("  起点 v3（|v3|=1）   弦长 = %.6f   （旧降级弦长 0.6708）" % chord)
print("  弦中点 |Pmid| = %.6f" % np.linalg.norm(0.5 * (QQ[0] + QQ[1])))

print()
print("=" * 78)
print("T1  半径尺度 table（起点固定 v3，只改 scale）")
print("=" * 78)
print("  %8s %14s %14s %14s %12s %12s" %
      ("scale", "E(起点)", "最大可用预算", "单步最大航程", "航程/预算", "航程/弦长"))
rows = []
for sc in (0.4, 0.6, 0.8, 1.0, 1.31, 1.6, 2.0, 2.6, 3.2, 4.0):
    E0, bmax, smax, gh = best_walk(V3, sc, *QQ)
    if not math.isfinite(E0) or bmax <= 0:
        continue
    rows.append((sc, E0, bmax, smax, smax / bmax, smax / chord))
    print("  %8.2f %14.6f %14.6f %14.6f %12.4f %12.3f" % rows[-1])
print()
print("  ⇒ 预算上限 B_max 与 E(起点) 同步增长（≈ 相等）；")
print("     单步航程随 scale 近似线性增长 ⇒ 【放大 scale 是走更远的最直接手段】。")

print()
print("=" * 78)
print("T2  归一化预算 B_frac = B / E(起点)：摆脱绝对尺度")
print("=" * 78)
print("  %8s %14s %14s %14s %12s" % ("scale", "E(起点)", "B_frac=0.5", "B_frac=0.9", "能否走满"))
for sc, E0, bmax, smax, eff, rc in rows:
    out = []
    for frac in (0.5, 0.9):
        B = frac * E0
        # 二分找预算耗尽点
        t1, t2 = tangents(nz(V3))
        bestd = 0.0
        ss = np.linspace(0.0, math.pi / 2, 361)
        for k in range(72):
            ang = k * math.pi / 72
            gh = nz(math.cos(ang) * t1 + math.sin(ang) * t2)
            Es = np.array([E2(nz(math.cos(s) * nz(V3) + math.sin(s) * gh) * sc, *QQ) for s in ss])
            ok = np.where((E0 - Es) >= B)[0]
            if ok.size:
                bestd = max(bestd, sc * ss[ok[0]])
        out.append(bestd)
    print("  %8.2f %14.6f %14.6f %14.6f %12s" %
          (sc, E0, out[0], out[1], "✓" if out[1] > 0 else "✗"))

print()
print("=" * 78)
print("T3  多步：在最优锚点上继续走，累计路程 vs 累计预算")
print("=" * 78)
for sc in (1.31, 2.0):
    u = nz(V3)
    total_s, total_E = 0.0, 0.0
    print()
    print("  scale = %.2f" % sc)
    print("    %-4s %14s %14s %14s %14s" % ("步", "本步航程", "累计路程", "本步 ΔE", "累计 ΔE"))
    for k in range(6):
        E0, bmax, smax, gh = best_walk(u, sc, *QQ)
        if gh is None or smax <= 1e-9:
            break
        u = nz(u * math.cos(smax / sc) + gh * math.sin(smax / sc))
        total_s += smax
        total_E += bmax
        print("    %-4d %14.6f %14.6f %14.6f %14.6f" % (k, smax, total_s, bmax, total_E))
    print("    ⇒ 6 步累计路程 %.4f（= %.2f 倍弦长），累计预算 %.4f"
          % (total_s, total_s / chord, total_E))
