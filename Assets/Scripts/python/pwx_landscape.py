# -*- coding: utf-8 -*-
"""验：同一组 (q1,q2) 下，E₂(a) 在球面上的地貌

要回答三件事：
  ① 全局最低点是否唯一、在哪、E 值多少
  ② 从不同起点做黎曼下降，会不会停到不同的局部极小
  ③ 那些局部极小的 E 是否【恒为 0】（还是只是打印成了 0.00000）

运行: python pwx_landscape.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections, bend_energy

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
RES = nz([0.6, 0.3, 0.74])


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


# ── 固定一组 (q1, q2)：直接做 2、3 两步（Vss1 + 求交）
s = vss1(V3, RES, ZL)
arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
roots, status = find_intersections(arc1, s["v_c"], s["v_c1"])
j1, j2 = arc1["P"](roots[0]), arc1["P"](roots[1])
print("弦 (q1, q2) = 交接处：")
print("  q1 = %s" % np.array2string(j1, precision=6))
print("  q2 = %s" % np.array2string(j2, precision=6))
print("  |q2−q1| = %.8f   求交状态 = %s" % (np.linalg.norm(j2 - j1), status))
print()


def E2(a):
    arc = make_arc(a, j1, j2)
    if arc is None or not math.isfinite(arc["k"]):
        return float("inf"), None
    return bend_energy(arc), arc


# ═══════════════════════════════ ① 全局地貌
print("=" * 92)
print("① 全局地貌：在 |a| = %.2f 的球面上扫 E₂(a)" % SCALE)
print("=" * 92)
rng = np.random.default_rng(3)
best = (float("inf"), None)
N = 40000
for _ in range(N):
    d = nz(rng.normal(size=3))
    e, _a = E2(d * SCALE)
    if e < best[0]:
        best = (e, d * SCALE)
print("  随机扫 %d 个方向：E_min = %.10e" % (N, best[0]))
print("  对应锚点 = %s   |a| = %.6f" % (np.array2string(best[1], precision=6),
                                       np.linalg.norm(best[1])))
print()

# ═══════════════════════════════ ② 多起点黎曼下降
print("=" * 92)
print("② 从 40 个不同起点做黎曼梯度下降，看停在哪")
print("=" * 92)


def riemann(start, iters=1500, step0=0.2, tol=1e-13):
    u = nz(start)
    cur = E2(u * SCALE)[0]
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-6
        d1 = (E2(nz(u + h * t1) * SCALE)[0] - E2(nz(u - h * t1) * SCALE)[0]) / (2 * h)
        d2 = (E2(nz(u + h * t2) * SCALE)[0] - E2(nz(u - h * t2) * SCALE)[0]) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < tol:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = step0, 0.0
        for _k in range(40):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            if E2(cand * SCALE)[0] < cur - 1e-16:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = E2(u * SCALE)[0]
    return u * SCALE, cur


rows = []
for k in range(40):
    d = nz(rng.normal(size=3))
    a, e = riemann(d)
    rows.append((e, a, d))

rows.sort(key=lambda r: r[0])
print("  %4s %18s %16s %14s" % ("#", "E₂(落点)", "落点坐标", "|a|"))
for i, (e, a, d) in enumerate(rows[:12]):
    print("  %4d %18.10e %16s %14.6f"
          % (i, e, np.array2string(a, precision=5), np.linalg.norm(a)))
print("  ...")
for i, (e, a, d) in enumerate(rows[-4:]):
    print("  %4d %18.10e %16s %14.6f"
          % (len(rows) - 4 + i, e, np.array2string(a, precision=5), np.linalg.norm(a)))
print()
print("  40 个落点的 E 值：min = %.10e   max = %.10e   极差 = %.3e"
      % (rows[0][0], rows[-1][0], rows[-1][0] - rows[0][0]))
print()

# 把落点聚类（按夹角 5° 归并），看有几个不同的极小
clusters = []
for e, a, d in rows:
    placed = False
    for c in clusters:
        if math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(c[0]))))))) < 5.0:
            c[1].append((e, a))
            placed = True
            break
    if not placed:
        clusters.append((a, [(e, a)]))
print("  按 5° 聚类：共 %d 个不同的落点簇" % len(clusters))
print("  %4s %6s %20s %20s %16s" % ("簇", "个数", "E 最小值", "E 最大值", "簇内极差"))
for i, (rep, mem) in enumerate(sorted(clusters, key=lambda c: min(m[0] for m in c[1]))):
    es = [m[0] for m in mem]
    print("  %4d %6d %20.10e %20.10e %16.3e" % (i, len(mem), min(es), max(es), max(es) - min(es)))
print()

# ③ E=0 是真的 0 吗？
print("=" * 92)
print("③ 那些「E = 0」是真的 0，还是打印/精度问题？")
print("=" * 92)
print("  逐个高精度打印各簇最小点的 E：")
for i, (rep, mem) in enumerate(sorted(clusters, key=lambda c: min(m[0] for m in c[1]))):
    e, a = min(mem, key=lambda m: m[0])
    arc = make_arc(a, j1, j2)
    vA, vB, Z, k = arc["vA"], arc["vB"], arc["Z"], arc["k"]
    print("    簇 %d: E = %+.18e   k = %+.8f   vA = %+.8f  vB = %+.8f  Z = %.8f"
          % (i, e, k, vA, vB, Z))
    print("            E 是否 < 0 ? %s   |E| < 1e-15 ? %s"
          % (e < 0, abs(e) < 1e-15))
print()
print("  E 的闭式 = F(vB) − F(vA)，F(v) = k²v(3+2k²v²)/(3(1+k²v²)^{3/2})")
print("  ⇒ E 是【两个同号函数值之差】，可以精确为 0（当 vA、vB 关于极点对称、或 v 极小时）。")
print("     所以「局部极小 E = 0」在数学上是可能的真值，不是打印造成的。")
