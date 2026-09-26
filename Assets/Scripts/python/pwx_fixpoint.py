# -*- coding: utf-8 -*-
"""问：把黎曼下降的落点【再当起点】喂回去，还会不会有解？会不会动？

测四件事：
  A  迭代不动性：a0 → a1 → a2 → …，看 |Δa|、E、Z、k 是否收敛（幂等）
  B  "有解"是否保持：每一轮 make_arc 是否成功、是否触发守卫
  C  不同起点的落点，互相作为起点时是否稳定（互喂）
  D  未收敛时用【更长迭代】再跑，落点是否继续漂（说明不是真不动点）

运行: python pwx_fixpoint.py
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


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def chord(res, v3=V3, zLength=ZL):
    s = vss1(nz(v3), res, zLength)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, st = find_intersections(arc1, s["v_c"], s["v_c1"])
    if st in ("ok", "tangent") and len(roots) >= 2:
        return arc1["P"](roots[0]), arc1["P"](roots[1]), False
    return s["v_c"], s["v_c1"], True


Q1, Q2, deg = chord(nz([0.6, 0.3, 0.74]))
print("弦：|q2−q1| = %.8f   降级 = %s    d̂ = %s"
      % (np.linalg.norm(Q2 - Q1), deg, np.array2string(nz(Q2 - Q1), precision=6)))


def geom(a):
    arc = make_arc(a, Q1, Q2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"],
                span=abs(arc["vB"] - arc["vA"]), alpha=arc["alpha"])


def riemann(a0, scale=SCALE, iters=3000, step0=0.15, tol=1e-15, record=False):
    u = nz(a0)
    g = geom(u * scale)
    cur = g["E"] if g else float("inf")
    hist = [u] if record else None
    used = 0
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-6

        def f(x):
            gg = geom(x * scale)
            return gg["E"] if gg else float("inf")

        d1 = (f(nz(u + h * t1)) - f(nz(u - h * t1))) / (2 * h)
        d2 = (f(nz(u + h * t2)) - f(nz(u - h * t2))) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < tol:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = step0, 0.0
        for _k in range(60):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            if f(cand) < cur - 1e-20:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = f(u)
        used += 1
        if record:
            hist.append(u)
    return u * scale, cur, used, hist


# ═══════════════════════════════ A 迭代不动性
print()
print("=" * 100)
print("A  从随机起点下降，然后把落点【再当起点】反复喂回去")
print("=" * 100)
rng = np.random.default_rng(7)
for tag in ("随机起点#1", "随机起点#2"):
    d = nz(rng.normal(size=3))
    a = d * SCALE
    print()
    print("  【%s】" % tag)
    print("  %3s %16s %14s %14s %14s %10s %10s" %
          ("轮", "E", "|Δa|", "Z", "k", "弧可构造", "迭代数"))
    prev = a
    for it in range(6):
        aa, e, used, _ = riemann(prev)
        g = geom(aa)
        if g is None:
            print("  %3d %16s %14.3e %14s %14s %10s %10d"
                  % (it, "None", np.linalg.norm(aa - prev), "—", "—", "否", used))
            prev = aa
            continue
        print("  %3d %16.6e %14.3e %14.3e %14.3e %10s %10d"
              % (it, g["E"], np.linalg.norm(aa - prev), g["Z"], g["k"], "是", used))
        prev = aa

# ═══════════════════════════════ B 落点是否触发守卫
print()
print("=" * 100)
print("B  各轮落点自己做构造时，触发哪个出口")
print("=" * 100)
a = nz(rng.normal(size=3)) * SCALE
for it in range(5):
    aa, e, used, _ = riemann(a)
    arc = make_arc(aa, Q1, Q2)
    ok = arc is not None
    print("  第 %d 轮：make_arc %s" % (it, "OK" if ok else "None"))
    if not ok:
        na = float(np.linalg.norm(aa))
        dd = Q2 - Q1
        e1 = aa / na if na > 1e-300 else np.zeros(3)
        pp = dd - float(np.dot(dd, e1)) * e1
        ne = float(np.linalg.norm(pp))
        print("       na = %.6e   |perp| = %.6e" % (na, ne))
    a = aa
print()

# ═══════════════════════════════ C 互喂
print("=" * 100)
print("C  不同起点的落点【互相作为起点】：是否还在原地")
print("=" * 100)
starts = [nz(rng.normal(size=3)) for _ in range(6)]
land = []
for d in starts:
    aa, e, _, _ = riemann(d * SCALE)
    gg = geom(aa)
    land.append((aa, e, gg))
print("  %3s %16s %14s %14s %14s" % ("#", "E", "Z", "k", "判定"))
for i, (aa, e, gg) in enumerate(land):
    if gg is None:
        print("  %3d %16.6e %14s %14s %14s" % (i, e, "—", "—", "弧不可构造"))
        continue
    v = "退化(Z→0)" if gg["Z"] < 1e-3 else ("退化(k→0)" if abs(gg["k"]) < 1e-3 else "真弧")
    print("  %3d %16.6e %14.3e %14.3e %14s" % (i, gg["E"], gg["Z"], gg["k"], v))
print()
print("  互喂矩阵：把第 i 个落点当起点，会落到第 j 个落点吗")
print("  %4s %s" % ("", " ".join("%6d" % j for j in range(len(land)))))
for i, (aa, e, gg) in enumerate(land):
    row = []
    for j, (bb, e2, g2) in enumerate(land):
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(aa), nz(bb)))))))
        row.append("%6.1f" % ang)
    print("  %4d %s" % (i, " ".join(row)))
print("  （表里是两两夹角，单位度；对角线 0 表示落在自己上）")
print()

# ═══════════════════════════════ D 长迭代
print("=" * 100)
print("D  用更长迭代/更小步长重跑落点，看是否还在漂")
print("=" * 100)
aa0, e0, used0, _ = riemann(starts[0] * SCALE, iters=3000)
print("  %-28s %16s %14s %14s %8s" % ("配置", "E", "Z", "k", "迭代数"))
for iters, step0 in ((3000, 0.15), (20000, 0.15), (20000, 0.05), (20000, 0.02),
                     (50000, 0.01)):
    aa, e, used, _ = riemann(starts[0] * SCALE, iters=iters, step0=step0, tol=1e-16)
    gg = geom(aa)
    if gg is None:
        print("  %-28s %16.6e %14s %14s %8d" % ("iters=%d step=%.2f" % (iters, step0), e, "—", "—", used))
    else:
        print("  %-28s %16.6e %14.3e %14.3e %8d"
              % ("iters=%d step=%.2f" % (iters, step0), gg["E"], gg["Z"], gg["k"], used))
print()
print("  ⇒ 若 E 随迭代/步长继续变小、Z/k 继续变 → 落点不是真不动点，是被步长卡住的近似。")
