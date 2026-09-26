# -*- coding: utf-8 -*-
"""步长该怎么定义：越细越好，还是与抛物线几何有关？

三件事：
  S1  固定步长扫描：同一非退化起点，只改 step0，落点是否一致（步长无关性）
  S2  线搜步长：用 hMax/黄金分割求最优步长（scale-free），落点是否与 h0 无关
  S3  几何标度：从抛物线的局部量算一个"自然步长"，与 S2 的最优步长对比
     候选： h ~ 1/|k| （顶点曲率半径）
            h ~ Z   （半弦长）
            h ~ 1/√|∇²E|  （能量沿测地线的二阶导）

运行: python pwx_stepsize.py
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


s0 = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
a1 = make_arc(s0["V"], s0["V_A"], s0["V_D"])
roots, _ = find_intersections(a1, s0["v_c"], s0["v_c1"])
Q1, Q2 = a1["P"](roots[0]), a1["P"](roots[1])
print("弦 |q2−q1| = %.8f" % np.linalg.norm(Q2 - Q1))


def geom(a):
    arc = make_arc(a, Q1, Q2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"], alpha=arc["alpha"],
                span=abs(arc["vB"] - arc["vA"]), vA=arc["vA"], vB=arc["vB"])


def Eof(a):
    g = geom(a)
    return g["E"] if g else float("inf")


def grad(u, scale=SCALE):
    t1, t2 = tangent_basis(u)
    h = 1e-6
    d1 = (Eof(nz(u + h * t1) * scale) - Eof(nz(u - h * t1) * scale)) / (2 * h)
    d2 = (Eof(nz(u + h * t2) * scale) - Eof(nz(u - h * t2) * scale)) / (2 * h)
    return d1, d2, t1, t2


# ═════════════════════════════ S1 固定步长扫描
print()
print("=" * 100)
print("S1  固定步长：同一非退化起点，只改 step0")
print("=" * 100)
START = nz([-1.0930, 0.1574, 0.7047])       # 上一轮的真弧簇附近（非退化）


def descend_fixed(start, step0, iters=4000, tol=1e-15):
    u = nz(start)
    cur = Eof(u * SCALE)
    used = 0
    for _ in range(iters):
        if not math.isfinite(cur):
            break
        d1, d2, t1, t2 = grad(u)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < tol:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = step0, 0.0
        for _k in range(80):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            if Eof(cand * SCALE) < cur - 1e-24:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = Eof(u * SCALE)
        used += 1
    return u, cur, used


print("  起点 = %s   E = %.8f" % (np.array2string(nz(START), precision=6), Eof(START * SCALE)))
print()
print("  %10s %18s %14s %14s %10s %14s" %
      ("step0", "E", "Z", "k", "迭代数", "落点"))
base = None
for st0 in (0.30, 0.20, 0.15, 0.10, 0.05, 0.02, 0.01, 0.005):
    u, e, used = descend_fixed(START, st0)
    g = geom(u * SCALE)
    if base is None:
        base = u
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(u), nz(base)))))))
    if g is None:
        print("  %10.3f %18s %14s %14s %10d %14s" % (st0, "None", "—", "—", used, "弧不可构造"))
    else:
        print("  %10.3f %18.6e %14.3e %14.3e %10d  ∠首轮=%6.2f°"
              % (st0, g["E"], g["Z"], g["k"], used, ang))
print()

# ═════════════════════════════ S2 线搜步长
print("=" * 100)
print("S2  线搜步长（黄金分割求该方向的最优步长）：落点是否与 h0 无关")
print("=" * 100)


def descend_linesearch(start, h0=0.25, iters=4000, tol=1e-15, grow=1.0):
    """每步：方向 = 负梯度；步长 = 沿该大圆的黄金分割最优（不是折半接受）"""
    u = nz(start)
    cur = Eof(u * SCALE)
    used = 0
    hs = []
    for _ in range(iters):
        d1, d2, t1, t2 = grad(u)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < tol:
            break
        gh = nz(-(d1 * t1 + d2 * t2))

        def oncircle(s):
            return Eof(nz(math.cos(s) * u + math.sin(s) * gh) * SCALE)

        hMax = min(2.0 * h0 * grow, math.pi)
        a, b = 0.0, hMax
        m1, m2 = a + 0.382 * (b - a), a + 0.618 * (b - a)
        f1, f2 = oncircle(m1), oncircle(m2)
        for _k in range(60):
            if f1 < f2:
                b, m2, f2 = m2, m1, f1
                m1 = a + 0.382 * (b - a)
                f1 = oncircle(m1)
            else:
                a, m1, f1 = m1, m2, f2
                m2 = a + 0.618 * (b - a)
                f2 = oncircle(m2)
        s_opt = 0.5 * (a + b)
        e_new = oncircle(s_opt)
        if not (e_new < cur - 1e-24):
            break
        u = nz(math.cos(s_opt) * u + math.sin(s_opt) * gh)
        cur = e_new
        hs.append(s_opt)
        h0 = s_opt
        used += 1
    return u, cur, used, hs


print("  %10s %18s %14s %14s %10s %14s" %
      ("h0", "E", "Z", "k", "迭代数", "最优步长中位"))
base2 = None
res2 = {}
for h0 in (0.5, 0.25, 0.1, 0.05, 0.02, 0.01):
    u, e, used, hs = descend_linesearch(START, h0)
    g = geom(u * SCALE)
    res2[h0] = u
    if base2 is None:
        base2 = u
    ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(u), nz(base2)))))))
    med = float(np.median(hs)) if hs else float("nan")
    if g is None:
        print("  %10.3f %18s %14s %14s %10d %14s" % (h0, "None", "—", "—", used, "—"))
    else:
        print("  %10.3f %18.6e %14.3e %14.3e %10d %14.6f  ∠=%6.2f°"
              % (h0, g["E"], g["Z"], g["k"], used, med, ang))
print("  （∠ 是相对 h0=0.5 那个落点的夹角；全 0 说明线搜版【步长无关】）")
print()

# ═════════════════════════════ S3 几何自然步长
print("=" * 100)
print("S3  抛物线几何给出的『自然步长』 vs 线搜实测的最优步长")
print("=" * 100)
print("  %16s %12s %12s %14s %14s %14s %14s" %
      ("位置", "E", "Z", "k", "1/|k|", "Z", "1/√|∇²E|"))
u = nz(START)
for i in range(8):
    g = geom(u * SCALE)
    d1, d2, t1, t2 = grad(u)
    gn = math.hypot(d1, d2)
    if g is None or gn < 1e-14:
        break
    gh = nz(-(d1 * t1 + d2 * t2))
    # 沿该方向 E(s) 的二阶导 → 曲率尺度
    h = 1e-4

    def oncircle(s):
        return Eof(nz(math.cos(s) * u + math.sin(s) * gh) * SCALE)

    e0 = oncircle(0.0)
    e_p = oncircle(h)
    e_m = oncircle(-h)
    d2E = (e_p - 2 * e0 + e_m) / (h * h)
    curv_scale = (1.0 / math.sqrt(abs(d2E))) if d2E > 1e-300 else float("inf")
    inv_k = 1.0 / abs(g["k"]) if abs(g["k"]) > 1e-300 else float("inf")
    print("  %16s %12.4e %12.4e %14.4e %14.4e %14.4e %14.4e"
          % ("第%d步" % i, g["E"], g["Z"], g["k"], inv_k, g["Z"], curv_scale))
    # 走一步线搜
    u, e, used, hs = descend_linesearch(u * SCALE, h0=0.25, iters=1)
print()
print("  ⇒ 对比列：1/|k|（顶点曲率半径）、Z（半弦长）、1/√|∇²E|（能量的二阶尺度）")
print("     哪个与线搜实际选出的步长量级一致，哪个就是『与抛物线有关』的那个量。")
print()

# 直接并排：线搜的每一步步长 vs 该点的几何量
print("=" * 100)
print("S3b  逐步并排：线搜选出的步长 vs 该点的 1/|k| 与 Z")
print("=" * 100)
u = nz(START)
print("  %4s %14s %14s %14s %14s %14s" %
      ("步", "线搜步长", "E", "Z", "|k|", "1/|k|"))
for i in range(12):
    d1, d2, t1, t2 = grad(u)
    gn = math.hypot(d1, d2)
    if not math.isfinite(gn) or gn < 1e-15:
        break
    gh = nz(-(d1 * t1 + d2 * t2))

    def oncircle(s):
        return Eof(nz(math.cos(s) * u + math.sin(s) * gh) * SCALE)

    a, b = 0.0, math.pi
    m1, m2 = a + 0.382 * (b - a), a + 0.618 * (b - a)
    f1, f2 = oncircle(m1), oncircle(m2)
    for _k in range(60):
        if f1 < f2:
            b, m2, f2 = m2, m1, f1
            m1 = a + 0.382 * (b - a)
            f1 = oncircle(m1)
        else:
            a, m1, f1 = m1, m2, f2
            m2 = a + 0.618 * (b - a)
            f2 = oncircle(m2)
    s_opt = 0.5 * (a + b)
    g = geom(u * SCALE)
    if g is None:
        break
    print("  %4d %14.6f %14.4e %14.4e %14.4e %14.4e"
          % (i, s_opt, g["E"], g["Z"], abs(g["k"]),
             1.0 / abs(g["k"]) if abs(g["k"]) > 1e-300 else float("inf")))
    u = nz(math.cos(s_opt) * u + math.sin(s_opt) * gh)
