# -*- coding: utf-8 -*-
"""问：E→0 的坍缩解，在球面上的位置统一吗？全局最低点是恒定的吗？

分三件独立的事测：
  M1  退化集的结构：把球面按 (Z, k) 分类，看 Z→0 / k→0 各落在什么流形上
  M2  多起点下降：落点簇有几个、E 是否都≈0、Z/k 各是多少
  M3  变 (q1,q2)：把弦整体旋转，看退化集与全局最低点怎么跟着动

运行: python pwx_collapse.py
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


def rot_about(p, axis, rad):
    u = nz(p)
    a = nz(axis)
    c, s = math.cos(rad), math.sin(rad)
    return nz(u * c + np.cross(a, u) * s + a * float(np.dot(a, u)) * (1 - c))


def chord_from(v3, res, zLength=ZL):
    """用 Vss1 + 求交取一组 (q1, q2)"""
    s = vss1(nz(v3), res, zLength)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, status = find_intersections(arc1, s["v_c"], s["v_c1"])
    if status in ("ok", "tangent") and len(roots) >= 2:
        return arc1["P"](roots[0]), arc1["P"](roots[1]), False
    return s["v_c"], s["v_c1"], True


def geom(a, q1, q2):
    arc = make_arc(a, q1, q2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"],
                vA=arc["vA"], vB=arc["vB"], span=abs(arc["vB"] - arc["vA"]),
                alpha=arc["alpha"])


def riemann(a0, q1, q2, scale=SCALE, iters=3000, step0=0.15, tol=1e-14):
    u = nz(a0)
    g = geom(u * scale, q1, q2)
    cur = g["E"] if g else float("inf")
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-6
        f = lambda x: (geom(x * scale, q1, q2) or {"E": float("inf")})["E"]
        d1 = (f(nz(u + h * t1)) - f(nz(u - h * t1))) / (2 * h)
        d2 = (f(nz(u + h * t2)) - f(nz(u - h * t2))) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < tol:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = step0, 0.0
        for _k in range(50):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            e = f(cand)
            if e < cur - 1e-18:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = f(u)
    return u, cur


Q1, Q2, deg = chord_from(V3, nz([0.6, 0.3, 0.74]))
print("=" * 100)
print("基准弦： q1 = %s" % np.array2string(Q1, precision=6))
print("         q2 = %s   |q2−q1| = %.8f   降级 = %s"
      % (np.array2string(Q2, precision=6), np.linalg.norm(Q2 - Q1), deg))
d_hat = nz(Q2 - Q1)
mid = 0.5 * (Q1 + Q2)
n_hat = nz(mid)
print("  弦方向 d̂ = %s" % np.array2string(d_hat, precision=6))
print("  弦中点方向 n̂ = %s   |中点| = %.6f" % (np.array2string(n_hat, precision=6),
                                              np.linalg.norm(mid)))

# ═════════════════════════════ M1 退化集结构
print()
print("=" * 100)
print("M1  退化集在哪：Z 与 k 作为球面位置的函数")
print("=" * 100)

# 理论：Z = 0 ⟺ 锚点方向 ⟂ 弦平面 …… 实际上 Z = ½|d − (d·ê1)ê1|，ê1 = â
#       ⇒ Z = 0 ⟺ d ∥ â  ⇒ 锚点与弦方向平行（两个点：±d̂）
for tag, a in (("+d̂（沿弦方向）", nz(d_hat)),
               ("−d̂（反向）", nz(-d_hat)),
               ("n̂（弦中点方向）", nz(n_hat)),
               ("与 d̂ 垂直的任意方向", nz(np.cross(d_hat, n_hat)))):
    g = geom(a * SCALE, Q1, Q2)
    if g is None:
        print("  锚点 = %-20s  ** make_arc 返回 None ⇒ 弧无法构造（perp = 0, Z = 0）**" % tag)
    else:
        print("  锚点 = %-20s  Z = %.6e   k = %+.6e   E = %.6e"
              % (tag, g["Z"], g["k"], g["E"]))
print()
print("  理论：Z = ½|d − (d·â)â|，d = q2−q1 ⇒ **Z = 0 ⟺ â ∥ d̂**")
print("        ⇒ 坍缩成直线（Z→0）的点只有【两个】：±d̂ 方向。")
print()

# k→0 的那一族：沿垂直大圆扫，看 k 在哪些地方过零
perp = nz(np.cross(d_hat, n_hat))
print("  沿【与 d̂ 垂直的大圆】扫 k（这族里 Z 不为 0，是 k→0 的坍缩）：")
print("  %10s %16s %16s %16s" % ("参数角°", "Z", "k", "E"))
kzero = []
for i in range(0, 360, 15):
    th = math.radians(i)
    a = nz(math.cos(th) * n_hat + math.sin(th) * perp)
    g = geom(a * SCALE, Q1, Q2)
    if g is None:
        print("  %10.0f %16s %16s %16s   ← 弧无法构造" % (i, "None", "None", "None"))
        kzero.append(i)
        continue
    print("  %10.0f %16.6e %16.6e %16.6e" % (i, g["Z"], g["k"], g["E"]))
    if abs(g["k"]) < 1e-3:
        kzero.append(i)
print("  ⇒ |k| < 1e-3 的参数角：%s" % (kzero if kzero else "无"))
print()

# ═════════════════════════════ M2 多起点
print("=" * 100)
print("M2  60 个随机起点的落点簇（判退化：Z < 1e-3 或 |k| < 1e-3）")
print("=" * 100)
rng = np.random.default_rng(11)
rows = []
for _ in range(60):
    d = nz(rng.normal(size=3))
    a, e = riemann(d, Q1, Q2)
    g = geom(a * SCALE, Q1, Q2)
    if g is None:
        g = dict(E=e, Z=0.0, k=float("nan"), vA=0.0, vB=0.0, span=0.0,
                 alpha=float("nan"))
    rows.append((e, a, g))

clusters = []
for e, a, g in rows:
    hit = None
    for c in clusters:
        if math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(c["rep"]))))))) < 5.0:
            hit = c
            break
    if hit is None:
        clusters.append(dict(rep=a, mem=[(e, a, g)]))
    else:
        hit["mem"].append((e, a, g))

print("  共 %d 个落点簇" % len(clusters))
print("  %3s %4s %16s %12s %14s %14s %10s" %
      ("簇", "个数", "E", "Z", "k", "落点坐标", "判定"))
for i, c in enumerate(sorted(clusters, key=lambda c: min(m[0] for m in c["mem"]))):
    e, a, g = min(c["mem"], key=lambda m: m[0])
    if g["Z"] < 1e-3:
        verdict = "退化(Z→0)"
    elif abs(g["k"]) < 1e-3:
        verdict = "退化(k→0)"
    else:
        verdict = "真弧"
    print("  %3d %4d %16.6e %12.3e %14.3e %14s %10s"
          % (i, len(c["mem"]), e, g["Z"], g["k"],
             np.array2string(a, precision=4), verdict))
print()

# 落点与 ±d̂ 的夹角（看 Z→0 的那几个是不是真的落在 ±d̂ 上）
print("  各簇落点与 ±d̂ / n̂ 的夹角（验证退化点位置）：")
print("  %3s %14s %14s %14s" % ("簇", "∠(a, +d̂)°", "∠(a, −d̂)°", "∠(a, n̂)°"))
for i, c in enumerate(sorted(clusters, key=lambda c: min(m[0] for m in c["mem"]))):
    e, a, g = min(c["mem"], key=lambda m: m[0])
    def adeg(x, y):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(x), nz(y)))))))
    print("  %3d %14.2f %14.2f %14.2f" % (i, adeg(a, d_hat), adeg(a, -d_hat), adeg(a, n_hat)))
print()

# ═════════════════════════════ M3 变弦
print("=" * 100)
print("M3  把弦整体旋转：退化点与全局最低点怎么跟着动")
print("=" * 100)
ax = nz(np.cross(d_hat, n_hat))
print("  %10s %26s %26s %16s" % ("转角°", "理论 Z→0 点 (+d̂')", "实测最优落点", "E_min"))
for deg_r in (0, 30, 60, 90):
    th = math.radians(deg_r)
    q1r = rot_about(Q1 - mid, ax, th) * np.linalg.norm(Q1 - mid) + rot_about(mid, ax, th)
    # 更简单：整体绕 ax 转
    q1r = rot_about(Q1, ax, th) * np.linalg.norm(Q1)
    q2r = rot_about(Q2, ax, th) * np.linalg.norm(Q2)
    d_hat_r = nz(q2r - q1r)
    pred = nz(d_hat_r)
    # 实测：多起点找最小
    best = (float("inf"), None)
    for _ in range(300):
        d = nz(rng.normal(size=3))
        a, e = riemann(d, q1r, q2r, iters=1200)
        if e < best[0]:
            best = (e, a)
    def adeg(x, y):
        return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(x), nz(y)))))))
    g = geom(best[1] * SCALE, q1r, q2r)
    gz = g["Z"] if g else 0.0
    gk = g["k"] if g else float("nan")
    print("  %10.0f %26s %26s %16.6e   ∠(落点,+d')=%.2f  Z=%.2e  k=%.2e"
          % (deg_r, np.array2string(pred, precision=4),
             np.array2string(best[1], precision=4), best[0],
             adeg(best[1], d_hat_r), gz, gk))
print()
print("  ⇒ 预测：退化点跟着 d̂ 一起转（因为 Z=0 ⟺ â ∥ d̂）。")
print("     实测最优落点是否落在 +d̂' 上，看最后一列。")
