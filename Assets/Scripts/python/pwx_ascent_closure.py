# -*- coding: utf-8 -*-
"""验证第七点：8 个起点 → 同一个 λ 的"上升阶段" → 落点是否收敛到同一个 target？

按你的两阶段图景实现：
  阶段1 下降：early stopping（走几步就停，落点任意）
  阶段2 上升：a* = argmin_a [ U_cond(a) + λ·½|a − target|² ]

测三组：
  G0  λ = 0        （对照：纯黎曼下降，无目标约束）
  G1  λ = 1        （你问的：固定一个 λ）
  G2  λ = 1e4      （λ 很大）
以及关键点：起点是否【本来就在 target 上】（g(a0)=0？）

运行: python pwx_ascent_closure.py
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


def chord(res):
    s = vss1(V3, nz(res), ZL)
    a1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, st = find_intersections(a1, s["v_c"], s["v_c1"])
    if st in ("ok", "tangent") and len(roots) >= 2:
        return a1["P"](roots[0]), a1["P"](roots[1])
    return s["v_c"], s["v_c1"]


Q1, Q2 = chord(nz([0.6, 0.3, 0.74]))

_cache = {}


def Eu_of(u):
    key = (round(float(u[0]), 13), round(float(u[1]), 13), round(float(u[2]), 13))
    v = _cache.get(key)
    if v is None:
        arc = make_arc(np.asarray(u) * SCALE, Q1, Q2)
        v = bend_energy(arc) if arc else float("inf")
        _cache[key] = v
    return v


def ginfo(u):
    arc = make_arc(np.asarray(u) * SCALE, Q1, Q2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"])


def ascent(a0, target, lam, iters=2000, eps=1e-4):
    """阶段2：a* = argmin U_cond + λ·½|a−target|² ，球面 2 维黎曼下降"""
    tgt = np.asarray(target, dtype=float)

    def tot(u):
        d = np.asarray(u) * SCALE - tgt
        return Eu_of(u) + lam * 0.5 * float(np.dot(d, d))

    u = nz(a0)
    cur = tot(u)
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-5
        d1 = (tot(nz(u + h * t1)) - tot(nz(u - h * t1))) / (2 * h)
        d2 = (tot(nz(u + h * t2)) - tot(nz(u - h * t2))) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < 1e-14:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = 0.2, 0.0
        for _k in range(50):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            if tot(cand) < cur - 1e-18:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = tot(u)
    return u * SCALE


def adeg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(b)))))))


def descent_early(a0, steps=5):
    """阶段1：early stopping 的下降（走几步就停，落点任意）"""
    u = nz(a0)
    cur = Eu_of(u)
    for _ in range(steps):
        t1, t2 = tangent_basis(u)
        h = 1e-5
        d1 = (Eu_of(nz(u + h * t1)) - Eu_of(nz(u - h * t1))) / (2 * h)
        d2 = (Eu_of(nz(u + h * t2)) - Eu_of(nz(u - h * t2))) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < 1e-16:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = 0.2, 0.0
        for _k in range(50):
            cand = nz(math.cos(st) * u + math.sin(st) * gh)
            if Eu_of(cand) < cur - 1e-20:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = Eu_of(u)
    return u * SCALE


rng = np.random.default_rng(5)
target = SCALE * nz(rng.normal(size=3))
print("=" * 100)
print("设置")
print("=" * 100)
print("  target = %s   |target| = %.6f"
      % (np.array2string(target, precision=6), np.linalg.norm(target)))
print("  U_cond(target) = %.6e" % Eu_of(target / SCALE))
print()

# ═══════════════ 关键前置检查：起点是否本来就在 target 上？
print("=" * 100)
print("前置检查：8 个起点，各自与 target 的关系（决定『上升』是否有活干）")
print("=" * 100)
starts = [nz(rng.normal(size=3)) * SCALE for _ in range(8)]
print("  %3s %14s %14s %16s %16s" %
      ("#", "∠(a0,target)°", "|a0−target|", "E(a0)", "E(target)"))
for i, a0 in enumerate(starts):
    print("  %3d %14.4f %14.6f %16.6e %16.6e"
          % (i, adeg(a0, target), np.linalg.norm(a0 - target), Eu_of(nz(a0)), Eu_of(nz(target))))
print()

# ═══════════════ 主测：8 起点 × 同一 λ
for lam in (0.0, 1.0, 1e4):
    print("=" * 100)
    print("λ = %g   （阶段1 先 early-stop 下降 5 步，再做阶段2 上升）" % lam)
    print("=" * 100)
    print("  %3s %16s %16s %14s %14s %14s" %
          ("#", "E(阶段1落点)", "E(阶段2落点)", "∠到target°", "|Δ到target|", "Z"))
    lands = []
    for i, a0 in enumerate(starts):
        a1 = descent_early(a0, steps=5)
        a2 = ascent(a1, target, lam)
        g = ginfo(nz(a2))
        lands.append(a2)
        print("  %3d %16.4e %16.4e %14.4f %14.6f %14s"
              % (i, Eu_of(nz(a1)), Eu_of(nz(a2)) if g else float("nan"),
                 adeg(a2, target), np.linalg.norm(a2 - target),
                 "%.3e" % g["Z"] if g else "—"))
    # 落点之间的分散度
    mx = 0.0
    for i in range(len(lands)):
        for j in range(i + 1, len(lands)):
            mx = max(mx, adeg(lands[i], lands[j]))
    td = [adeg(l, target) for l in lands]
    print()
    print("  ⇒ 落点两两最大夹角 = %.4f°" % mx)
    print("     到 target 的夹角：min %.4f°  max %.4f°  极差 %.4f°"
          % (min(td), max(td), max(td) - min(td)))
    conv = mx < 1.0
    print("     %s" % ("**收敛（起点依赖被抹掉）✓**" if conv else "**不收敛（起点依赖仍在）✗**"))
    print()

# ═══════════════ λ_eff 恒等式复核
print("=" * 100)
print("λ 与落点残差的关系（复核 λ_eff ≡ scale·λ）")
print("=" * 100)
a1 = descent_early(starts[0], steps=5)
print("  %10s %16s %16s %16s" % ("λ", "E(落点)", "∠到target°", "|Δ到target|"))
for lam in (0.0, 0.01, 0.1, 1.0, 10.0, 1e2, 1e3, 1e4, 1e5):
    a2 = ascent(a1, target, lam)
    print("  %10.4g %16.6e %16.6f %16.6f"
          % (lam, Eu_of(nz(a2)), adeg(a2, target), np.linalg.norm(a2 - target)))
print()
print("  ⇒ 若残差随 λ 单调降到极小而非到 0，说明『抹掉起点依赖』需要 λ→∞，")
print("     有限 λ 只能压小残差，不能抹平 —— 这正是你要验证的点。")
