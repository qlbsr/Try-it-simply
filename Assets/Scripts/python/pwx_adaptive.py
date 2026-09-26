# -*- coding: utf-8 -*-
"""自适应步长到底能自适到什么程度？哪些旋钮消失、哪些必然留下？

测：
  V1  一阶自适应（线搜首极小）：h0 是否还需要手调
  V2  二阶自适应（黎曼牛顿 + 阻尼线搜）：h0 是否还需要手调
  V3  两者在不同【起点】上的落点一致性（是否落到同一个点）
  V4  剩下的必需旋钮：Hessian 条件数 / 退化度 沿轨道怎么变
  V5  自适应能消掉"步长"这个旋钮，但能不能消掉"落点分散"？

运行: python pwx_adaptive.py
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


def ginfo(a):
    arc = make_arc(a, Q1, Q2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"])


_cache = {}


def Eu_of(u):
    key = (round(float(u[0]), 14), round(float(u[1]), 14), round(float(u[2]), 14))
    v = _cache.get(key)
    if v is None:
        g = ginfo(np.asarray(u) * SCALE)
        v = g["E"] if g else float("inf")
        _cache[key] = v
    return v


def grad_hess(u, eps=1e-4, fd=1e-6):
    """切平面上的梯度与 2x2 Hessian"""
    d1, d2, t1, t2 = _gh(u, fd)
    H = np.zeros((2, 2))
    dirs = [t1, t2]
    for i in range(2):
        for j in range(2):
            fpp = Eu_of(nz(u + eps * dirs[i] + eps * dirs[j]))
            fpm = Eu_of(nz(u + eps * dirs[i] - eps * dirs[j]))
            fmp = Eu_of(nz(u - eps * dirs[i] + eps * dirs[j]))
            fmm = Eu_of(nz(u - eps * dirs[i] - eps * dirs[j]))
            H[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
    return np.array([d1, d2]), H, t1, t2


def _gh(u, h):
    d1_, d2_, t1_, t2_ = tangent_basis(u), None, None, None
    t1_, t2_ = d1_
    d1 = (Eu_of(nz(u + h * t1_)) - Eu_of(nz(u - h * t1_))) / (2 * h)
    d2 = (Eu_of(nz(u + h * t2_)) - Eu_of(nz(u - h * t2_))) / (2 * h)
    return d1, d2, t1_, t2_


def first_local_min(u, ghat, hcap, n=401):
    """沿大圆找【第一个】局部极小（不用全局搜索）"""
    ss = np.linspace(0.0, hcap, n)
    vals = np.array([Eu_of(nz(math.cos(s) * u + math.sin(s) * ghat)) for s in ss])
    for i in range(1, len(ss) - 1):
        if vals[i] <= vals[i - 1] and vals[i] <= vals[i + 1]:
            lo, hi = ss[i - 1], ss[i + 1]
            for _ in range(50):
                m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
                if Eu_of(nz(math.cos(m1) * u + math.sin(m1) * ghat)) < \
                   Eu_of(nz(math.cos(m2) * u + math.sin(m2) * ghat)):
                    hi = m2
                else:
                    lo = m1
            return 0.5 * (lo + hi)
    return float("nan")


def desc_first_order(start, h0=0.25, iters=3000, hcap=1.2):
    """一阶 + 线搜首极小 + 动态 hcap（hcap 固定以避免引入新旋钮）"""
    u = nz(start)
    cur = Eu_of(u)
    used = 0
    for _ in range(iters):
        d1, d2, t1, t2 = _gh(u, 1e-6)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < 1e-16:
            break
        ghat = nz(-(d1 * t1 + d2 * t2))
        s = first_local_min(u, ghat, hcap)
        if not math.isfinite(s) or s <= 0:
            break
        e_new = Eu_of(nz(math.cos(s) * u + math.sin(s) * ghat))
        if not (e_new < cur):
            break
        u = nz(math.cos(s) * u + math.sin(s) * ghat)
        cur = e_new
        used += 1
    return u, cur, used


def desc_newton(start, lam0=1e-10, iters=3000, hcap=1.2, maxalpha=1.0):
    """二阶：黎曼牛顿 + 阻尼线搜（H + λI 正则；α 只做回溯）"""
    u = nz(start)
    cur = Eu_of(u)
    used = 0
    conds = []
    for _ in range(iters):
        gr, H, t1, t2 = grad_hess(u)
        gn = float(np.linalg.norm(gr))
        if not math.isfinite(gn) or gn < 1e-16:
            break
        ev = np.linalg.eigvalsh(H)
        conds.append(abs(ev[-1]) / max(abs(ev[0]), 1e-300))
        lam = lam0
        for _try in range(40):                     # 正则化直到可解且下降
            Hr = H + lam * np.eye(2) * max(abs(ev[-1]), 1e-30)
            try:
                d = np.linalg.solve(Hr, -gr)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            dn = float(np.linalg.norm(d))
            if not math.isfinite(dn) or dn < 1e-30:
                lam *= 10
                continue
            ghat = nz((d[0] * t1 + d[1] * t2))
            s_ref = min(dn, hcap)
            s = first_local_min(u, ghat, max(s_ref * 2.0, 1e-9))
            if not math.isfinite(s) or s <= 0:
                s = s_ref * 0.5
            if s > hcap:
                s = hcap
            e_new = Eu_of(nz(math.cos(s) * u + math.sin(s) * ghat))
            if e_new < cur:
                u = nz(math.cos(s) * u + math.sin(s) * ghat)
                cur = e_new
                used += 1
                break
            lam *= 10
        else:
            break
    return u, cur, used, conds


print("=" * 100)
print("V1/V2  一阶 vs 二阶：还需要手调 h0 吗")
print("=" * 100)
rng = np.random.default_rng(5)
START = nz(rng.normal(size=3))
print("  起点 = %s   E = %.6e" % (np.array2string(START, precision=6), Eu_of(START)))
print()
print("  %-10s %8s %18s %14s %14s %10s %14s" %
      ("方法", "h0/lam0", "E", "Z", "k", "迭代数", "落点"))
refA = refB = None
for tag, fn, vals in (("一阶线搜", desc_first_order, (0.4, 0.25, 0.1, 0.05, 0.02)),
                      ("二阶牛顿", desc_newton, (1e-2, 1e-6, 1e-10, 1e-14))):
    for v in vals:
        if tag == "一阶线搜":
            u, e, used = fn(START, h0=v)
        else:
            u, e, used, _ = fn(START, lam0=v)
        g = ginfo(u * SCALE)
        if tag == "一阶线搜":
            if refA is None:
                refA = u
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(u), nz(refA)))))))
        else:
            if refB is None:
                refB = u
            ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(u), nz(refB)))))))
        if g is None:
            print("  %-10s %8.1e %18s %14s %14s %10d %14s" % (tag, v, "None", "—", "—", used, "—"))
        else:
            print("  %-10s %8.1e %18.6e %14.3e %14.3e %10d  ∠首=%6.2f°"
                  % (tag, v, g["E"], g["Z"], g["k"], used, ang))
    print()

print("=" * 100)
print("V3  多个起点：两种方法的落点是否收敛到同一个点")
print("=" * 100)
starts = [nz(rng.normal(size=3)) for _ in range(8)]
print("  %-10s %-14s %-14s %-14s %s" % ("方法", "落点两两最大夹角", "E 的极差", "Z 的极差", "k 的极差"))
for tag, fn in (("一阶线搜", lambda s: desc_first_order(s)[:2]),
                ("二阶牛顿", lambda s: desc_newton(s)[:2])):
    lands = []
    for d in starts:
        u, e = fn(d)
        lands.append((u, e, ginfo(u * SCALE)))
    mus = [l[0] for l in lands]
    mx = 0.0
    for i in range(len(mus)):
        for j in range(i + 1, len(mus)):
            mx = max(mx, math.degrees(math.acos(
                max(-1.0, min(1.0, float(np.dot(nz(mus[i]), nz(mus[j]))))))))
    Es = [l[1] for l in lands]
    Zs = [l[2]["Z"] for l in lands if l[2]]
    Ks = [abs(l[2]["k"]) for l in lands if l[2]]
    print("  %-10s %-14.2f %-14.3e %-14.3e %.3e"
          % (tag, mx, max(Es) - min(Es), max(Zs) - min(Zs) if Zs else float("nan"),
             max(Ks) - min(Ks) if Ks else float("nan")))
print()

print("=" * 100)
print("V4  沿轨道的退化度：哪些旋钮是【目标函数】逼出来的，不是步长问题")
print("=" * 100)
u = nz(START)
print("  %4s %14s %14s %14s %16s" % ("步", "E", "Z", "|k|", "Hess 条件数"))
cur = Eu_of(u)
for i in range(8):
    gr, H, t1, t2 = grad_hess(u)
    ev = np.linalg.eigvalsh(H)
    g = ginfo(u * SCALE)
    if g is None:
        break
    print("  %4d %14.4e %14.4e %14.4e %16.2e"
          % (i, g["E"], g["Z"], abs(g["k"]), abs(ev[-1]) / max(abs(ev[0]), 1e-300)))
    gn = float(np.linalg.norm(gr))
    if gn < 1e-16:
        break
    ghat = nz(-(gr[0] * t1 + gr[1] * t2))
    s = first_local_min(u, ghat, 1.2)
    if not math.isfinite(s) or s <= 0:
        break
    u = nz(math.cos(s) * u + math.sin(s) * ghat)
print()
print("  ⇒ 若 Z 或 |k| 沿轨道一路掉到 1e-7 量级，说明落点是【退化解】——")
print("     那是目标函数的下确界在拉你，不是步长没调好。")
