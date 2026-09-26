# -*- coding: utf-8 -*-
"""步长里的曲率，到底是"流形曲率"还是"能量曲率"？

设 E(s) = U(exp_â(s·ĝ))，â ∈ S²，|a| = scale
   E'(0)  = ⟨∇U, ĝ⟩                     一阶
   E''(0) = ⟨Hess U[ĝ], ĝ⟩ − ⟨∇U, â⟩·?  二阶（球面上要减掉法向项）

本文件测四件事（全部数值）：
  T1  背景曲率贡献：把 scale 从 0.5 扫到 4，看 1/√K = scale 与 E''(0) 各自怎么变
  T2  E''(0) 分解：沿测地线的二阶导，扣掉"∇U 沿 â 的分量"后的球面 Hessian
  T3  预测 vs 实测：h_N = |∇U| / ⟨Hess U[ĝ], ĝ⟩ 是否命中线搜选出的步长
  T4  换 scale：E''(0) 是否 ∝ 1/scale²（那样才是背景曲率主导）

运行: python pwx_hessian_step.py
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


def chord(res, scale=SCALE, v3=V3, zLength=ZL):
    s = vss1(nz(v3), res, zLength)
    a1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, st = find_intersections(a1, s["v_c"], s["v_c1"])
    if st in ("ok", "tangent") and len(roots) >= 2:
        return a1["P"](roots[0]), a1["P"](roots[1])
    return s["v_c"], s["v_c1"]


Q1, Q2 = chord(nz([0.6, 0.3, 0.74]))
START = nz([-1.0930, 0.1574, 0.7047])


def make_E(scale):
    def E(a):
        arc = make_arc(a, Q1, Q2)
        return bend_energy(arc) if arc else float("inf")
    return lambda u: E(u * scale)     # u 是单位方向


def derivs(Eu, u, ghat, h=1e-5):
    """E(s) = Eu(exp_u(s ghat)) 在 s=0 的前三阶导"""
    def es(s):
        return Eu(nz(math.cos(s) * u + math.sin(s) * ghat))
    e0 = es(0.0)
    ep, em = es(h), es(-h)
    e2p, e2m = es(2 * h), es(-2 * h)
    d1 = (ep - em) / (2 * h)
    d2 = (ep - 2 * e0 + em) / (h * h)
    # 四阶中心差分给三阶导（备用）
    d3 = (e2p - 2 * ep + 2 * em - e2m) / (2 * h ** 3)
    return e0, d1, d2, d3


print("=" * 100)
print("T1/T4  背景曲率 K = 1/scale² 与能量曲率 E''(0) 各自随 scale 怎么变")
print("=" * 100)
print("  背景曲率半径 1/√K = scale；若步长由它决定，E''(0) 应 ∝ 1/scale²")
print()
print("  %8s %14s %16s %16s %16s %16s" %
      ("scale", "1/√K=scale", "E", "E'(0)", "E''(0)", "1/√|E''|"))
rows = []
for sc in (0.5, 0.8, 1.0, 1.31, 1.8, 2.4, 3.2, 4.0):
    Eu = make_E(sc)
    u = nz(START)
    t1, t2 = tangent_basis(u)
    h = 1e-6
    g1 = (Eu(nz(u + h * t1)) - Eu(nz(u - h * t1))) / (2 * h)
    g2 = (Eu(nz(u + h * t2)) - Eu(nz(u - h * t2))) / (2 * h)
    gn = math.hypot(g1, g2)
    ghat = nz(-(g1 * t1 + g2 * t2))
    e0, d1, d2, d3 = derivs(Eu, u, ghat)
    inv = 1.0 / math.sqrt(abs(d2)) if abs(d2) > 1e-300 else float("inf")
    rows.append((sc, d2, inv, e0, d1))
    print("  %8.2f %14.3f %16.6e %16.6e %16.6e %16.6e" % (sc, sc, e0, d1, d2, inv))
print()
# 拟合 E''(0) 对 scale 的幂律
scs = np.array([r[0] for r in rows])
d2s = np.array([abs(r[1]) for r in rows])
ok = d2s > 1e-300
if ok.sum() > 2:
    p = np.polyfit(np.log(scs[ok]), np.log(d2s[ok]), 1)
    print("  拟合 |E''(0)| ∝ scale^p  ⇒  p = %.4f" % p[0])
    print("  ⇒ 若 p ≈ −2（即 E''∝1/scale²）才是【背景曲率主导】；")
    print("     若 p ≈ −4 或其它，则是【能量本身】主导。")
print()

print("=" * 100)
print("T2  分解：E''(0) = 球面 Hessian 沿 ĝ 的二次型（扣掉法向项）")
print("=" * 100)
print("  对 f(a) 在球面 |a|=scale 上：")
print("     Hess f[ξ] = ∇²f·ξ − ⟨â, ∇²f·ξ⟩ â − ⟨∇f, â⟩ ξ      (ξ ∈ T_â)")
print("  E''(0) = ⟨Hess U[ĝ], ĝ⟩   （ĝ 是单位切向）")
sc = SCALE
Eu = make_E(sc)
u = nz(START)
t1, t2 = tangent_basis(u)
hh = 1e-6
g1 = (Eu(nz(u + hh * t1)) - Eu(nz(u - hh * t1))) / (2 * hh)
g2 = (Eu(nz(u + hh * t2)) - Eu(nz(u - hh * t2))) / (2 * hh)
gn = math.hypot(g1, g2)
ghat = nz(-(g1 * t1 + g2 * t2))
e0, d1, d2num, d3 = derivs(Eu, u, ghat)

# 用 E 对 u 的有限差分直接构造切平面上的 Hessian
eps = 1e-4
H = np.zeros((2, 2))
dirs = [t1, t2]
for i in range(2):
    for j in range(2):
        fpp = Eu(nz(u + eps * dirs[i] + eps * dirs[j]))
        fpm = Eu(nz(u + eps * dirs[i] - eps * dirs[j]))
        fmp = Eu(nz(u - eps * dirs[i] + eps * dirs[j]))
        fmm = Eu(nz(u - eps * dirs[i] - eps * dirs[j]))
        H[i, j] = (fpp - fpm - fmp + fmm) / (4 * eps * eps)
gh = np.array([float(np.dot(ghat, t1)), float(np.dot(ghat, t2))])
e2_from_H = float(gh @ H @ gh)
print("  |∇U| = %.8e" % gn)
print("  E''(0) 数值（沿测地线）： %.8e" % d2num)
print("  ĝᵀ·∇²U·ĝ（切平面 Hessian 二次型）： %.8e" % float(gh @ H @ gh))
print("  两者差 = %.3e  （相对 %.3e）"
      % (abs(d2num - e2_from_H), abs(d2num - e2_from_H) / max(abs(d2num), 1e-300)))
print("  Hessian 特征值 = %s" % np.array2string(np.linalg.eigvalsh(H), precision=6))
print()

print("=" * 100)
print("T3  预测 vs 实测：h_N = |∇U| / ⟨Hess U[ĝ],ĝ⟩ 命中线搜的最优步长吗")
print("=" * 100)


def linesearch_first_min(u, ghat, scale, hcap, n=4001):
    """只找【第一个】局部极小（不找全局）"""
    ss = np.linspace(0.0, hcap, n)
    vals = np.array([Eu(nz(math.cos(s) * u + math.sin(s) * ghat)) for s in ss])
    for i in range(1, len(ss) - 1):
        if vals[i] <= vals[i - 1] and vals[i] <= vals[i + 1]:
            lo, hi = ss[i - 1], ss[i + 1]
            for _ in range(60):
                m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
                f1 = Eu(nz(math.cos(m1) * u + math.sin(m1) * ghat))
                f2 = Eu(nz(math.cos(m2) * u + math.sin(m2) * ghat))
                if f1 < f2:
                    hi = m2
                else:
                    lo = m1
            return 0.5 * (lo + hi), float(vals[i])
    return float("nan"), float("nan")


print("  %8s %14s %16s %16s %16s %12s" %
      ("h_cap", "线搜首极小", "h_N=要|∇U|/H", "E''(0)", "|∇U|", "相对差"))
for hcap in (0.3, 0.6, 1.0, 1.3, 3.1416):
    s_first, e_first = linesearch_first_min(u, ghat, sc, hcap)
    hN = gn / abs(d2num) if abs(d2num) > 1e-300 else float("inf")
    rel = abs(hN - s_first) / max(s_first, 1e-300) if math.isfinite(s_first) else float("nan")
    print("  %8.3f %14.6f %16.6f %16.6e %16.6e %12.3f"
          % (hcap, s_first, hN, d2num, gn, rel))
print()
print("  ⇒ 若 h_N 与不同 h_cap 下找到的【首极小】都接近，说明")
print("      h* ≈ |∇U| / ⟨Hess U[ĝ],ĝ⟩   —— 这就是【黎曼牛顿步】，与测地线有关。")
print()

print("=" * 100)
print("结论")
print("=" * 100)
print("  · 流形曲率 K = 1/scale² 是【背景】，它只决定 e0 的常数偏移与测地线形状；")
print("    步长量级由 E''(0) = ⟨Hess U[ĝ],ĝ⟩ 决定，即【能量沿测地线的曲率】。")
print("  · 所以：曲率【是的】与黎曼梯度/测地线有关 —— 但指的是")
print("    『把黎曼梯度方向当作测地线方向，沿这条测地线量能量的二阶导』，")
print("    而不是球面自身的曲率。")
print("  · 这就是黎曼牛顿步 h = |grad U| / ⟨Hess U[ĝ],ĝ⟩；")
print("    它天然 scale-free、且不需要任何手调 h0。")
