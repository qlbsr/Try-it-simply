# -*- coding: utf-8 -*-
"""临时诊断：平衡点的 λ 扫描曲线长什么样？"""
import math

import numpy as np

from pwx_equilibrium import cond_fields, tangent_basis, A0, SCALE, nz, ang

res0 = nz([0.6, 0.3, 0.74])
cf = cond_fields(A0, res0)
U = cf["U"]
t1, t2 = tangent_basis(A0)
tgt = nz(math.cos(math.radians(12)) * nz(A0) + math.sin(math.radians(12)) * t1) * SCALE
print("target 与 a0 夹角 = %.6f rad, 距离 = %.6f" % (ang(A0, tgt), np.linalg.norm(A0 - tgt)))
print("U(a0) = %.8f" % U(A0))
print()
FDH = 1e-6


def minimize(lam, iters=600):
    def tot(x):
        return U(x) + lam * 0.5 * float(np.sum((x - tgt) ** 2))
    u = nz(A0) * SCALE
    cur = tot(u)
    for _ in range(iters):
        uu = nz(u)
        a_, b_ = tangent_basis(uu)
        d1 = (tot(nz(uu + FDH * a_) * SCALE) - tot(nz(uu - FDH * a_) * SCALE)) / (2 * FDH)
        d2 = (tot(nz(uu + FDH * b_) * SCALE) - tot(nz(uu - FDH * b_) * SCALE)) / (2 * FDH)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < 1e-12:
            break
        gh = nz(-(d1 * a_ + d2 * b_))
        st, ok = 0.15, 0.0
        for _k in range(40):
            cand = nz(math.cos(st) * uu + math.sin(st) * gh) * SCALE
            if tot(cand) < cur - 1e-15:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * uu + math.sin(ok) * gh) * SCALE
        cur = tot(u)
    return u


def lam_eff(a):
    uu = nz(a)
    a_, b_ = tangent_basis(uu)
    d1 = (U(nz(uu + FDH * a_) * SCALE) - U(nz(uu - FDH * a_) * SCALE)) / (2 * FDH)
    d2 = (U(nz(uu + FDH * b_) * SCALE) - U(nz(uu - FDH * b_) * SCALE)) / (2 * FDH)
    gU = d1 * a_ + d2 * b_
    dv = a - tgt
    gG = dv - float(np.dot(dv, uu)) * uu
    nG = float(np.linalg.norm(gG))
    return (float(np.linalg.norm(gU)) / nG if nG > 1e-14 else float("nan")), \
        float(np.dot(gU, gG) / (np.linalg.norm(gU) * nG + 1e-300))


print("  %10s %14s %14s %14s %14s %10s" %
      ("λ", "|a−target|", "U_cond(a)", "λ_eff", "cos∠(∇U,∇g)", "h=λ−λ_eff"))
for lam in (0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0, 200.0):
    a = minimize(lam)
    le, cosang = lam_eff(a)
    print("  %10.4f %14.6f %14.6f %14.6f %14.6f %10.4f"
          % (lam, float(np.linalg.norm(a - tgt)), U(a), le, cosang, lam - le))
print()
print("⇒ cos∠ 越接近 −1 表示两边越反向（静止点必要条件）。")
print("   若 λ_eff 随 λ 单调下降、能穿过 λ 对角线，就有唯一平衡点。")
