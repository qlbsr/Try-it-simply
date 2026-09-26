# -*- coding: utf-8 -*-
"""检查 9：ascent_fixed 为什么一步都走不动？（|∇U|=1.17e6 却 0 步）

检查 7 的实测异常：
  seed 1 的下降终点：U_cond = 3.202e-02（很低）但 |∇U_cond| = 1.1706e6（近奇异）
  从它出发走 ascent_fixed，λ = 26.7 / 80 / 240 / 721 / 2163 / 6489
  **每一轮的步数都是 0**，|a−t| = 2.256051 逐位不变。

"步数为 0" 只能是线搜失败：沿 −∇total 方向找不到任何使 total 减小的步长。
本脚本把线搜剖开，直接打印 s 扫描表，看 total 到底输在哪一项：

  total(s) = U_cond(x(s)) + λ·½|a(s)−t|²
           = E_raw + BARRIER_W·eref·barrier + λ·½|a−t|²

对 s = 10^-9 … 10^-1 逐点打印四项，并标出与 s=0 的差。
若 barrier 项在 s>0 处从 0 跳到 ~1.65，而 E_raw 只降了 1e-6 量级，
则"走不动"的根因就是【下降终点贴在可行边界上 + 障碍在边界有 48.98→0 的断崖】。

同时用真实球面测地线（不是切平面直线）做同样的扫描，排除参数化假象。

运行: python pwx_stuck_probe.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, BARRIER_W,
                      threshold_lambda, descend_raw, grad_total, geodesic,
                      nz, vlen, arc_energy_scalar, sphere_grad)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)

rng = np.random.default_rng(5)
d0s = []
for i in range(4):
    a, _u = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)
    d0s.append(a)

print("=" * 108)
print("检查 9：线搜剖面 —— 为什么 0 步")
print("=" * 108)
for idx in (0, 1, 2):
    a0 = d0s[idx]
    print()
    print("─" * 108)
    e, Z, k = arc_energy_scalar(a0, cf.q1, cf.q2)
    t = abs(k) * Z
    feas, _i = cf.feasible(a0)
    print("  D0#%d：E_raw = %.6e  Z/Zmin = %.3f  t/Tmin = %.6f  可行 = %s  barrier = %.6f"
          % (idx, e, Z / cf.zmin, t / cf.tmin, feas, cf.barrier(Z, k)))
    print("        |a−t| = %.6f   U_cond = %.6f" % (vlen(a0 - tgt), cf.ucond(a0)))
    print("─" * 108)

    for lam in (26.7035, 6488.9576):
        gt = grad_total(cf, a0, tgt, lam)
        ngt = vlen(gt)
        if not math.isfinite(ngt) or ngt < 1e-300:
            print("  λ=%.4g：总梯度为 0（真驻点）" % lam)
            continue
        ghat = nz(-gt)
        print("  λ=%.4g：|∇total| = %.6e" % (lam, ngt))
        print("     %12s %16s %16s %14s %16s %16s" %
              ("s", "E_raw", "barrier", "λ/2·|a−t|²", "total", "total−total(0)"))
        t0 = cf.ucond(a0) + lam * 0.5 * float(np.dot(a0 - tgt, a0 - tgt))
        for ex in (-9, -8, -7, -6, -5, -4, -3, -2, -1):
            s = 10.0 ** ex
            x = geodesic(a0, ghat, s, cf.scale)
            er, Zx, kx = arc_energy_scalar(x, cf.q1, cf.q2)
            bx = cf.barrier(Zx, kx)
            dx = x - tgt
            pen = lam * 0.5 * float(np.dot(dx, dx))
            tot = er + BARRIER_W * cf._eref * bx + pen
            print("     %12.0e %16.6e %16.6f %14.6e %16.6e %+16.6e"
                  % (s, er, bx, pen, tot, tot - t0))
        print("     ⇒ 若 barrier 一列在 s>0 处立刻非零（~1e-2…1e1），而 E_raw 只降 ~1e-9，")
        print("        则线搜失败的直接原因是障碍断崖（检查 5 已量化：边界处 48.98 → 0）。")
    print()

print("=" * 108)
print("附加：为什么 |∇total| = 1.17e6，而真实地形梯度只有 0.24？—— 有限差分探针被断崖污染")
print("=" * 108)
print("  sphere_grad 用中心差分，探针点在 a ± 1e-6·t1 / t2。")
print("  D0#1 / D0#2 的 t/Tmin = 1.000000（黄金分割把终点精确推到可行边界上），")
print("  于是有一侧探针掉到边界外，barrier 从 0 跳到 ~49。")
print()
from pwx_lmgd import tangent_basis  # noqa: E402

for idx in (0, 1, 2):
    a0 = d0s[idx]
    t1, t2 = tangent_basis(a0)
    u = nz(a0)
    print("  ── D0#%d ──" % idx)
    print("     %10s %14s %14s %12s %12s %14s" %
          ("探针", "t/Tmin", "barrier", "U_cond", "可行", "E_raw"))
    for nm, d in (("a 本身", None), ("+h·t1", 1e-6 * t1), ("−h·t1", -1e-6 * t1),
                  ("+h·t2", 1e-6 * t2), ("−h·t2", -1e-6 * t2)):
        x = a0 if d is None else nz(u + d) * cf.scale
        er, Zx, kx = arc_energy_scalar(x, cf.q1, cf.q2)
        print("     %10s %14.6f %14.6f %12.6f %12s %14.6e"
              % (nm, abs(kx) * Zx / cf.tmin, cf.barrier(Zx, kx), cf.ucond(x),
                 cf.feasible(x)[0], er))
    gE = sphere_grad(lambda x: cf.ucond_raw(x)[0], a0, cf.scale, h=1e-6)[:2]
    gU = sphere_grad(cf.ucond, a0, cf.scale, h=1e-6)[:2]
    print("     |∇E_raw|（不含障碍）= %.6e      |∇U_cond|（含障碍）= %.6e      放大 %.3e 倍"
          % (math.hypot(*gE), math.hypot(*gU), math.hypot(*gU) / max(math.hypot(*gE), 1e-300)))
    print()
print("  ⇒ 修前：|∇U_cond| / |∇E_raw| ≈ 5e6 = 断崖跳变 49 除以步长 2e-6 除以真实梯度")
print("     (49·0.0338) / (2e-6) / 0.24 ≈ 3.4e6 —— 与修前实测同量级。")
print("     这个虚假梯度完全盖过罚项梯度（λ·|a−t| = 26.7×2.256 = 60），")
print("     于是 ascent_fixed 的第一步方向就是噪声 ⇒ 线搜失败 ⇒ 0 步。")
print()
print("  ⇒ 修后（现行代码）：D0#1 / D0#2 的探针仍然会跨边界（t/Tmin = 0.999996 不可行），")
print("     但 barrier 恒为 0.000000、放大倍数 = 1.000e+00 ⇒ 虚假梯度消失。")
print("     原因：新形状 1−(3x²−2x³) 在 x→1⁻ 处 Bar→0 且 Bar′→0，跨边界不再有跳变。")
