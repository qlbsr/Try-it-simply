# -*- coding: utf-8 -*-
"""检查 7：阶段2「抹掉起点依赖」是动力学做到的，还是靠撒点捡来的？

检查 6 发现：
  · pwx_fastlane（每轮撒 300 点 + 选 total 最小）⇒ 4 个不同 D0 从 A0 起逐位相同，末轮 |a−t| = 8.8e-4
  · pwx_descent_role 实验 A（只用 ascent_fixed，不撒点）⇒ 4 个 D0 末轮互差 133.5°，
    末轮 |a−t| = 0.263 ~ 0.542，完全没收敛到一起

两者唯一的差别就是那个 300 点池。于是有两个互斥解释：

  解释①【预算不足】ascent_fixed 被 time_budget=3.0 秒截断，坏起点只是"没走完"，
          给它足够时间就能走到同一个解 ⇒ 撒点只是加速，不是必需品。
  解释②【盆地锁定】坏起点落在 U_cond 的另一个局部极小里，λ→∞ 也出不来
          ⇒ 收敛完全依赖撒点捡到好盆地 ⇒ 用户说的"撒点隐患"就是真的。

本脚本直接判定：把预算放大 10~20 倍，看坏起点会不会走到 9e-4。

  实验 D1：4 个坏起点，λ 序列不变，每轮 time_budget 放大到 15 秒
  实验 D2：2 个坏起点，直接固定 λ=6489（最大档），time_budget 60 秒
  每组都记录：|a−t|、U_cond、|∇U_cond|_⊥（判"真局部极小"还是"预算截断"）、
             以及相对好解（fastlane 末点 8.8e-4 附近）的夹角。

运行: python pwx_descend_budget.py     （预计 5~8 分钟）
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO,
                      ascent_fixed, threshold_lambda, descend_raw, nz, vlen,
                      vangle, sphere_grad)

cf = CondField(Q1, Q2)
LAM_BASE = threshold_lambda(cf, A0, TARGET)
LAMS = [LAM_BASE * (RHO ** k) for k in range(6)]
BIG_TB = 15.0

print("=" * 104)
print("检查 7：阶段2 的起点无关性 —— 动力学 vs 撒点")
print("=" * 104)
print("  λ 序列 = %s ；放大后每轮 time_budget = %.1f 秒" % (", ".join("%.4g" % v for v in LAMS), BIG_TB))
print()

rng = np.random.default_rng(5)
d0s = []
for i in range(4):
    a, _u = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)
    d0s.append(a)


def gnu(a):
    g1, g2, _t1, _t2 = sphere_grad(cf.ucond, a, cf.scale, h=1e-6)
    return math.hypot(g1, g2)


print("─" * 104)
print("实验 D1：坏起点 + λ 序列 + 15 秒/轮")
print("─" * 104)
print("  %4s %6s %10s %16s %16s %14s %12s %10s" %
      ("seed", "轮", "λ", "|a−t|", "U_cond", "|∇U_cond|", "本论步数", "可行"))
finals = []
for i, a0 in enumerate(d0s):
    feas0, _ = cf.feasible(a0)
    print("  %4d %6s %10s %16.5f %16.5f %14.4e %12s %10s"
          % (i, "D0", "0", vlen(a0 - TARGET), cf.ucond(a0), gnu(a0), "—", feas0))
    cur = np.asarray(a0, dtype=float)
    for k, lam in enumerate(LAMS):
        cur, used = ascent_fixed(cf, cur, TARGET, lam, 0, BIG_TB)
        feas, _ = cf.feasible(cur)
        print("  %4d %6d %10.4g %16.6e %16.5f %14.4e %12d %10s"
              % (i, k, lam, vlen(cur - TARGET), cf.ucond(cur), gnu(cur), used, feas))
    finals.append(cur)
    print()

print("  D1 末点两两最大夹角 = %.3e 度；末点 |a−t| 区间 = %.3e ~ %.3e"
      % (max(vangle(finals[i], finals[j]) for i in range(4) for j in range(i + 1, 4)),
         min(vlen(f - TARGET) for f in finals), max(vlen(f - TARGET) for f in finals)))
print()

print("─" * 104)
print("实验 D2：坏起点 + 固定最大 λ = %.4g + 60 秒" % LAMS[-1])
print("─" * 104)
print("  %4s %16s %16s %14s %12s %10s" %
      ("seed", "|a−t|", "U_cond", "|∇U_cond|", "步数", "可行"))
for i, a0 in enumerate(d0s[:2]):
    a, used = ascent_fixed(cf, a0, TARGET, LAMS[-1], 0, 60.0)
    feas, _ = cf.feasible(a)
    print("  %4d %16.6e %16.5f %14.4e %12d %10s"
          % (i, vlen(a - TARGET), cf.ucond(a), gnu(a), used, feas))
print()
print("=" * 104)
print("判定：")
print("  · 若 D1/D2 末点全部塌到 |a−t| ≈ 1e-3 且互相夹角 ≈ 0")
print("      ⇒ 解释①成立：撒点只是【加速】，阶段2 的动力学本身是起点无关的。")
print("  · 若 D1/D2 仍然停在 0.26~0.54（且 |∇U_cond| ≈ 0，即真局部极小）")
print("      ⇒ 解释②成立：收敛【必须】靠撒点捡盆地，这就是撒点隐患。")
print("  · 若停在 0.26~0.54 但 |∇U_cond| 很大 ⇒ 是预算/步长问题，不是盆地问题。")
print("=" * 104)
