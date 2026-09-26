# -*- coding: utf-8 -*-
"""检查 8：上升"轨迹"是连续的流，还是靠 300 点池在盆地间瞬移？

检查 6/7 的线索：只用 ascent_fixed（不撒点）时，4 个下降终点末轮互差 133.5°；
一旦加上每轮 300 点池（pwx_fastlane / GuidedAscent），4 个不同 D0 的轨迹逐位相同。

pwx_fastlane.run() 每轮其实同时算了两条臂，但只保留赢家：
    暖启动臂：从上一轮落点 cur 出发 ascent_fixed   → total_x
    撒点臂  ：300 点池取前 KEEP 个各 ascent_fixed  → total_p
本脚本把两条臂的 total 分开打印，并标出谁赢、以及本轮落点相对上一轮的
球面位移 —— 若位移远大于本轮 ascent_fixed 自身的可行行程，就是"瞬移"。

  列说明：
    total_x / total_p  两条臂各自的最优 total（= U_cond + λ·g，就是要最小化的量）
    胜者                谁提供了本轮落点
    d(pool候选)         本轮池里原本离 target 最近的候选（未经上升）的 |a−t|
    位移                上一轮落点 → 本轮落点的球面测地距离
    ∠(A0)               本轮落点与"纯暖启动（不撒点）结果"的夹角

运行: python pwx_pool_role.py
"""
import math

import numpy as np

import pwx_fastlane as FL
from pwx_lmgd import (CondField, TARGET, A0, SCALE, RHO, ascent_fixed,
                      threshold_lambda, descend_raw, nz, vlen, vangle)

cf = FL.cf
N_ROUNDS = 6
KEEP = 3
TB = 3.0
MODE = 0                      # 与 fastlane 的 C0 一致：按 |a−t| 选前 3

LAM_BASE = threshold_lambda(cf, A0, TARGET)
tgt = np.asarray(TARGET, dtype=float)

print("=" * 112)
print("检查 8：每轮两条臂分开记账（暖启动 vs 撒点池）")
print("=" * 112)
print("  λ 序列 = %s" % ", ".join("%.4g" % (LAM_BASE * RHO ** k) for k in range(N_ROUNDS)))
print()

rng = np.random.default_rng(5)
starts = []
for _ in range(3):
    a, _u = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)
    starts.append(a)

for si, st in enumerate(starts):
    print("─" * 112)
    print("  起点 D0#%d：U_cond = %.4e，|a−t| = %.5f，可行 = %s"
          % (si, cf.ucond(st), vlen(st - tgt), cf.feasible(st)[0]))
    print("─" * 112)
    print("  %3s %10s %14s %14s %8s %14s %12s %12s" %
          ("轮", "λ", "total_x(暖)", "total_p(池)", "胜者", "池候选最小|a−t|", "位移", "末点|a−t|"))

    cur = np.asarray(st, dtype=float)
    prev = cur
    for k in range(N_ROUNDS):
        lam = LAM_BASE * (RHO ** k)

        # 暖启动臂
        ax, _u1 = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        dx = ax - tgt
        tx = cf.ucond(ax) + lam * 0.5 * float(np.dot(dx, dx))

        # 撒点臂
        pl = FL.pool(lam)
        cand = [r for r in pl if r["rho"] >= 0.5] if MODE == 1 else pl
        sel = sorted(cand, key=lambda r: (r["U"] + lam * r["g"]) if MODE == 2 else r["d"])[:KEEP]
        best_p, bp, bd = None, float("inf"), float("nan")
        for r in sel:
            a, _u2 = ascent_fixed(cf, r["a"], tgt, lam, 0, TB)
            dd = a - tgt
            t = cf.ucond(a) + lam * 0.5 * float(np.dot(dd, dd))
            if math.isfinite(t) and t < bp:
                bp, best_p, bd = t, a, vlen(a - tgt)

        pool_min_d = min((r["d"] for r in sel), default=float("nan"))
        if bp < tx:
            new, winner = best_p, "池"
        else:
            new, winner = ax, "暖启动"
        jump = vlen(new - prev) if vlen(new) > 0 and vlen(prev) > 0 else float("nan")
        print("  %3d %10.4g %14.6e %14.6e %8s %14.5f %12.5f %12.6e"
              % (k, lam, tx, bp, winner, pool_min_d, jump, vlen(new - tgt)))
        prev, cur = cur, np.asarray(new, dtype=float)
    print("    → 末点 U_cond = %.6f，|a−t| = %.6e（target 的 E_raw = %.4f）"
          % (cf.ucond(cur), vlen(cur - tgt), cf.ucond_raw(tgt)[0]))
    print()

print("=" * 112)
print("读法：")
print("  · 胜者列若大量是「池」，且「位移」远大于暖启动臂自己 3 秒能走的距离，")
print("    则所谓上升轨迹是【每轮重新撒点捡盆地】拼出来的，不是一条连续的流。")
print("  · 池候选最小 |a−t| 一列给出池本身提供的「捷径」有多大：")
print("    若它已经很小（比如 0.4），说明第一轮就把解扔到了 target 附近。")
print("=" * 112)
