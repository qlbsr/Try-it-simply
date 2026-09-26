# -*- coding: utf-8 -*-
"""检查 12：池要多大，「取最近的点」才稳？

检查 11 的结论是「池里确实有既靠近 target 又非退化的点」，但同时也暴露一个波动：

    300 点、4 个不同随机种子，「最近点」的 |a−t| 分别是
        0.317984 / 0.051837 / 0.082166 / 0.026841
    最差 0.318，最好 0.027 —— 差 12 倍。

所以"取最近就行"这句话对 300 点的池并不稳：种子运气差时，最近点还在 0.3 开外，
上升就得真爬一段（而且 λ*=26.7 那一档还可能把它推到更低能量区，|a−t| 反而变大）。

本脚本直接给出池大小 → 最近点质量的定量关系（任务量极小，arc 求值 4.9 µs）：

  n = 300 / 1000 / 3000 / 10000，每个 n 用 8 个种子，报告
      最近点 |a−t| 的 min / 中位 / max
      最近点的 U_cond、t
      「|a−t| ≤ 0.05」的命中率（这个距离以内，λ 那一档几乎不用动）

运行: python pwx_pool_size.py
"""
import math
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO,
                      threshold_lambda, nz, vlen, arc_energy_scalar)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
U_TGT = cf.ucond_raw(tgt)[0]
_e0, _Z0, _k0 = arc_energy_scalar(tgt, cf.q1, cf.q2)

print("=" * 104)
print("检查 12：池大小 → 最近点质量（「取最近就行」稳不稳）")
print("=" * 104)
print("  target：U_cond = %.4f   t = %.4f" % (U_TGT, abs(_k0) * _Z0))
print()

SEEDS = (12345, 1, 2, 3, 7, 11, 99, 2024)
print("  %7s %6s %12s %12s %12s %14s %12s %10s %10s" %
      ("n", "种子", "最近|a−t|", "其 U_cond", "其 t", "|a−t|≤0.05", "≤0.1", "耗时s", "可行点"))
summary = {}
for n in (300, 1000, 3000, 10000):
    rows = []
    t0 = time.time()
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        best = None
        feas_n = 0
        for _ in range(n):
            a = nz(rng.normal(size=3)) * SCALE
            ok, _i = cf.feasible(a)
            if not ok:
                continue
            feas_n += 1
            e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
            d = vlen(a - tgt)
            if best is None or d < best[0]:
                best = (d, e + 0.0, abs(k) * Z)
        rows.append((seed, best[0], best[1], best[2], feas_n))
    dt = time.time() - t0
    ds = np.array([r[1] for r in rows])
    hit05 = sum(1 for r in rows if r[1] <= 0.05)
    hit10 = sum(1 for r in rows if r[1] <= 0.10)
    for i, r in enumerate(rows):
        print("  %7d %6d %12.6f %12.4f %12.4f %14s %12s %10s %10d"
              % (n, r[0], r[1], r[2], r[3],
                 "是" if r[1] <= 0.05 else "否", "是" if r[1] <= 0.10 else "否",
                 "%.2f" % dt if i == 0 else "", r[4]))
    print("          → n=%d：最近 |a−t|  min %.4f  中位 %.4f  max %.4f   |"
          "  ≤0.05 命中 %d/8，≤0.1 命中 %d/8   总耗时 %.2f 秒"
          % (n, ds.min(), float(np.median(ds)), ds.max(), hit05, hit10, dt))
    summary[n] = (ds.min(), float(np.median(ds)), ds.max(), hit05, hit10)
    print()

print("=" * 104)
print("汇总")
print("=" * 104)
print("  %7s %12s %12s %12s %10s %10s" %
      ("n", "最近min", "最近中位", "最近max", "≤0.05/8", "≤0.1/8"))
for n, (a, b, c, h5, h1) in summary.items():
    print("  %7d %12.4f %12.4f %12.4f %10d %10d" % (n, a, b, c, h5, h1))
print()
print("  理论对照：在球面上均匀撒 n 点，最近点距离 ≈ R·√(2/(n·密度))")
print("  实测中位数按 n 增大应约按 1/√n 下降：n 从 300 → 10000（×33）应降约 5.7 倍。")
print()

# ── (3) 「取最近的点 → 上升几乎不用动」的直接验证 ─────────────────
print("=" * 104)
print("(3) 取 n=10000 池里的最近点当起点，跑完整 λ 序列，看「几乎不用动」是否成立")
print("=" * 104)
from pwx_lmgd import ascent_fixed, RHO  # noqa: E402

LAM_BASE = threshold_lambda(cf, A0, TARGET)
LAMS = [LAM_BASE * (RHO ** k) for k in range(6)]
print("  λ 序列 = %s     （fastlane 的对照末点：|a−t| = 8.815551e-04，U_cond = 3.062506）"
      % ", ".join("%.4g" % v for v in LAMS))
print()
print("  %6s %12s %12s %10s %12s %12s %10s %16s %16s" %
      ("种子", "起点|a−t|", "起点U_cond", "起点t", "首轮后|a−t|", "首轮后U", "首轮步数",
       "末轮|a−t|", "末轮U_cond"))
for seed in (12345, 1, 2, 7, 99):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(10000):
        a = nz(rng.normal(size=3)) * SCALE
        ok, _i = cf.feasible(a)
        if not ok:
            continue
        d = vlen(a - tgt)
        if best is None or d < best[0]:
            best = (d, a)
    st = best[1]
    e0, Z0, k0 = arc_energy_scalar(st, cf.q1, cf.q2)
    cur = np.asarray(st, dtype=float)
    first = None
    for kk, lam in enumerate(LAMS):
        cur, used = ascent_fixed(cf, cur, tgt, lam, 0, 3.0)
        if kk == 0:
            first = (vlen(cur - tgt), cf.ucond(cur), used)
    print("  %6d %12.6f %12.6f %10.4f %12.6f %12.6f %10d %16.6e %16.6f"
          % (seed, vlen(st - tgt), cf.ucond(st), abs(k0) * Z0,
             first[0], first[1], first[2], vlen(cur - tgt), cf.ucond(cur)))
print()
print("  读法：起点|a−t| 一列若 ≤ 0.04，而首轮后仍然 ≤ 0.06、U_cond 仍在 3 附近，")
print("        首轮步数只有几到几十步 ⇒ 「筛一个本来就靠近 target 的点、上升几乎不用动」成立。")
print("  末轮|a−t| 若与 fastlane 的 8.815551e-04 一致 ⇒ 筛选规则不影响最终解（与检查 10 一致）。")
