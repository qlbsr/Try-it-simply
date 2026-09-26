# -*- coding: utf-8 -*-
"""检查 11：撒点池里到底有没有「本来就靠近 target 且非退化」的点

这是用户提出的具体实验问题，本脚本只回答它，不引入任何新机制：

  把撒点池按 |a−target| 从小到大排，看前 10 个点的
      U_cond       —— 是不是已经接近 target 的 U_cond（≈3.07）
      t = |k|·Z    —— 是不是 0.3~0.5 这种正常弧度，还是 7e-4 那种退化弧

  如果前 10 个里就有 U_cond ≈ 3 且 t ≈ 0.3~0.5 的点
      ⇒ "筛一个本来就靠近 target 的点"成立，上升几乎不用动，消耗极低。
  如果前 10 个全是 U_cond ≈ 1e-5、t ≈ 7e-4
      ⇒ 池偏向退化，先修的是下降终点（或判据）。

为了不靠"运气好/坏"下结论，池用 4 个不同随机种子各撒 300 点分别统计。

另外做两件对照：
  (1) 从 target 出发的径向剖面 —— 量化"target 附近低耗能区"到底有多大
      （回答"多近才算近"：|a−t| ≤ ? 时 U_cond 还≈3）
  (2) 取池里最近的那个点真的跑一次 ascent_fixed —— 量化"几乎不用动"
      （步数、U_cond 涨幅、|a−t| 变化）

运行: python pwx_pool_diag.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO, H_CAP,
                      ascent_fixed, threshold_lambda, descend_raw, nz, vlen,
                      tangent_basis, geodesic, arc_energy_scalar)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
LAM_BASE = threshold_lambda(cf, A0, TARGET)
U_TGT = cf.ucond_raw(tgt)[0]
_e0, _Z0, _k0 = arc_energy_scalar(tgt, cf.q1, cf.q2)
TB = 3.0

print("=" * 108)
print("检查 11：池里有没有「本来就靠近 target 且非退化」的点")
print("=" * 108)
print("  判据：Z ≥ Zmin = %.1e  且  t = |k|·Z ≥ Tmin = %.3g" % (cf.zmin, cf.tmin))
print("  target：|a−t| = 0    U_cond(=E_raw) = %.6f    t = %.4f" % (U_TGT, abs(_k0) * _Z0))
print()

# ── (1) 从 target 出发的径向剖面：低耗能区有多大 ────────────────────
print("─" * 108)
print("(1) 径向剖面：从 target 沿球面往外走，U_cond 和 t 怎么变")
print("    （s 是球面弧长；|a−t| 是欧氏距离；SCALE = %.2f，球面最大距离 = %.3f）"
      % (SCALE, 2 * SCALE))
print("─" * 108)
t1, _t2 = tangent_basis(tgt)
print("  %10s %14s %14s %12s %10s %12s %10s" %
      ("s", "|a−t|", "U_cond", "E_raw", "t", "Z/Zmin", "t/Tmin"))
prev_u = None
for s in (1e-4, 1e-3, 1e-2, 5e-2, 1e-1, 2e-1, 3e-1, 5e-1, 7e-1, 1.0, 1.4, 2.0):
    x = geodesic(tgt, t1, s, SCALE)
    e, Z, k = arc_energy_scalar(x, cf.q1, cf.q2)
    print("  %10.4f %14.6f %14.6f %12.6f %10.4f %12.2f %10.4f"
          % (s, vlen(x - tgt), cf.ucond(x), e, abs(k) * Z, Z / cf.zmin, abs(k) * Z / cf.tmin))
print()

# ── (2) 池：按 |a−t| 排序看前 10 ──────────────────────────────────
def pool(seed, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * SCALE
        ok, _i = cf.feasible(a)
        if not ok:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
        out.append(dict(a=a, U=u, E=e, Z=Z, k=k, t=abs(k) * Z, d=vlen(a - tgt)))
    out.sort(key=lambda r: r["d"])
    return out


print("─" * 108)
print("(2) 撒点池按 |a−t| 排序的前 10（4 个不同随机种子各 300 点）")
print("─" * 108)
for seed in (12345, 1, 2, 7):
    pl = pool(seed)
    print("  ── 种子 %d：可行点 %d / 300 ──" % (seed, len(pl)))
    print("  %4s %12s %14s %14s %10s %12s %10s" %
          ("#", "|a−t|", "U_cond", "E_raw", "t", "t/Tmin", "t≥0.1 ?"))
    for i, r in enumerate(pl[:10]):
        print("  %4d %12.6f %14.6e %14.6e %10.4f %12.4f %10s"
              % (i, r["d"], r["U"], r["E"], r["t"], r["t"] / cf.tmin,
                 "是" if r["t"] >= 0.1 else "否"))
    # 统计：整池 + 前 20 的 t 分布
    ts = np.array([r["t"] for r in pl])
    ds = np.array([r["d"] for r in pl])
    Us = np.array([r["U"] for r in pl])
    top20 = pl[:20]
    n_ideal = sum(1 for r in pl if r["t"] >= 0.1 and r["U"] <= 1.10 * U_TGT)
    print("  →  全池 t：min %.4f  中位 %.4f  max %.4f  （t < 0.05 的点数：%d）"
          % (ts.min(), np.median(ts), ts.max(), int((ts < 0.05).sum())))
    print("  →  前 20 的 t：min %.4f  中位 %.4f   |   前 20 的 U_cond：min %.4e  中位 %.4e  max %.4e"
          % (min(r["t"] for r in top20), float(np.median([r["t"] for r in top20])),
             min(r["U"] for r in top20), float(np.median([r["U"] for r in top20])),
             max(r["U"] for r in top20)))
    print("  →  corr(|a−t|, U_cond) = %+.4f   corr(|a−t|, t) = %+.4f"
          % (float(np.corrcoef(ds, Us)[0, 1]), float(np.corrcoef(ds, ts)[0, 1])))
    print("  →  「既近又非退化」（t ≥ 0.1 且 U_cond ≤ %.3f）的点数：%d / %d"
          % (1.10 * U_TGT, n_ideal, len(pl)))
    print()

# ── (3) 最近点真的跑一次上升：量化"几乎不用动" ─────────────────────
print("─" * 108)
print("(3) 取「池里离 target 最近的点」直接上升，看是不是几乎不用动")
print("─" * 108)
print("  %8s %12s %14s %10s %14s %14s %10s %10s" %
      ("种子", "起点|a−t|", "起点U_cond", "起点t", "末点|a−t|", "末点U_cond", "步数", "U涨幅"))
for seed in (12345, 1, 2, 7):
    pl = pool(seed)
    r = pl[0]
    a, used = ascent_fixed(cf, r["a"], tgt, LAM_BASE, 0, TB)
    print("  %8d %12.6f %14.6e %10.4f %14.6e %14.6f %10d %10.4f×"
          % (seed, r["d"], r["U"], r["t"], vlen(a - tgt), cf.ucond(a), used,
             cf.ucond(a) / max(r["U"], 1e-300)))
print()

print("─" * 108)
print("(4) 对照：S1 规则（min U+λg）选出来的起点，以及 fastlane 实际用的起点")
print("─" * 108)
lam = LAM_BASE
pl = pool(12345)
sel_d = sorted(pl, key=lambda r: r["d"])[0]
sel_s1 = sorted(pl, key=lambda r: r["U"] + lam * 0.5 * r["d"] ** 2)[0]
for nm, r in (("最近点", sel_d), ("S1: min U+λg", sel_s1)):
    a, used = ascent_fixed(cf, r["a"], tgt, lam, 0, TB)
    print("  %-14s 起点 |a−t| = %.6f  U = %.6e  t = %.4f  →  末点 |a−t| = %.6e  U = %.6f  步数 %d"
          % (nm, r["d"], r["U"], r["t"], vlen(a - tgt), cf.ucond(a), used))
print()
print("=" * 108)
print("读法：")
print("  · 第 (2) 段前 10 的 U_cond 若都 ≈ 3，且 t 在 0.3~0.5 ⇒ 池里有点，筛就得。")
print("  · 若前 10 的 U_cond 全是 1e-5 量级 ⇒ 池偏向退化，问题在下降终点而不是筛选规则。")
print("  · 第 (3) 段的步数与 U 涨幅直接给出「上升几乎不用动」这句话的数值。")
print("=" * 108)
