# -*- coding: utf-8 -*-
"""检查 6：下降阶段到底有没有用？（阶段1 对最终落点的影响）

起因：pwx_fastlane 改完判据后，4 个不同 seed 的 D0（下降终点）差异很大
      （U_cond 1.86e-3 ~ 5.74e-2，|a−t| 0.98 ~ 2.21），
      但从 A0 开始 4 条轨迹逐位相同 ⇒ 强烈怀疑【下降终点在进入上升后立刻被丢掉】。

本脚本做两个可控实验（不撒点、不加参数）：

  实验 A：纯上升，不给起点池
      对每个 D0，直接 ascent_fixed(λ 序列) 走 6 轮，记录落点。
      若 4 个 D0 的落点在每一轮都收敛到同一点 ⇒ 下降终点无关。

  实验 B：起点扰动幅度扫描
      从 A0 出发，沿切平面把起点推开 0.01 / 0.1 / 0.5 / 1.0，
      再走同一 λ 序列，看落点是否回到同一点、|a−t| 差多少。
      这是"阶段2 抹掉起点依赖"的直接检验（用户的核心诉求）。

  实验 C：把 D0 换成"极端坏点"（不可行、退化）
      若最终落点仍然一样 ⇒ 阶段1 的存在性完全被阶段2 的多起点/大地形吸收。

运行: python pwx_descent_role.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO, H_CAP,
                      ascent_fixed, threshold_lambda, descend_raw, nz, vlen,
                      vangle, tangent_basis, geodesic)

cf = CondField(Q1, Q2)
N_ROUNDS = 6
TB = 3.0

LAM_BASE = threshold_lambda(cf, A0, TARGET)
LAMS = [LAM_BASE * (RHO ** k) for k in range(N_ROUNDS)]

print("=" * 100)
print("检查 6：下降阶段（阶段1）对最终落点有无影响")
print("=" * 100)
print("  λ 序列 = %s" % ", ".join("%.4g" % v for v in LAMS))
print("  target = %s" % np.array2string(TARGET, precision=6))
print()


def ascend_seq(a0, tag):
    """纯 ascent_fixed 走完整 λ 序列（不撒点、不筛选），返回每轮落点"""
    cur = np.asarray(a0, dtype=float)
    out = []
    for lam in LAMS:
        cur, used = ascent_fixed(cf, cur, TARGET, lam, 0, TB)
        d = cur - np.asarray(TARGET, dtype=float)
        out.append((lam, cur, cf.ucond(cur), vlen(d), used))
    return out


# ── 实验 A：4 个下降终点 → 同一 λ 序列 ─────────────────────────────
rng = np.random.default_rng(5)
d0s = []
for i in range(4):
    a, used = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)
    d0s.append(a)
print("─" * 100)
print("实验 A：4 个不同下降终点，各自走同一 λ 序列（无起点池）")
print("─" * 100)
print("  %4s %14s %14s %14s" % ("seed", "D0.U_cond", "D0.|a−t|", "D0.可行"))
for i, a in enumerate(d0s):
    feas, _ = cf.feasible(a)
    print("  %4d %14.4e %14.5f %14s" % (i, cf.ucond(a), vlen(a - TARGET), feas))
print()

trajs = [ascend_seq(a, "D0#%d" % i) for i, a in enumerate(d0s)]

print("  每轮落点两两最大夹角（度）——若为 0 则下降终点完全无关：")
print("  %6s %10s %16s %16s %16s %16s" %
      ("轮", "λ", "max∠(0,1,2,3)", "maxΔ|a−t|", "U_cond(0)", "|a−t|(0)"))
for k in range(N_ROUNDS):
    pts = [tr[k][1] for tr in trajs]
    ang = max(vangle(pts[i], pts[j]) for i in range(4) for j in range(i + 1, 4))
    dd = max(abs(trajs[i][k][3] - trajs[j][k][3]) for i in range(4) for j in range(i + 1, 4))
    print("  %6d %10.4g %16.3e %16.3e %16.6f %16.6e"
          % (k, LAMS[k], ang, dd, trajs[0][k][2], trajs[0][k][3]))
print()

# ── 实验 B：起点扰动 → 阶段2 是否抹掉起点依赖 ─────────────────────
print("─" * 100)
print("实验 B：从 A0 出发做切平面扰动，再走同一 λ 序列（抹掉起点依赖的检验）")
print("─" * 100)
t1, t2 = tangent_basis(A0)
print("  %12s %16s %16s %16s %16s" % ("扰动幅度", "扰动后|a−t|", "末轮|a−t|", "末轮U_cond", "末轮∠(基准)"))
base = ascend_seq(A0, "base")
for amp in (0.0, 0.01, 0.1, 0.5, 1.0, 2.0):
    st = nz(A0 + amp * t1).astype(float) * SCALE if amp > 0 else np.asarray(A0, dtype=float)
    tr = ascend_seq(st, "amp%.2f" % amp)
    last = tr[-1]
    print("  %12.2f %16.5f %16.6e %16.6f %16.3e"
          % (amp, vlen(st - TARGET), last[3], last[2], vangle(last[1], base[-1][1])))
print()

# ── 实验 C：极端坏起点 ────────────────────────────────────────────
print("─" * 100)
print("实验 C：把起点换成极端坏点（不可行 / 能量极低 / 正对 target 反面）")
print("─" * 100)
rng2 = np.random.default_rng(99)
bad = []
# 找一个不可行的
for _ in range(20000):
    a = nz(rng2.normal(size=3)) * SCALE
    feas, _i = cf.feasible(a)
    if not feas:
        bad.append(("不可行点", a))
        break
# 能量最低的：撒点取最小
best = None
for _ in range(4000):
    a = nz(rng2.normal(size=3)) * SCALE
    feas, _i = cf.feasible(a)
    if not feas:
        continue
    e = cf.ucond_raw(a)[0]
    if math.isfinite(e) and (best is None or e < best[0]):
        best = (e, a)
bad.append(("能量最低可行点(E=%.2e)" % best[0], best[1]))
bad.append(("-A0（对角）", -np.asarray(A0, dtype=float)))
bad.append(("正交于 A0", nz(np.cross(A0, t1)) * SCALE))

print("  %-26s %14s %16s %16s %16s" %
      ("起点", "起点U_cond", "末轮|a−t|", "末轮U_cond", "末轮∠(基准)"))
for nm, a in bad:
    tr = ascend_seq(a, nm)
    last = tr[-1]
    print("  %-26s %14.4e %16.6e %16.6f %16.3e"
          % (nm, cf.ucond(a), last[3], last[2], vangle(last[1], base[-1][1])))
print()
print("=" * 100)
print("读法：")
print("  · 实验 A 若 max∠ ≈ 0 ⇒ 阶段1（下降）的终点在阶段2 里被完全抹掉，")
print("    即「下降」目前不影响结论，只影响叙事里的 U0 分母。")
print("  · 实验 B 若末轮 ∠ 随扰动幅度不增长 ⇒ 阶段2 确实抹掉起点依赖（核心诉求成立）。")
print("  · 实验 C 若极端坏点也收敛到同一点 ⇒ 收敛域覆盖整个球面。")
print("=" * 100)
