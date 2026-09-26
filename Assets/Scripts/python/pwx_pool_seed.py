# -*- coding: utf-8 -*-
"""检查 10：换一个随机种子，最终解会不会变？（"记忆是否有效"的判定）

检查 8 已经证明：第 0~2 轮的决定权在 300 点池手里（暖启动臂全输），
而且池的 seed 写死 12345、每轮重新生成 —— 也就是【每一轮抽的是同一批 300 个点】。
第 3~5 轮才轮到暖启动臂（真正的局部流）。

于是必须回答最后一个问题：**这批点的运气会不会改变最终解？**

  情形一：换种子后末点仍然收敛到同一个点（夹角 ~1e-4 度）
          ⇒ 解是唯一的，撒点只影响路径 ⇒ "记忆"仍可定义。
  情形二：换种子后末点落在不同位置（夹角可观）但 |a−t| 都很小
          ⇒ 解不唯一，撒点决定了落在哪个解 ⇒ 用户说的"记忆无效"成立。

做法：D0 固定为 seed=5 的第一个下降终点，只改池的随机种子，
      跑同一条 λ 序列（每轮 = 池前 3 名各 ascent_fixed + 暖启动臂，取 total 最小），
      记录末点、|a−t|、末点相对种子 12345 的夹角。

运行: python pwx_pool_seed.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO,
                      ascent_fixed, threshold_lambda, descend_raw, nz, vlen,
                      vangle)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
N_ROUNDS = 6
KEEP = 3
TB = 3.0
LAM_BASE = threshold_lambda(cf, A0, TARGET)
LAMS = [LAM_BASE * (RHO ** k) for k in range(N_ROUNDS)]


def pool(lam, seed, n=300):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * cf.scale
        ok, _i = cf.feasible(a)
        if not ok:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        d = a - tgt
        out.append(dict(a=a, U=u, g=0.5 * float(np.dot(d, d)), d=vlen(d)))
    return out


def run(start, seed):
    cur = np.asarray(start, dtype=float)
    arm = []
    for lam in LAMS:
        ax, _u = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        dx = ax - tgt
        tx = cf.ucond(ax) + lam * 0.5 * float(np.dot(dx, dx))
        pl = pool(lam, seed)
        sel = sorted(pl, key=lambda r: r["d"])[:KEEP]
        bp, best = float("inf"), None
        for r in sel:
            a, _u2 = ascent_fixed(cf, r["a"], tgt, lam, 0, TB)
            dd = a - tgt
            t = cf.ucond(a) + lam * 0.5 * float(np.dot(dd, dd))
            if math.isfinite(t) and t < bp:
                bp, best = t, a
        if bp < tx:
            cur, w = best, "池"
        else:
            cur, w = ax, "暖启动"
        arm.append((w, bp, tx, min(r["d"] for r in sel)))
    return cur, arm


rng = np.random.default_rng(5)
d0 = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)[0]

print("=" * 100)
print("检查 10：池的随机种子 → 最终解的唯一性")
print("=" * 100)
print("  固定起点 D0（seed=5 的第 1 个下降终点）：|a−t| = %.6f，U_cond = %.6f"
      % (vlen(d0 - tgt), cf.ucond(d0)))
print("  λ 序列 = %s" % ", ".join("%.4g" % v for v in LAMS))
print()
print("  %8s %14s %16s %14s %10s %14s %10s" %
      ("池种子", "池最近候选|a−t|", "末点|a−t|", "末点U_cond", "胜者模式", "∠(vs 12345)", "轮数(池胜)"))
base = None
terms = []
for seed in (12345, 1, 2, 3, 7, 2024):
    cur, arm = run(d0, seed)
    n_pool = sum(1 for w, *_ in arm if w == "池")
    mode = "".join("P" if w == "池" else "W" for w, *_ in arm)
    near = min(a[3] for a in arm)
    if base is None:
        base = cur
    ang = vangle(cur, base)
    terms.append(cur)
    print("  %8d %14.5f %16.6e %14.6f %10s %14.3e %10d"
          % (seed, near, vlen(cur - tgt), cf.ucond(cur), mode, ang, n_pool))
print()
print("  末点两两最大夹角 = %.6e 度；|a−t| 区间 = %.6e ~ %.6e"
      % (max(vangle(terms[i], terms[j]) for i in range(len(terms)) for j in range(i + 1, len(terms))),
         min(vlen(t - tgt) for t in terms), max(vlen(t - tgt) for t in terms)))
print()
print("=" * 100)
print("判定：夹角若与 |a−t| 同量级（即末点在 target 附近散开），则解不唯一；")
print("      夹角若 ≲ 1e-3 度，则末点是同一个解，撒点只影响路径。")
print("=" * 100)
