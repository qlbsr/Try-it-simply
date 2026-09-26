# -*- coding: utf-8 -*-
"""检查 16：起点筛选规则 —— 先看"筛不筛得出来"，再看"最近是不是最好"

规则（已落地在 sample_starts / SampleStarts）：
    候选 = 池里【可行】的点（Z ≥ Zmin 且 t = |k|·Z ≥ Tmin）
    起点 = 按 |a − target| 升序取最近的前 keep 个

本脚本分两段，第一段【不跑任何上升】，只回答"筛不筛得出来"：

  第 1 段：筛选能力
     · 每个 n 每个种子，打印被选中的最近 keep=4 个点的 (|a−t|, U_cond, t, Z/Zmin, 可行)
     · 统计半径 0.05 / 0.1 / 0.2 / 0.5 内各有多少个候选 ⇒ "池里到底有几个够格的点"
     · 判定：keep=4 是否能被"合格点"填满（合格 = |a−t| ≤ 0.1 且 U_cond ≤ 1.1×U_target 且 t ≥ 0.1）

  第 2 段：最近是不是最好
     固定一个池，取按 |a−t| 最近的 TOP-K 候选，对每个都跑到：
        · 首轮（λ = λ*）上升后的 |a−t| / U_cond / 步数
        · 完整 λ 序列走完的末点 |a−t| / U_cond / 总步数
     再算 起点距离 与 这些结果 的 Spearman 秩相关：
        秩相关高（≈ +1）⇒ 起点越近结果越好 ⇒ "最近就是最好"成立
        秩相关低 / 末点全部相同 ⇒ 只影响首轮代价，不影响末点

运行: python pwx_start_select.py
"""
import math
import sys
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, RHO,
                      ascent_fixed, threshold_lambda, nz, vlen)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
U_TGT = cf.ucond_raw(tgt)[0]
LAM_BASE = threshold_lambda(cf, A0, TARGET)
LAMS = [LAM_BASE * (RHO ** k) for k in range(6)]
TB = 6.0
NEAR_OK = 0.10          # "够近"的判据（|a−t|）
T_NONDEGEN = 0.10       # "非退化"的保险（t = |k|·Z）


def build_pool(n, seed):
    """只做可行性筛选，返回全部可行点及其指标（已按 |a−t| 升序）"""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * SCALE
        ok, info = cf.feasible(a)
        if not ok:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        out.append(dict(a=a, d=vlen(a - tgt), U=u,
                        t=info["t"], Z=info["Z"], k=info["k"]))
    out.sort(key=lambda r: r["d"])
    return out


print("=" * 106)
print("第 1 段：筛不筛得出来（不跑上升，只做筛选）")
print("=" * 106)
print("  合格判据：|a−t| ≤ %.2f  且  U_cond ≤ 1.1×U_target = %.4f  且  t ≥ %.2f"
      % (NEAR_OK, 1.1 * U_TGT, T_NONDEGEN))
print("  target：U_cond = %.4f   t = %.4f" % (U_TGT, 0.5058))
print()

SEEDS = (12345, 1, 2, 7, 99)
print("  %7s %6s %8s %11s %11s %10s %8s %7s %7s %7s %7s" %
      ("n", "种子", "可行点数", "最近|a−t|", "其U_cond", "其t", "其可行",
       "≤0.05", "≤0.10", "≤0.20", "≤0.50"))
summ = {}
for n in (120, 300, 1000, 3000, 10000):
    t0 = time.time()
    rows = []
    for seed in SEEDS:
        pl = build_pool(n, seed)
        r = pl[0]
        c05 = sum(1 for x in pl if x["d"] <= 0.05)
        c10 = sum(1 for x in pl if x["d"] <= 0.10)
        c20 = sum(1 for x in pl if x["d"] <= 0.20)
        c50 = sum(1 for x in pl if x["d"] <= 0.50)
        rows.append((seed, len(pl), r, c05, c10, c20, c50))
        print("  %7d %6d %8d %11.6f %11.4f %10.4f %8s %7d %7d %7d %7d"
              % (n, seed, len(pl), r["d"], r["U"], r["t"], cf.feasible(r["a"])[0],
                 c05, c10, c20, c50))
    dt = time.time() - t0
    dmed = float(np.median([x[2]["d"] for x in rows]))
    # keep=4 能否被合格点填满
    filled = 0
    for seed in SEEDS:
        pl = build_pool(n, seed)
        qual = [x for x in pl if x["d"] <= NEAR_OK and x["U"] <= 1.1 * U_TGT and x["t"] >= T_NONDEGEN]
        if len(qual) >= 4:
            filled += 1
    summ[n] = (dmed, filled, dt)
    print("          → n=%-6d 最近 |a−t| 中位 %.4f    keep=4 被合格点填满：%d/%d 种   筛选耗时 %.2f 秒"
          % (n, dmed, filled, len(SEEDS), dt))
    print()

print("─" * 106)
print("第 1 段汇总")
print("─" * 106)
print("  %7s %14s %18s %12s" % ("n", "最近中位", "keep=4 填满种子数", "筛选耗时"))
for n, (d, f, dt) in summ.items():
    print("  %7d %14.4f %18s %12s" % (n, d, "%d/%d" % (f, len(SEEDS)), "%.2f s" % dt))
print()
print("  判定：只要 [最近中位 ≤ %.2f] 且 [keep=4 填满] ⇒ 规则【筛得出来】。" % NEAR_OK)
print()

# ── 第 2 段：最近是不是最好 ───────────────────────────────────────
if "--full" not in sys.argv:
    print("=" * 106)
    print("第 2 段未跑（要跑请加 --full）。先看第 1 段：筛不筛得出来。")
    print("=" * 106)
    sys.exit(0)

print("=" * 106)
print("第 2 段：最近是不是最好（取最近 TOP-K，各跑到首轮 + 完整 λ 序列）")
print("=" * 106)
N_POOL = 10000
POOL_SEED = 7
TOPK = 8
pl = build_pool(N_POOL, POOL_SEED)
print("  池：n=%d，种子=%d，可行点 %d 个；取按 |a−t| 最近的 TOP-%d" % (N_POOL, POOL_SEED, len(pl), TOPK))
print("  λ 序列 = %s" % ", ".join("%.4g" % v for v in LAMS))
print()
print("  %3s %12s %11s %9s %14s %11s %12s %14s %11s %12s" %
      ("#", "起点|a−t|", "起点U", "起点t", "首轮后|a−t|", "首轮后U", "首轮步数",
       "末点|a−t|", "末点U", "总步数"))

res = []
for i, r in enumerate(pl[:TOPK]):
    cur, used0 = ascent_fixed(cf, r["a"], tgt, LAM_BASE, 0, TB)
    d1, u1 = vlen(cur - tgt), cf.ucond(cur)
    tot = used0
    for lam in LAMS[1:]:
        cur, uu = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        tot += uu
    res.append(dict(d0=r["d"], U0=r["U"], t0=r["t"], d1=d1, U1=u1, n1=used0,
                    d2=vlen(cur - tgt), U2=cf.ucond(cur), ntot=tot))
    x = res[-1]
    print("  %3d %12.6f %11.4f %9.4f %14.6e %11.4f %12d %14.6e %11.6f %12d"
          % (i, x["d0"], x["U0"], x["t0"], x["d1"], x["U1"], x["n1"], x["d2"], x["U2"], x["ntot"]))
print()


def spearman(x, y):
    def rk(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        for pos, i in enumerate(order):
            r[i] = float(pos)
        return r
    a, b = rk(x), rk(y)
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(len(a)))
    den = math.sqrt(sum((v - ma) ** 2 for v in a) * sum((v - mb) ** 2 for v in b))
    return num / den if den > 0 else float("nan")


d0 = [r["d0"] for r in res]
print("  秩相关（Spearman，起点 |a−t| 排名 vs 结果排名；+1 = 起点越近结果越好）")
print("    vs 首轮后 |a−t|   : %+0.4f" % spearman(d0, [r["d1"] for r in res]))
print("    vs 首轮步数       : %+0.4f" % spearman(d0, [r["n1"] for r in res]))
print("    vs 末点 |a−t|     : %+0.4f" % spearman(d0, [r["d2"] for r in res]))
print("    vs 总步数         : %+0.4f" % spearman(d0, [r["ntot"] for r in res]))
print()
d1s = [r["d1"] for r in res]
d2s = [r["d2"] for r in res]
print("  首轮后 |a−t| 区间：%.6e ~ %.6e   （起点区间 %.6e ~ %.6e）"
      % (min(d1s), max(d1s), min(d0), max(d0)))
print("  末点   |a−t| 区间：%.6e ~ %.6e" % (min(d2s), max(d2s)))
print("  末点   U_cond 区间：%.6f ~ %.6f" % (min(r["U2"] for r in res), max(r["U2"] for r in res)))
print("  总步数 区间：%d ~ %d" % (min(r["ntot"] for r in res), max(r["ntot"] for r in res)))
print()
print("=" * 106)
print("第 3 段：为什么「最近」也不省事 —— 首档 λ 用错了")
print("=" * 106)
print("  第 2 段里 8 个候选的首轮结果全部滑到 |a−t| ≈ 0.058、U_cond ≈ 2.91，")
print("  与起点距离几乎无关（秩相关 +0.024）。要问的是：**为什么贴着 target 的起点也会被推开？**")
print()
r0 = pl[0]
d0s_ = r0["d"]
lam_own = threshold_lambda(cf, r0["a"], tgt)
print("  最近那个起点：|a−t| = %.6f   U_cond = %.4f   t = %.4f" % (d0s_, r0["U"], r0["t"]))
print("  该点自身的 λ* = |∇U_cond|_⊥ / |(a−t)|_⊥ = %.6g" % lam_own)
print("  A0 算出来的 λ* = %.6g（现在整个 λ 序列就是从它起步的）" % LAM_BASE)
print()
print("  保持 d ≤ d0 所需的条件：罚项梯度 λ·d0 ≥ 地形梯度 |∇E|")
print("    |∇E|(target) = 5.809   ⇒  λ ≥ 5.809 / %.6f = %.1f" % (d0s_, 5.809 / d0s_))
print("    实际用的 λ = %.1f ⇒ 罚项梯度 %.4f vs 地形梯度 5.809 ⇒ 地形力大 %.1f 倍"
      % (LAM_BASE, LAM_BASE * d0s_, 5.809 / (LAM_BASE * d0s_)))
print()
print("  实测：对同一个起点，换不同的首档 λ 跑一次上升")
print("  %14s %16s %16s %12s %14s" % ("首档 λ", "上升后|a−t|", "上升后U_cond", "步数", "相对 d0"))
for lam in (LAM_BASE, lam_own, 3 * lam_own, 10 * lam_own, 100 * lam_own):
    a, used = ascent_fixed(cf, r0["a"], tgt, lam, 0, TB)
    print("  %14.6g %16.6e %16.6f %12d %14.3f"
          % (lam, vlen(a - tgt), cf.ucond(a), used, vlen(a - tgt) / d0s_))
print()
print("  ⇒ 若 λ = λ*(起点) 时 |a−t| 基本不动（相对 d0 ≈ 1）而 λ = λ*(A0) 时被推到几倍，")
print("     则「上升几乎不用动」需要的是【按起点自己算首档 λ】，不是「取更近的点」。")
print("=" * 106)
