# -*- coding: utf-8 -*-
"""检查 13：筛选规则 A/B —— 「取最近」 vs 「min U_cond+λ·g」，在同一个壳里记账

背景：11.7 把 `sample_starts` 的排序键改成了 `|a−target|`。但 C# 台架重跑后
      【3】GuidedAscent 的数值几乎没动（内层 555751 → 556395，+0.1%），
      末点也逐位相同。所以必须回答：**这个规则改动到底改了没有？**

本脚本用同一个 `guided_ascent` 结构把两条规则并排跑，只改排序键，其余全部相同：

  A 组：key = |a−target|              （本轮的新规则，"取最近"）
  B 组：key = U_cond + λ·½|a−target|² （旧规则 S1）

每组记录：
  末点 |a−t|、末点 U_cond、g 是否达标（<1e-6）
  每轮的内层步数（拆开：暖启动臂 / 撒点臂）
  外轮数、最终 λ

注意：`ascent_multistart` 内部是 max{暖启动臂, 撒点臂} 取 total 最小，
所以"规则改没改"这件事本身会被暖启动臂吸收 —— 本脚本就是来量化这件事的。

运行: python pwx_rule_ab.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, TARGET, A0, RHO, MAX_OUTER, vangle,
                      ascent_fixed, threshold_lambda, nz, vlen)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
N_SAMPLE = 300
KEEP = 4
TB = 6.0
G_TOL = 1e-6


def pool(cf, target, lam, n, seed, keep, rule):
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
        d = a - target
        g = 0.5 * float(np.dot(d, d))
        key = math.sqrt(2.0 * g) if rule == "nearest" else (u + lam * g)
        out.append((key, a))
    out.sort(key=lambda x: x[0])
    return [a for _, a in out[:keep]]


def guided(rule, a0, g_tol=G_TOL, max_outer=MAX_OUTER):
    lam_star = threshold_lambda(cf, a0, tgt)
    lam = lam_star if lam_star > 0 else 1.0
    cur = np.asarray(a0, dtype=float)
    best_a, best_g, best_lam = cur, float("inf"), lam
    rows, rounds = [], 0
    for k in range(max_outer):
        # 暖启动臂
        ax, used_x = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        dx = ax - tgt
        tx = cf.ucond(ax) + lam * 0.5 * float(np.dot(dx, dx))
        # 撒点臂
        used_p, bp, best = 0, float("inf"), None
        for s in pool(cf, tgt, lam, N_SAMPLE, 12345, KEEP, rule):
            a, uu = ascent_fixed(cf, s, tgt, lam, 0, TB)
            used_p += uu
            dd = a - tgt
            t = cf.ucond(a) + lam * 0.5 * float(np.dot(dd, dd))
            if math.isfinite(t) and t < bp:
                bp, best = t, a
        if bp < tx:
            a, win, used = best, "池", used_p
        else:
            a, win, used = ax, "暖启动", used_x
        d = a - tgt
        g = 0.5 * float(np.dot(d, d))
        rows.append((k, lam, win, used_x, used_p, vlen(d), cf.ucond(a)))
        if g < best_g:
            best_g, best_a, best_lam = g, a, lam
        cur = a
        rounds = k + 1
        if g < g_tol:
            break
        lam *= RHO
    return dict(anchor=best_a, g=best_g, lam=best_lam, lam_star=lam_star,
                rounds=rounds, rows=rows)


print("=" * 108)
print("检查 13：筛选规则 A/B（同一壳，只改排序键）")
print("=" * 108)
print("  λ* = %.4f   N_SAMPLE = %d   KEEP = %d   判据 g < %.0e"
      % (threshold_lambda(cf, A0, TARGET), N_SAMPLE, KEEP, G_TOL))
print()

res = {}
for rule in ("nearest", "s1"):
    r = guided(rule, A0)
    res[rule] = r
    print("─" * 108)
    print("  规则 = %s" % ("A: |a−target| 取最近" if rule == "nearest" else "B: min U_cond+λ·½|a−t|²（旧）"))
    print("─" * 108)
    print("  %4s %10s %8s %14s %14s %14s %14s" %
          ("轮", "λ", "胜者", "暖启动臂步数", "撒点臂步数", "落点|a−t|", "落点U_cond"))
    for (k, lam, win, ux, up, d, u) in r["rows"]:
        print("  %4d %10.4g %8s %14d %14d %14.6e %14.6f" % (k, lam, win, ux, up, d, u))
    tot_x = sum(x[3] for x in r["rows"])
    tot_p = sum(x[4] for x in r["rows"])
    a = r["anchor"]
    print("  →  末点 |a−t| = %.6e   U_cond = %.6f   g = %.6e（判据 %.0e）%s"
          % (vlen(a - tgt), cf.ucond(a), r["g"], G_TOL, "通过 ✓" if r["g"] < G_TOL else "不通过 ✗"))
    print("  →  外轮 %d，最终 λ = %.6g；内层步数：暖启动臂 %d + 撒点臂 %d = %d"
          % (r["rounds"], r["lam"], tot_x, tot_p, tot_x + tot_p))
    print()

print("=" * 108)
print("对照")
print("=" * 108)
A, B = res["nearest"], res["s1"]
da, db = vlen(A["anchor"] - tgt), vlen(B["anchor"] - tgt)
ta = sum(x[3] for x in A["rows"]) + sum(x[4] for x in A["rows"])
tb = sum(x[3] for x in B["rows"]) + sum(x[4] for x in B["rows"])
print("  %-28s %16s %16s %16s" % ("", "A 取最近", "B 旧规则", "差"))
print("  %-28s %16.6e %16.6e %+16.2e" % ("末点 |a−t|", da, db, da - db))
print("  %-28s %16.6f %16.6f %+16.2e" % ("末点 U_cond", cf.ucond(A["anchor"]), cf.ucond(B["anchor"]),
                                        cf.ucond(A["anchor"]) - cf.ucond(B["anchor"])))
print("  %-28s %16.6e %16.6e %+16.2e" % ("末点 g", A["g"], B["g"], A["g"] - B["g"]))
print("  %-28s %16d %16d %+16d" % ("内层总步数", ta, tb, ta - tb))
print("  %-28s %16d %16d %+16d" % ("外轮数", A["rounds"], B["rounds"], A["rounds"] - B["rounds"]))
print("  %-28s %16.3e %16.3e" % ("末点夹角（度）", 0.0, vangle(A["anchor"], B["anchor"])))
print()
print("  判定：末点差 ≲1e-6、夹角 ≲1e-3 度、步数差 ≲1% ⇒ 规则对结果与代价都是【无操作】。")
print("        这时改规则的意义只在于「可解释性/安全性」（保证不取退化点），不是性能。")
