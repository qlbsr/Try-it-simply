# -*- coding: utf-8 -*-
"""规则生效后是否改善：S1(现行 U+λg) vs S2(m/ρ 过滤) 闭环对照

同一批 8 个起点、同一 cf、同一 target、同一 λ 调度与预算。
唯一差别：内层多起点上升时【选哪些起点】。

S1 = 现行：按 total = U_cond + λ·g 排序取前 keep 个（含 a0）
S2 = 新规：先过 ρ ≥ ρ_min 门槛，再按 |a−target| 取前 keep 个（含 a0）

记录：
  · 每次选中的起点里有多少个 ρ<0（"无壁垒点"被选中的次数）
  · 外轮数、内层总步数（= 花费）
  · 最终 g、落点两两最大夹角
  · 耗时

运行: python pwx_rule_improve.py
"""
import math
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, arc_energy_scalar,
                      sphere_grad, tangent_basis, nz, vlen, vangle,
                      ascent_fixed, threshold_lambda, descend_raw, RHO)

cf = CondField(Q1, Q2)

# ── ρ 的计算（与 pwx_barrier_select.py 同一套）
_mc = {}


def rho_of(a):
    key = (round(float(a[0]), 10), round(float(a[1]), 10), round(float(a[2]), 10))
    v = _mc.get(key)
    if v is not None:
        return v

    def mfun(x):
        _e, _Z, _k = arc_energy_scalar(x, cf.q1, cf.q2)
        return cf.margin(_Z, _k)

    g1, g2, t1, t2 = sphere_grad(mfun, a, cf.scale, h=1e-5)
    gm = t1 * g1 + t2 * g2
    nm = vlen(gm)
    if nm < 1e-300:
        _mc[key] = 0.0
        return 0.0
    shat = nz(gm)
    u1, u2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    gU = t1 * u1 + t2 * u2
    nu = vlen(gU)
    r = float(np.dot(nz(gU), shat)) if nu > 1e-300 else 0.0
    _mc[key] = r
    return r


def pool(cf, target, lam, n, seed):
    rng = np.random.default_rng(seed)
    tgt = np.asarray(target, dtype=float)
    out = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * cf.scale
        feas, _i = cf.feasible(a)
        if not feas:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        d = a - tgt
        out.append(dict(a=a, U=u, g=0.5 * float(np.dot(d, d)), d=vlen(d)))
    return out


def starts_S1(pl, lam, a0, keep):
    s = sorted(pl, key=lambda r: r["U"] + lam * r["g"])[:keep]
    return [a0] + [r["a"] for r in s]


def starts_S2(pl, lam, a0, keep, rho_min=0.5):
    cand = [r for r in pl if rho_of(r["a"]) >= rho_min]
    s = sorted(cand, key=lambda r: r["d"])[:keep]
    return [a0] + [r["a"] for r in s]


def ascent_ms(cf, a0, target, lam, picker, n=120, keep=3, tb=4.0):
    """多起点上升；picker 决定从哪些点起步"""
    pl = pool(cf, target, lam, n, 12345)
    ss = picker(pl, lam, a0, keep)
    tgt = np.asarray(target, dtype=float)
    best, bt, used, bad = None, float("inf"), 0, 0
    for s in ss:
        if rho_of(s) < 0:
            bad += 1
        a, u = ascent_fixed(cf, s, target, lam, 0, tb)
        used += u
        d = a - tgt
        t = cf.ucond(a) + lam * 0.5 * float(np.dot(d, d))
        if math.isfinite(t) and t < bt:
            bt, best = t, a
    return best if best is not None else np.asarray(a0, float), used, bad


def guided(cf, a0, target, picker, g_tol=1e-4, max_outer=20, keep=3, tb=4.0):
    tgt = np.asarray(target, dtype=float)
    lam = threshold_lambda(cf, a0, tgt)
    lam = lam if lam > 0 else 1.0
    cur = np.asarray(a0, float)
    best_g, best_a, best_lam = float("inf"), cur, lam
    rounds, inner, bad_total = 0, 0, 0
    for k in range(max_outer):
        a, inner_k, bad = ascent_ms(cf, cur, tgt, lam, picker, 120, keep, tb)
        inner += inner_k
        bad_total += bad
        rounds = k + 1
        g = 0.5 * float(np.dot(a - tgt, a - tgt))
        if g < best_g:
            best_g, best_a, best_lam = g, a, lam
        if g < g_tol:
            break
        cur = a
        lam *= RHO
    return dict(g=best_g, a=best_a, lam=best_lam, rounds=rounds,
                inner=inner, bad=bad_total)


if __name__ == "__main__":
    GTOL = 1e-4
    print("=" * 100)
    print("S1(现行 U+λg) vs S2(m/ρ 过滤)：规则生效后是否改善")
    print("=" * 100)
    print("  g_tol = %.0e   外轮上限 20   keep=3   每次上升预算 4s" % GTOL)
    rng = np.random.default_rng(5)
    starts = [nz(rng.normal(size=3)) * SCALE for _ in range(6)]

    ends = {0: [], 1: []}
    for si, picker in ((0, starts_S1), (1, starts_S2)):
        tag = "S1现行" if si == 0 else "S2新规"
        print()
        print("  ── %s ──" % tag)
        print("  %3s %12s %12s %12s %6s %8s %8s %8s" %
              ("#", "下降终点 g", "上升后 g", "λ", "外轮", "内层步", "选坏点", "秒"))
        t0 = time.time()
        for i, s in enumerate(starts):
            d0, _ = descend_raw(cf, s, time_budget=1.5)
            gd = 0.5 * float(np.dot(d0 - TARGET, d0 - TARGET))
            r = guided(cf, d0, TARGET, picker, GTOL, 20, 3, 4.0)
            ends[si].append(r["a"])
            print("  %3d %12.4e %12.4e %12.3e %6d %8d %8d %8.0f"
                  % (i, gd, r["g"], r["lam"], r["rounds"], r["inner"],
                     r["bad"], time.time() - t0))
        mx = 0.0
        for i in range(len(ends[si])):
            for j in range(i + 1, len(ends[si])):
                mx = max(mx, vangle(ends[si][i], ends[si][j]))
        gs = [0.5 * float(np.dot(a - TARGET, a - TARGET)) for a in ends[si]]
        print()
        print("    落点两两最大夹角 = %.4f°    g 范围 [%.3e, %.3e]"
              % (mx, min(gs), max(gs)))
        print("    ⇒ %s" % ("收敛 ✓" if mx < 2.0 else "未收敛 ✗"))
