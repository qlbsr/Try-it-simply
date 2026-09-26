# -*- coding: utf-8 -*-
"""现行起点排序规则 (U+λg) 是否真的选到 ρ<0 的坏点？

三方对照（同一个 cf / 同一个 target / 同一批撒点）：
  S0  只用 a0（不撒点）                      —— 基线
  S1  U+λg 排序（= 现行 py/C# 规则）          —— 待验证
  S2  m/ρ 过滤后按 |a−target| 排序            —— 新规则

对每个方案记录：
  · 选中的起点（S1/S2 各 4 个候选中最好的那个）
  · 被选中起点的 min ρ 与 min m
  · 上升后 g、到 target 的夹角
  · 8 个随机起点跑完整流程后的落点夹角（起点无关性）

运行: python pwx_select_ab.py
"""
import math
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, A0, TARGET,
                      arc_energy_scalar, sphere_grad, tangent_basis, nz,
                      vlen, vangle, ascent_fixed, threshold_lambda, descend_raw,
                      RHO)

cf = CondField(Q1, Q2)

_cache = {}


def m_rho(a):
    """(m 余量, rho 松弛对齐)"""
    key = (round(float(a[0]), 11), round(float(a[1]), 11), round(float(a[2]), 11))
    v = _cache.get(key)
    if v is not None:
        return v
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    m = cf.margin(Z, k)

    def mfun(x):
        _e, _Z, _k = arc_energy_scalar(x, cf.q1, cf.q2)
        return cf.margin(_Z, _k)

    g1, g2, t1, t2 = sphere_grad(mfun, a, cf.scale, h=1e-5)
    gm = t1 * g1 + t2 * g2
    nm = vlen(gm)
    if nm < 1e-300:
        _cache[key] = (m, 0.0)
        return (m, 0.0)
    shat = nz(gm)
    u1, u2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    gU = t1 * u1 + t2 * u2
    nu = vlen(gU)
    rho = float(np.dot(nz(gU), shat)) if nu > 1e-300 else 0.0
    _cache[key] = (m, rho)
    return (m, rho)


def sample_pool(cf, target, lam, n=300, seed=12345):
    """把撒点池整个返回（不提前排序），便于用不同规则重排"""
    rng = np.random.default_rng(seed)
    tgt = np.asarray(target, dtype=float)
    pool = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * cf.scale
        feas, info = cf.feasible(a)
        if not feas:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        d = a - tgt
        g = 0.5 * float(np.dot(d, d))
        pool.append(dict(a=a, U=u, g=g, total=u + lam * g, d=vlen(d)))
    return pool


def pick_S1(pool, keep=4):
    """现行规则：U+λg 最小"""
    return [r["a"] for r in sorted(pool, key=lambda r: r["total"])[:keep]]


def pick_S2(pool, keep=4, m_min=0.05, rho_min=0.5):
    """新规则：先过 (m,ρ) 门槛，再按 |a−target| 取最近"""
    cand = []
    for r in pool:
        m, rho = m_rho(r["a"])
        if m >= m_min and rho >= rho_min:
            cand.append(r)
    if not cand:
        return []
    return [r["a"] for r in sorted(cand, key=lambda r: r["d"])[:keep]]


def report_pool(tag, picks):
    if not picks:
        print("  %-6s 无候选" % tag)
        return None
    ms, rs = [], []
    for a in picks:
        m, rho = m_rho(a)
        ms.append(m)
        rs.append(rho)
    print("  %-6s 选中 %d 个：min m = %8.4f   min ρ = %+8.5f   任一 ρ<0? %s"
          % (tag, len(picks), min(ms), min(rs), "是 ✗" if min(rs) < 0 else "否 ✓"))
    return min(rs), min(ms)


# ══════════════════════════════════════════════════
print("=" * 100)
print("现行排序规则 (U+λg) 是否选到 ρ<0 的点？")
print("=" * 100)
print("  target = %s   a0 = %s" % (np.array2string(TARGET, precision=6),
                                   np.array2string(A0, precision=6)))
res = {}
for lam in (threshold_lambda(cf, A0, TARGET), 1e2, 1e4):
    pool = sample_pool(cf, TARGET, lam)
    print()
    print("  ── λ = %.4g   可行撒点 %d 个 ──" % (lam, len(pool)))
    r1 = report_pool("S1现行", pick_S1(pool))
    r2 = report_pool("S2新规", pick_S2(pool))
    # 池内 ρ<0 的比例
    allr = [m_rho(r["a"])[1] for r in pool]
    neg = sum(1 for x in allr if x < 0)
    print("  %-6s 全池 ρ<0 比例 = %d/%d = %.1f%%   全池 min ρ = %+.5f"
          % ("", neg, len(allr), 100.0 * neg / len(allr), min(allr)))
    # S1 的 top-4 与实际最优(|a-t|最小且ρ≥0.5)的差距
    best_ok = min((r["d"] for r in pool if m_rho(r["a"])[1] >= 0.5), default=float("nan"))
    print("  %-6s 池内『ρ≥0.5』可达的最小 |a−t| = %.5f" % ("", best_ok))
    res[lam] = (r1, r2)
