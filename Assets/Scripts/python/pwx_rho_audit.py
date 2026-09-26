# -*- coding: utf-8 -*-
"""ρ 自检：4 → 1 → 2 → 3

背景：两个脚本给出互相矛盾的数字
  · pwx_barrier_select.py 报「全池 ρ<0 比例 17%」
  · pwx_rule_improve.py  报「S1 选中的点 min ρ=+0.81」，却统计到「选坏点 9 次」
同 λ 下不可能同时成立。本文件按顺序排查。

检查 4：两个脚本的 ρ 是不是同一个量（含 ucond vs ucond_raw 的定义差）
检查 1：池内 ρ 分布，看能否复现 17%
检查 2：S1/S2 各自实际选中的点及其 ρ（并按 λ 分轮打印）
检查 3：m/ρ 对数值差分步长 h 的敏感性

运行: python pwx_rho_audit.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, A0, TARGET,
                      arc_energy_scalar, sphere_grad, tangent_basis, nz,
                      vlen, vangle, threshold_lambda, RHO)

cf = CondField(Q1, Q2)


# ═══════════════════════════════════════ ρ / m 的【参数化】实现
def rho_impl(a, use_ucond, h_m=1e-5, h_u=1e-6):
    """统一实现，用开关区分定义差异。

    use_ucond=True  ⇒ 能量梯度用 cf.ucond（含障碍）—— pwx_barrier_select 的定义
    use_ucond=False ⇒ 能量梯度用 cf.ucond_raw（不含障碍）—— pwx_rule_improve 的定义
    松弛方向 ŝ 一律由 m 的切向梯度给出（两个脚本都一样）。
    """
    def mfun(x):
        _e, Z, k = arc_energy_scalar(x, cf.q1, cf.q2)
        return cf.margin(Z, k)

    def mval(x):
        _e, Z, k = arc_energy_scalar(x, cf.q1, cf.q2)
        return cf.margin(Z, k)

    g1, g2, t1, t2 = sphere_grad(mfun, a, cf.scale, h=h_m)
    gm = t1 * g1 + t2 * g2
    nm = vlen(gm)
    m = mval(a)
    if nm < 1e-300:
        return m, 0.0
    shat = nz(gm)

    if use_ucond:
        u1, u2, _, _ = sphere_grad(cf.ucond, a, cf.scale, h=h_u)
    else:
        u1, u2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=h_u)
    gU = t1 * u1 + t2 * u2
    nu = vlen(gU)
    rho = float(np.dot(nz(gU), shat)) if nu > 1e-300 else 0.0
    return m, rho


def rand_pt(rng):
    return nz(rng.normal(size=3)) * SCALE


def feasible_pt(rng, tries=200):
    for _ in range(tries):
        a = rand_pt(rng)
        ok, _ = cf.feasible(a)
        if ok:
            return a
    return None


print("=" * 100)
print("检查 4：两个脚本的 ρ 是不是同一个量")
print("=" * 100)
rng = np.random.default_rng(7)
pts = []
while len(pts) < 40:
    a = feasible_pt(rng)
    if a is not None:
        pts.append(a)

diffs, r_cond, r_raw = [], [], []
for a in pts:
    m1, r1 = rho_impl(a, use_ucond=True)
    m2, r2 = rho_impl(a, use_ucond=False)
    r_cond.append(r1)
    r_raw.append(r2)
    diffs.append(abs(r1 - r2))
diffs = np.array(diffs)
r_cond = np.array(r_cond)
r_raw = np.array(r_raw)
print("  40 个可行点：")
print("    ρ(ucond)     : min %+.5f  中位 %+.5f  max %+.5f" %
      (r_cond.min(), np.median(r_cond), r_cond.max()))
print("    ρ(ucond_raw) : min %+.5f  中位 %+.5f  max %+.5f" %
      (r_raw.min(), np.median(r_raw), r_raw.max()))
print("    |Δρ|         : max %.3e   中位 %.3e" % (diffs.max(), np.median(diffs)))
print("    ρ<0 个数     : ucond %d/40   ucond_raw %d/40" %
      (int((r_cond < 0).sum()), int((r_raw < 0).sum())))
print()
if diffs.max() < 1e-3:
    print("    ⇒ 判据通过：两个定义给出同一个 ρ（差异 < 1e-3）")
else:
    print("    ⇒ 判据【不通过】：两个定义给出不同的 ρ ⇒ 后续统计需统一口径")
print()

print("=" * 100)
print("检查 1：池内 ρ 分布，能否复现 17%")
print("=" * 100)
for tag, use_u in (("ucond（barrier_select 的口径）", True),
                   ("ucond_raw（rule_improve 的口径）", False)):
    rng2 = np.random.default_rng(7)
    rs = []
    n_try = 0
    while len(rs) < 387 and n_try < 3000:
        n_try += 1
        a = rand_pt(rng2)
        ok, _ = cf.feasible(a)
        if not ok:
            continue
        if not math.isfinite(cf.ucond(a)):
            continue
        _m, r = rho_impl(a, use_ucond=use_u)
        rs.append(r)
    rs = np.array(rs)
    neg = int((rs < 0).sum())
    print("  %-32s n=%d   min %+.5f  中位 %+.5f  max %+.5f   ρ<0: %d (%.1f%%)"
          % (tag, len(rs), rs.min(), np.median(rs), rs.max(), neg,
             100.0 * neg / len(rs)))
print()
print("    对照：pwx_barrier_select.py 报 17.0%（50/294）、pwx_rule_improve.py 报 0 次")
print()

print("=" * 100)
print("检查 2：S1/S2 各自选中的点（按 λ 分轮）")
print("=" * 100)


def pool(lam, n=120, seed=12345):
    rng3 = np.random.default_rng(seed)
    tgt = np.asarray(TARGET, dtype=float)
    out = []
    for _ in range(n):
        a = nz(rng3.normal(size=3)) * cf.scale
        ok, _i = cf.feasible(a)
        if not ok:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        d = a - tgt
        out.append(dict(a=a, U=u, g=0.5 * float(np.dot(d, d)), d=vlen(d)))
    return out


def pick_S1(pl, lam, keep=3):
    return sorted(pl, key=lambda r: r["U"] + lam * r["g"])[:keep]


def pick_S2(pl, lam, keep=3, rho_min=0.5):
    cand = [r for r in pl if rho_impl(r["a"], use_ucond=False)[1] >= rho_min]
    return sorted(cand, key=lambda r: r["d"])[:keep]


lam0 = threshold_lambda(cf, A0, TARGET)
print("  λ 调度：从 λ*(a0)=%.4f 开始 ×%.1f" % (lam0, RHO))
print()
print("  %10s %-6s %10s %10s %10s %10s" %
      ("λ", "规则", "候选数", "min ρ", "max ρ", "#ρ<0", ))
for k in range(8):
    lam = lam0 * (RHO ** k)
    pl = pool(lam)
    for tag, sel in (("S1", pick_S1(pl, lam)), ("S2", pick_S2(pl, lam))):
        if not sel:
            print("  %10.4g %-6s %10d %10s %10s %10s" % (lam, tag, 0, "—", "—", "—"))
            continue
        rs = [rho_impl(r["a"], use_ucond=False)[1] for r in sel]
        print("  %10.4g %-6s %10d %+10.5f %+10.5f %10d"
              % (lam, tag, len(sel), min(rs), max(rs), sum(1 for x in rs if x < 0)))
print()
print("  ⇒ 看 #ρ<0 随 λ 怎么变：若只在大 λ 出现 ⇒ 解释 A（λ 依赖）成立")
print()

print("=" * 100)
print("检查 3：m/ρ 对差分步长 h 的敏感性")
print("=" * 100)
a_test = feasible_pt(np.random.default_rng(0))
print("  测试点 a = %s" % np.array2string(a_test, precision=6))
print("  %10s %14s %14s %14s %14s" %
      ("h_m", "m", "ρ (ucond)", "ρ (ucond_raw)", "|Δρ|"))
base_cond = base_raw = None
for h in (1e-4, 1e-5, 1e-6, 1e-7):
    m1, r1 = rho_impl(a_test, True, h_m=h)
    m2, r2 = rho_impl(a_test, False, h_m=h)
    if base_raw is None:
        base_cond, base_raw = r1, r2
    print("  %10.0e %14.6f %+14.6f %+14.6f %14.3e"
          % (h, m1, r1, r2, abs(r2 - base_raw)))
print()
print("  判据：Δρ 相对变化 < 1% 则数值梯度可信；> 10% 则需解析 ρ")
rel = abs(rho_impl(a_test, False, h_m=1e-4)[1] - rho_impl(a_test, False, h_m=1e-7)[1]) \
    / max(abs(base_raw), 1e-12)
print("  h 从 1e-4 到 1e-7 的相对变化 = %.2f%%  ⇒ %s"
      % (100 * rel, "可信" if rel < 0.01 else ("边界" if rel < 0.10 else "不可信")))
