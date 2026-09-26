# -*- coding: utf-8 -*-
"""快速通道检验：上升阶段到底是"先低能量再贴目标"还是"直接贴目标"

判据（都在 (U_cond, |a−target|) 平面上看）：
  D0  下降终点                   —— 低能量起点
  A_k 第 k 轮上升后的落点         —— 沿 λ 序列

两种可能的走向：
  【快速通道】 U 保持低位（≈U0）或继续下降，同时 d 单调减  ← 先低能量再贴目标
  【直接拽向目标】 d 减得快，但 U 明显反弹                ← 被 λ 拖出低能量区

对每组同时记录：
  · U_k / U0 的比值（能量是否被抬高）
  · d_k / d0 的下降速度
  · 途中是否经过比 U0 更低的能量（"先降下去"的证据）

运行: python pwx_fastlane.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, arc_energy_scalar,
                      sphere_grad, nz, vlen, vangle, ascent_fixed,
                      threshold_lambda, descend_raw, RHO)

cf = CondField(Q1, Q2)
N_ROUNDS = 6
KEEP = 3
TB = 3.0
LAM_BASE = None


def u_of(a):
    e, _Z, _k = arc_energy_scalar(a, cf.q1, cf.q2)
    return e if math.isfinite(e) else float("inf")


_mc = {}


def rho_of(a):
    key = (round(float(a[0]), 10), round(float(a[1]), 10), round(float(a[2]), 10))
    v = _mc.get(key)
    if v is not None:
        return v

    def mfun(x):
        _e, Z, k = arc_energy_scalar(x, cf.q1, cf.q2)
        return cf.margin(Z, k)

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


def pool(lam, n=300, seed=12345):
    rng = np.random.default_rng(seed)
    tgt = np.asarray(TARGET, dtype=float)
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
        out.append(dict(a=a, U=u, g=0.5 * float(np.dot(d, d)), d=vlen(d), rho=rho_of(a)))
    return out


def run(mode, start, lam_base):
    """返回到达轨迹 [(阶段名, λ, U, d, |∇U|)]"""
    tgt = np.asarray(TARGET, dtype=float)
    out = []
    cur = np.asarray(start, dtype=float)
    u0, d0 = u_of(cur), vlen(cur - tgt)
    out.append(("D0 下降终点", 0.0, u0, d0, _gnu(cur)))
    for k in range(N_ROUNDS):
        lam = lam_base * (RHO ** k)
        pl = pool(lam)
        if mode == 1:
            cand = [r for r in pl if r["rho"] >= 0.5]
        else:
            cand = pl
        if mode == 2:
            sel = sorted(cand, key=lambda r: r["U"] + lam * r["g"])[:KEEP]
        else:
            sel = sorted(cand, key=lambda r: r["d"])[:KEEP]
        best, bt = None, float("inf")
        for r in sel:
            a, _u = ascent_fixed(cf, r["a"], tgt, lam, 0, TB)
            dd = a - tgt
            t = cf.ucond(a) + lam * 0.5 * float(np.dot(dd, dd))
            if math.isfinite(t) and t < bt:
                bt, best = t, a
        ax, _u = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        dx = ax - tgt
        tx = cf.ucond(ax) + lam * 0.5 * float(np.dot(dx, dx))
        if tx < bt:
            bt, best = tx, ax
        cur = best
        out.append(("A%d λ=%.4g" % (k, lam), lam, u_of(cur), vlen(cur - tgt), _gnu(cur)))
    return out


def _gnu(a):
    g1, g2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    return math.hypot(g1, g2)


if __name__ == "__main__":
    LAM_BASE = threshold_lambda(cf, A0, TARGET)
    print("=" * 104)
    print("快速通道检验：先低能量再贴目标，还是直接拽向目标")
    print("=" * 104)
    print("  λ 序列 = %s" % ", ".join("%.4g" % (LAM_BASE * RHO ** k) for k in range(N_ROUNDS)))
    print()

    rng = np.random.default_rng(5)
    starts = []
    for _ in range(4):
        d0, _u = descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)
        starts.append(d0)

    for mode, name in ((0, "C0 |a−t| 无门槛"), (1, "C1 |a−t| ρ≥0.5"),
                       (2, "C2 U+λg 无门槛(=S1)")):
        print("=" * 104)
        print("  %s" % name)
        print("=" * 104)
        print("  %3s %-16s %12s %14s %14s %10s %10s" %
              ("#", "阶段", "λ", "U_cond", "|a−t|", "U/U0", "d/d0"))
        for i, st in enumerate(starts):
            traj = run(mode, st, LAM_BASE)
            u0, d0 = traj[0][2], traj[0][3]
            umin = min(t[2] for t in traj)
            umin_stage = min(traj, key=lambda t: t[2])[0]
            for (nm, lam, u, d, gn) in traj:
                print("  %3d %-16s %12.4g %14.4e %14.5f %10.4f %10.5f"
                      % (i, nm, lam, u, d, u / max(u0, 1e-300), d / max(d0, 1e-300)))
            print("      → U 最低 = %.4e（在 %s），比起点低 %.1f%%；d 从 %.5f 收到 %.5f"
                  % (umin, umin_stage, 100 * (1 - umin / max(u0, 1e-300)),
                     d0, traj[-1][3]))
            print()
