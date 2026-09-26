# -*- coding: utf-8 -*-
"""控制变量:排序键 × ρ 门槛 的净效果

三组（唯一差别是"从撒点池里选谁做多起点上升的起点"）：

  C0   排序键 |a−t|      无 ρ 门槛        ← 基准
  C1   排序键 |a−t|      ρ ≥ 0.5          → C1−C0 = ρ 门槛净效果
  C2   排序键 U+λg       无 ρ 门槛（= S1）  → C2−C0 = 排序键净效果
                                          → C1−C2 = 交互

控制住的量：
  · 同一撒点池（每轮 n=300，同 seed）
  · 同一下降落点（每个起点先跑一次 descend_raw，三组共用）
  · 同一 λ 调度（固定 6 轮 λ_k = λ*·3^k，**不因 g_tol 提前停**）

每轮固定 3 次上升（每个候选一次），保证计算预算可比。

运行: python pwx_control_ab.py
"""
import math
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, arc_energy_scalar,
                      sphere_grad, nz, vlen, vangle, ascent_fixed,
                      threshold_lambda, descend_raw, RHO)

cf = CondField(Q1, Q2)

# ── ρ 计算（口径已由 pwx_rho_audit.py 检查 4 确认：ucond 与 ucond_raw 等价）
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
        out.append(dict(a=a, U=u, g=0.5 * float(np.dot(d, d)), d=vlen(d),
                        rho=rho_of(a)))
    return out


def pick(pl, lam, mode, keep=3, rho_min=0.5):
    """mode: 0=C0(|a-t|,无门槛)  1=C1(|a-t|,ρ≥0.5)  2=C2(U+λg,无门槛)"""
    if mode == 1:
        cand = [r for r in pl if r["rho"] >= rho_min]
    else:
        cand = pl
    if not cand:
        return []
    if mode == 2:
        return sorted(cand, key=lambda r: r["U"] + lam * r["g"])[:keep]
    return sorted(cand, key=lambda r: r["d"])[:keep]


N_ROUNDS = 6
KEEP = 3
TB = 3.0
# λ 序列的命令基：**不能**从下降终点算（那里已是能量极小 ⇒ λ*≈1e-4，
# 整个序列落在 1e-2 以下，三组都退化成"几乎不动"，对照作废）。
# 用 A0 处的阈值作为命令基，让序列覆盖工作区间（λ*·3^0 .. λ*·3^5）。
LAM_BASE = None      # 运行时用 threshold_lambda(cf, A0, TARGET) 填


def run_config(mode, start, lam0):
    """固定 λ 序列，跑完 N_ROUNDS 轮；返回落点、每轮的 (λ, g, 选中起点的 min ρ, 坏点数)"""
    tgt = np.asarray(TARGET, dtype=float)
    cur = np.asarray(start, dtype=float)
    rows = []
    inner_total = 0
    bad_total = 0
    for k in range(N_ROUNDS):
        lam = lam0 * (RHO ** k)
        pl = pool(lam)
        sel = pick(pl, lam, mode, KEEP)
        if not sel:
            rows.append((lam, float("nan"), float("nan"), 0, 0))
            continue
        rs = [r["rho"] for r in sel]
        bad = sum(1 for x in rs if x < 0)
        bad_total += bad
        best, bt = None, float("inf")
        for r in sel:
            a, used = ascent_fixed(cf, r["a"], tgt, lam, 0, TB)
            inner_total += used
            d = a - tgt
            t = cf.ucond(a) + lam * 0.5 * float(np.dot(d, d))
            if math.isfinite(t) and t < bt:
                bt, best = t, a
        # 以 a0 为保底
        a0x, used0 = ascent_fixed(cf, cur, tgt, lam, 0, TB)
        inner_total += used0
        d0 = a0x - tgt
        t0 = cf.ucond(a0x) + lam * 0.5 * float(np.dot(d0, d0))
        if t0 < bt:
            bt, best = t0, a0x
        g = 0.5 * float(np.dot(best - tgt, best - tgt))
        rows.append((lam, g, min(rs), bad, vlen(best - tgt)))
        cur = best
    return cur, rows, inner_total, bad_total


if __name__ == "__main__":
    print("=" * 104)
    print("控制变量:排序键 × ρ 门槛")
    print("=" * 104)
    print("  固定 λ 序列: λ_k = λ*·%.1f^k , k = 0..%d（不因 g_tol 提前停）" % (RHO, N_ROUNDS - 1))
    print("  每轮撒点 300、固定 3 个候选 + a0 保底、每次上升预算 %.0fs" % TB)
    print()

    LAM_BASE = threshold_lambda(cf, A0, TARGET)
    print("  命令基 LAM_BASE = λ*(A0) = %.4f  ⇒ λ 序列 = %s"
          % (LAM_BASE, ", ".join("%.4g" % (LAM_BASE * RHO ** k) for k in range(N_ROUNDS))))
    print()
    rng = np.random.default_rng(5)
    starts_raw = [nz(rng.normal(size=3)) * SCALE for _ in range(4)]
    # 固定下降终点（三组共用）
    starts = []
    print("  固定起点（下降终点）：")
    for i, s in enumerate(starts_raw):
        d0, _ = descend_raw(cf, s, time_budget=1.5)
        starts.append(d0)
        print("    #%d  %s   |a−t| = %.5f" %
              (i, np.array2string(d0, precision=5), vlen(d0 - TARGET)))
    print()

    results = {}
    for mode, name in ((0, "C0 |a-t|, 无门槛"), (1, "C1 |a-t|, ρ≥0.5"),
                       (2, "C2 U+λg, 无门槛(=S1)")):
        print("=" * 104)
        print("  %s" % name)
        print("=" * 104)
        print("  %3s %6s %10s %12s %10s %8s %10s %8s" %
              ("#", "轮", "λ", "g", "选中minρ", "坏点", "|a−t|", "累计步"))
        ends, gs, bad_tot, inner_tot = [], [], 0, 0
        t0 = time.time()
        for i, st in enumerate(starts):
            end, rows, inner, bad = run_config(mode, st, LAM_BASE)
            ends.append(end)
            gs.append(0.5 * float(np.dot(end - TARGET, end - TARGET)))
            bad_tot += bad
            inner_tot += inner
            for k, (lam, g, mn, bd, dist) in enumerate(rows):
                print("  %3d %6d %10.4g %12.4e %+10.5f %8d %10.5f %8d"
                      % (i, k, lam, g, mn, bd, dist, inner))
            print("      #%d 末点 |a−t| = %.5f   累计内层步 = %d" % (i, vlen(end - TARGET), inner))
        mx = 0.0
        for i in range(len(ends)):
            for j in range(i + 1, len(ends)):
                mx = max(mx, vangle(ends[i], ends[j]))
        gmin, gmax = min(gs), max(gs)
        results[mode] = dict(mx=mx, gmin=gmin, gmax=gmax, bad=bad_tot,
                             inner=inner_tot, sec=time.time() - t0,
                             enddist=float(np.mean([vlen(e - TARGET) for e in ends])))
        print()
        print("    落点两两最大夹角 = %.4f°" % mx)
        print("    g 范围 = [%.4e, %.4e]   分散度 = %.1f%%"
              % (gmin, gmax, 100 * (gmax - gmin) / max(gmin, 1e-30)))
        print("    选到 ρ<0 的次数 = %d    累计内层步 = %d    耗时 %.0fs"
              % (bad_tot, inner_tot, time.time() - t0))
        print()

    print("=" * 104)
    print("归因表")
    print("=" * 104)
    print("  %-26s %12s %14s %14s %12s %8s" %
          ("组", "落点夹角°", "g 范围", "g 分散度", "坏点次数", "内层步"))
    for mode, name in ((0, "C0 |a-t|, 无门槛"), (1, "C1 |a-t|, ρ≥0.5"),
                       (2, "C2 U+λg, 无门槛(=S1)")):
        r = results[mode]
        print("  %-26s %12.4f %6.2e~%6.2e %13.1f%% %12d %8d"
              % (name, r["mx"], r["gmin"], r["gmax"],
                 100 * (r["gmax"] - r["gmin"]) / max(r["gmin"], 1e-30), r["bad"], r["inner"]))
    print()
    c0, c1, c2 = results[0], results[1], results[2]
    print("  C1 − C0 （ρ 门槛净效果）:")
    print("     落点夹角 %+.4f°   g 分散度 %+.1f 个百分点   坏点 %+d   内层步 %+d"
          % (c1["mx"] - c0["mx"],
             100 * (c1["gmax"] - c1["gmin"]) / max(c1["gmin"], 1e-30)
             - 100 * (c0["gmax"] - c0["gmin"]) / max(c0["gmin"], 1e-30),
             c1["bad"] - c0["bad"], c1["inner"] - c0["inner"]))
    print("  C2 − C0 （排序键净效果）:")
    print("     落点夹角 %+.4f°   g 分散度 %+.1f 个百分点   坏点 %+d   内层步 %+d"
          % (c2["mx"] - c0["mx"],
             100 * (c2["gmax"] - c2["gmin"]) / max(c2["gmin"], 1e-30)
             - 100 * (c0["gmax"] - c0["gmin"]) / max(c0["gmin"], 1e-30),
             c2["bad"] - c0["bad"], c2["inner"] - c0["inner"]))
    print("  C1 − C2 （交互）:")
    print("     落点夹角 %+.4f°   坏点 %+d   内层步 %+d"
          % (c1["mx"] - c2["mx"], c1["bad"] - c2["bad"], c1["inner"] - c2["inner"]))
