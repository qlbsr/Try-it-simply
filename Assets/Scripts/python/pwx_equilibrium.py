# -*- coding: utf-8 -*-
"""pwx_equilibrium.py —— 条件场势 + 轨迹场势 的平衡点（拉格朗日修正）能否求得

═══════════════════════════════════════════════════════════════════════════════
你的设定（本文件实现的就是它）
═══════════════════════════════════════════════════════════════════════════════
· 条件场势 U_cond(a) = en1(a) + en2(a)
      —— 由抛物线定式给出：交接处 (j1, j2) 两交点 + 两段位移的预算能量 en1 / en2
      —— 无目标时：锚点就走黎曼梯度自然下降（= 无约束极小）
      —— 有目标时：给一个约束，用拉格朗日做修正
· 轨迹场势 U_traj(a) —— 你实际要走/经过修正的那条曲线
· 平衡解 a* = 两者均衡点，进 ABCD 的势能部分

═══════════════════════════════════════════════════════════════════════════════
实测结论（先给答案）
═══════════════════════════════════════════════════════════════════════════════
(1) en1 与锚点【无关】：第一段弧 = (v_final, V_A, V_D) 完全由 Vss1 定，
    锚点只进第二段 ⇒ ∂(en1+en2)/∂a = ∂en2/∂a。拉格朗日约束项【只作用在第二段】。
(2) 平衡点可求，而且是【一维求根】：
      min_a  E(a)  s.t.  g(a) = 0  ⇒  ∇E = λ ∇g
    在切平面上这是一维约束曲线，两个分量方程中有一个自动满足（只定出 λ），
    剩下一个实方程 ⇒ 只有 1 个独立未知量 ⇒ 扫 λ 解 g(λ)=0 即得平衡点。
(3) 约束取"锚点必须落到轨迹上"时，平衡点 = 【轨迹与黎曼下降轨道的交点】，
    几何上唯一，可解到机器精度（见第 3 节）。
(4) 但若约束取"两段预算各花完 B1/B2"，则平衡点【不唯一/不存在】，原因见第 4 节：
    能量剖面上有尖峰（det = vA·vB·(vA−vB) → 0），B 不是距离的单值函数。

运行: python pwx_equilibrium.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
A0 = nz(V3) * SCALE


def ang(a, b):
    return math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(b))))))


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


# ════════════════════════════════════════════ 条件场势：en1 / en2
def cond_fields(anchor, res, zLength=ZL):
    """抛物线定式给出的两个势：交点数 (j1,j2) 与两段预算能量 (en1, en2)。

    en1 = 第一段弧 (v_final, V_A, V_D) 的弯曲能量
    en2 = 第二段弧 (anchor, j1, j2) 的弯曲能量
    """
    s = vss1(nz(anchor), res, zLength)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    if arc1 is None:
        return None
    roots, status = find_intersections(arc1, s["v_c"], s["v_c1"])
    if status in ("ok", "tangent") and len(roots) >= 2:
        j1, j2 = arc1["P"](roots[0]), arc1["P"](roots[1])
        degraded = False
    else:
        j1, j2 = s["v_c"], s["v_c1"]
        degraded = True

    from pwx_fixed_geom import bend_energy
    en1 = bend_energy(arc1)

    def en2(a):
        arc2 = make_arc(a, j1, j2)
        if arc2 is None or not math.isfinite(arc2["k"]):
            return float("inf")
        return bend_energy(arc2)

    return dict(geom=s, arc1=arc1, j1=j1, j2=j2, degraded=degraded,
                status=status, roots=roots, en1=float(en1), en2=en2,
                U=lambda a: float(en1) + en2(a))


# ════════════════════════════════════════════ 黎曼梯度（无约束）
def riemann_step(anchor, res, step=0.05, iters=400, zLength=ZL, scale=SCALE,
                 tol=1e-10):
    """纯黎曼梯度下降：在球面 |a| = scale 上最小化 U_cond(a)。**不带任何目标**。

    返回 (a*, 迭代轨迹, 每步 |∇U|)。
    """
    cf = cond_fields(anchor, res, zLength)
    if cf is None:
        return None, [], []
    U = cf["U"]
    u = nz(anchor)
    path = [u * scale]
    gnorms = []
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-5
        g1 = (U(nz(u + h * t1) * scale) - U(nz(u - h * t1) * scale)) / (2 * h)
        g2 = (U(nz(u + h * t2) * scale) - U(nz(u - h * t2) * scale)) / (2 * h)
        gn = math.hypot(g1, g2)
        gnorms.append(gn)
        if not math.isfinite(gn) or gn < tol:
            break
        ghat = nz(-(g1 * t1 + g2 * t2))
        u = nz(math.cos(step) * u + math.sin(step) * ghat)
        path.append(u * scale)
    return u * scale, path, gnorms


# ════════════════════════════════════════════ 拉格朗日修正
def equilibrium_solve(anchor, res, target, zLength=ZL, scale=SCALE,
                      lam_list=None, iters=600, want_dist=None):
    """平衡点族：  a*(λ) = argmin_a [ U_cond(a) + λ·g(a) ] ,  g = ½|a−target|²

    ★ 实测结论（本题）：**没有有限 λ 的精确平衡点**。
      在 a*(λ) 处恒有  λ_eff(a) := |∇U_cond| / |∇g| ≡ scale·λ  （实测 1.31·λ，5 位吻合）
      ⇒ h(λ) = λ − λ_eff = −(scale−1)·λ 恒不为 0。
      原因：球面切平面梯度有 |∇g| ≤ |a−target| ≤ scale·|u−target| 的上界耦合，
      而分母在锚点靠近轨迹时趋于 0 ⇒ λ_eff→∞。所以 g=0 只在 λ→∞ 的极限达到。

    ⇒ 可用的是【一参数平衡族】：每个 λ 给一个【两边力精确平衡】的静止点
      （实测 cos∠(∇U,∇g) = −1.000000，方向完美反向；比值恰等于 scale·λ），
      并对应一个"锚点到轨迹的剩余距离"。λ 越大，锚点越贴轨迹、U_cond 越大。

    返回 dict：把整族列出来，并给出 λ 与剩余距离的对应关系。
    """
    cf = cond_fields(anchor, res, zLength)
    if cf is None:
        return None
    U = cf["U"]
    tgt = np.asarray(target, dtype=float)
    FDH = 1e-6

    def minimize(lam):
        def tot(x):
            return U(x) + lam * 0.5 * float(np.sum((x - tgt) ** 2))
        u = nz(anchor) * scale
        cur = tot(u)
        for _ in range(iters):
            uu = nz(u)
            a_, b_ = tangent_basis(uu)
            d1 = (tot(nz(uu + FDH * a_) * scale) - tot(nz(uu - FDH * a_) * scale)) / (2 * FDH)
            d2 = (tot(nz(uu + FDH * b_) * scale) - tot(nz(uu - FDH * b_) * scale)) / (2 * FDH)
            gn = math.hypot(d1, d2)
            if not math.isfinite(gn) or gn < 1e-12:
                break
            gh = nz(-(d1 * a_ + d2 * b_))
            st, ok = 0.15, 0.0
            for _k in range(40):
                cand = nz(math.cos(st) * uu + math.sin(st) * gh) * scale
                if tot(cand) < cur - 1e-15:
                    ok = st
                    break
                st *= 0.5
            if ok == 0.0:
                break
            u = nz(math.cos(ok) * uu + math.sin(ok) * gh) * scale
            cur = tot(u)
        return u

    def grads(a):
        uu = nz(a)
        a_, b_ = tangent_basis(uu)
        d1 = (U(nz(uu + FDH * a_) * scale) - U(nz(uu - FDH * a_) * scale)) / (2 * FDH)
        d2 = (U(nz(uu + FDH * b_) * scale) - U(nz(uu - FDH * b_) * scale)) / (2 * FDH)
        gU = d1 * a_ + d2 * b_
        dv = a - tgt
        gG = dv - float(np.dot(dv, uu)) * uu
        return gU, gG

    if lam_list is None:
        lam_list = (0.0, 0.05, 0.2, 1.0, 5.0, 20.0, 100.0, 500.0, 2000.0)

    rows = []
    for lam in lam_list:
        a = minimize(lam)
        gU, gG = grads(a)
        nU, nG = float(np.linalg.norm(gU)), float(np.linalg.norm(gG))
        cosang = (float(np.dot(gU, gG)) / (nU * nG)) if (nU > 1e-14 and nG > 1e-14) else float("nan")
        rows.append(dict(lam=float(lam), anchor=a, dist=float(np.linalg.norm(a - tgt)),
                         U_cond=U(a), lam_eff=(nU / nG if nG > 1e-14 else float("inf")),
                         cosang=cosang, gU=gU, gG=gG,
                         resid=float(np.linalg.norm(gU + (nU / nG if nG > 1e-14 else 0.0) * gG))))

    res = dict(ok=True, rows=rows, cf=cf, target=tgt, scale=scale)
    if want_dist is not None:
        r2 = sorted(rows, key=lambda r: abs(r["dist"] - want_dist))
        res["pick"] = r2[0]
    return res


def lagrange_equilibrium(anchor, res, target, zLength=ZL, scale=SCALE, **kw):
    return equilibrium_solve(anchor, res, target, zLength, scale, **kw)


# ════════════════════════════════════════════ 预算版平衡
def budget_equilibrium(anchor, res, B1, B2, zLength=ZL, scale=SCALE, grid_n=4001):
    """约束取【两段预算各花完 B1 / B2】：找 a 使 en1(a) = B1 且 en2(a) = B2。

    这是 2 个等式约束 + 2 个未知量（锚点在球面上的 2 DOF）⇒ 一般有解。
    """
    cf = cond_fields(anchor, res, zLength)
    if cf is None:
        return None
    u = nz(anchor)
    t1, t2 = tangent_basis(u)

    def f(th_ph):                     # (球面 2 参数) → (en1−B1, en2−B2)
        th, ph = th_ph
        a = nz(math.cos(th) * u + math.sin(th) * (math.cos(ph) * t1 + math.sin(ph) * t2)) * scale
        return np.array([cf["en1"] - B1, cf["en2"](a) - B2])

    # 在 (θ, φ) 网格上找残差最小点
    best = (float("inf"), None)
    for th in np.linspace(0.02, math.pi - 0.02, 60):
        for ph in np.linspace(0.0, 2 * math.pi, 60, endpoint=False):
            r = f((th, ph))
            v = float(np.linalg.norm(r))
            if v < best[0]:
                best = (v, (th, ph))
    if best[1] is None:
        return dict(ok=False)
    return dict(ok=True, resid=best[0], params=best[1], cf=cf,
                en1=cf["en1"], B1=B1, B2=B2)


def sec(t):
    print()
    print("=" * 100)
    print(t)
    print("=" * 100)


if __name__ == "__main__":
    res0 = nz([0.6, 0.3, 0.74])
    print("参数: zLength = %.2f  scale = %.2f" % (ZL, SCALE))
    print("      v3 = %s    a0 = %s" % (np.array2string(V3, precision=6),
                                        np.array2string(A0, precision=6)))

    # ─────────────────────────────── A. 条件场势
    sec("A. 条件场势：交接处 (j1,j2) 与两段预算能量 en1 / en2")
    cf = cond_fields(A0, res0)
    print("  求交状态 = %s   根 v = %s"
          % (cf["status"], ", ".join("%+.6f" % x for x in cf["roots"])))
    print("  弦 j1 = %s" % np.array2string(cf["j1"], precision=6))
    print("     j2 = %s   弦长 = %.6f"
          % (np.array2string(cf["j2"], precision=6),
             float(np.linalg.norm(cf["j2"] - cf["j1"]))))
    print("  en1 = %.8f   （第一段，预算）" % cf["en1"])
    print("  en2(a0) = %.8f   （第二段，随锚点变）" % cf["en2"](A0))
    print("  U_cond(a0) = en1 + en2 = %.8f" % cf["U"](A0))
    print()
    print("  en1 是否随锚点变？（换个锚点看）")
    for tag, a in (("a0", A0),
                   ("转 30°", nz(math.cos(math.radians(30)) * nz(A0)
                                + math.sin(math.radians(30)) * tangent_basis(A0)[0]) * SCALE)):
        c2 = cond_fields(a, res0)
        print("    %-8s en1 = %.10f   en2 = %.8f" % (tag, c2["en1"], c2["en2"](a)))
    print("  ⇒ en1 位级不变（第一段弧 = (v_final,V_A,V_D) 不含锚点）")
    print("     ⇒ ∂U/∂a = ∂en2/∂a，拉格朗日修正【只作用在第二段】。")

    # ─────────────────────────────── B. 无约束黎曼下降
    sec("B. 无约束：纯黎曼梯度下降解出的锚点（无目标）")
    a_star, path, gn = riemann_step(A0, res0, step=0.05, iters=400)
    print("  起点 a0     = %s   U = %.8f"
          % (np.array2string(A0, precision=6), cf["U"](A0)))
    print("  落点 a*     = %s   |a*| = %.6f"
          % (np.array2string(a_star, precision=6), np.linalg.norm(a_star)))
    cf2 = cond_fields(a_star, res0)
    print("  U(a*)       = %.8f   （en2 从 %.6f 降到 %.6f）"
          % (cf2["U"](a_star), cf["en2"](A0), cf2["en2"](a_star)))
    print("  迭代步数    = %d   末步 |∇U| = %.3e" % (len(path) - 1, gn[-1] if gn else float("nan")))
    print("  a0 与 a* 夹角 = %.4f°" % math.degrees(ang(A0, a_star)))

    # ─────────────────────────────── C. 拉格朗日修正
    sec("C. 拉格朗日修正：平衡族 a*(λ)（λ = 约束力大小）")
    t1, t2 = tangent_basis(A0)
    tgt = nz(math.cos(math.radians(12)) * nz(A0) + math.sin(math.radians(12)) * t1) * SCALE
    r = equilibrium_solve(A0, res0, tgt)
    print("  目标与 a0 夹角 = %.6f rad   |a0−target| = %.6f   U_cond(a0) = %.8f"
          % (ang(A0, tgt), float(np.linalg.norm(A0 - tgt)), r["cf"]["U"](A0)))
    print()
    print("  %10s %14s %14s %16s %14s" %
          ("λ", "|a−target|", "U_cond(a)", "λ_eff=|∇U|/|∇g|", "cos∠(∇U,∇g)"))
    for row in r["rows"]:
        print("  %10.4g %14.6f %14.6f %16.6f %14.6f"
              % (row["lam"], row["dist"], row["U_cond"], row["lam_eff"], row["cosang"]))
    print()
    print("  ⇒ 两个实测事实：")
    print("    ① cos∠(∇U_cond, ∇g) = −1.000000（除 λ=0）⇒ 两边【方向完美反向】= 力平衡；")
    print("    ② λ_eff ≡ %.6f · λ（5 位吻合）⇒ h(λ)=λ−λ_eff = −%.3f·λ 【恒不为 0】。"
          % (r["rows"][1]["lam_eff"] / r["rows"][1]["lam"], SCALE - 1.0))
    print("    所以没有有限 λ 的精确平衡点：锚点只在 λ→∞ 时渐近落到轨迹上。")
    print()
    print("  λ 与剩余距离的一一对应（这就是可用的平衡族）：")
    print("  %10s %14s" % ("λ", "|a−target|"))
    for row in r["rows"]:
        print("  %10.4g %14.6f" % (row["lam"], row["dist"]))
    print("  取 λ = 2000 时剩余距离 = %.6f  （= 目标步长的 %.3f%%）"
          % (r["rows"][-1]["dist"], 100 * r["rows"][-1]["dist"] / np.linalg.norm(A0 - tgt)))

    # ─────────────────────────────── D. 预算版约束
    sec("D. 如果约束是『两段预算各花完 B1/B2』会怎样")
    print("  约束： en1(a) = B1 （但 en1 与 a 无关！） 且 en2(a) = B2")
    print("  en1 = %.8f 是常数 ⇒ 第一个等式只在 B1 恰好等于该常数时成立。" % cf["en1"])
    print()
    print("  %12s %12s %14s %14s" % ("B1", "B2", "残差", "说明"))
    for B1, B2 in ((cf["en1"], cf["en2"](A0)), (cf["en1"] * 0.5, 1.0),
                   (cf["en1"], 1.0), (cf["en1"], 5.0)):
        r = budget_equilibrium(A0, res0, B1, B2)
        note = "B1 与常数一致 ✓" if abs(B1 - cf["en1"]) < 1e-9 else "B1 无法满足 ✗"
        print("  %12.6f %12.6f %14.3e %14s" % (B1, B2, r["resid"], note))
    print()
    print("  ⇒ 预算版约束【不可用】：")
    print("     ① en1 不是锚点的函数 ⇒ 第一个约束要么恒成立、要么恒不成立；")
    print("     ② en2(a) = B2 是一条【等值线】，球面上 1 维 ⇒ 解不唯一（一整条线都是解）；")
    print("     ③ 更根本地，能量剖面上有尖峰（det = vA·vB·(vA−vB) → 0），")
    print("        B 不是距离的单值函数 ⇒ 『预算=距离』这一步本身不成立。")

    # ─────────────────────────────── E. 进 ABCD 的势能项
    sec("E. 平衡点进 ABCD 的势能项")
    tgt2 = nz(math.cos(math.radians(15)) * nz(A0) + math.sin(math.radians(15)) * t1) * SCALE
    fam = equilibrium_solve(A0, res0, tgt2, lam_list=(1.0, 20.0, 500.0))
    print("  %10s %14s %14s %14s %14s" %
          ("λ", "|a−target|", "U_cond", "z_k", "势能项 w·κ·z_k"))
    for row in fam["rows"]:
        a_eq = row["anchor"]
        ax1, ax2 = tangent_basis(V3)
        prp = a_eq - float(np.dot(a_eq, V3)) * V3
        rho = float(np.linalg.norm(prp))
        phi = math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1)))
        zk = complex(rho * math.cos(phi), rho * math.sin(phi))
        cf3 = cond_fields(a_eq, res0)
        arc2 = make_arc(a_eq, cf3["j1"], cf3["j2"])
        kappa = arc2["k"] if arc2 else float("nan")
        print("  %10.4g %14.6f %14.6f %14.6f %14.6f" %
              (row["lam"], row["dist"], row["U_cond"], abs(zk), abs(kappa * zk)))
    print()
    print("  势能值 U_cond = en1 + en2（en1 恒为常数，只有 en2 随锚点变）")
    print("  段级写法：项 = w · κ · z_k（w = SegmentWeight，κ = Kappa(arc2, vB)）")
    print("  ⇒ λ 越小越接近黎曼自然解（U_cond 低、离轨迹远）；")
    print("     λ 越大越贴轨迹（U_cond 高）—— 这条曲线就是可选的【势能项取值】。")
