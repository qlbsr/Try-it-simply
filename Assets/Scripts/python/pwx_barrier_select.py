# -*- coding: utf-8 -*-
"""壁垒对齐筛选：为什么不能用"走最远的点"做上升起点

═══════════════════════════════════════════════════════════════════════════════
问题
═══════════════════════════════════════════════════════════════════════════════
撒点池里选谁做上升起点？直觉是"离 target 最近"或"能量最低"。
但用户指出：**不能用"走最远的点"** —— 因为那个点没有壁垒，
一旦把它记进解里，解不唯一、记忆无效。

═══════════════════════════════════════════════════════════════════════════════
数学化
═══════════════════════════════════════════════════════════════════════════════
壁垒 B(a)：由退化面给出
    B(a) = Bar(Z/Zmin) + Bar(t/Tmin)，t = |k|·Z  （Bar 在 0 处=1、在 1 处=0）
    B = 0  ⇒ 远离退化面（无约束）
    B > 0  ⇒ 被壁垒顶住（有约束）

两个关键量（都在球面切平面里）：
    壁垒力         b(a) = |∇B(a)|_⊥
    等值线对齐度   â(a) = ⟨ĝ_U, ĝ_B⟩ = cos∠(∇U_⊥, ∇B_⊥)

含义：
    â → +1 ：∇U 与 ∇B 同向 ⇒ 解被"能量下降"与"壁垒回升"共同钉住
                           ⇒ 等值线与壁垒的切点 ⇒ 【唯一】
    â →  0 ：两者正交 ⇒ 该方向上壁垒不做功 ⇒ 解自由 ⇒ 【不唯一】
    â → −1 ：反向 ⇒ 可以无限下降（无界）

⇒ 筛选规则：**只收 â ≥ 阈值 且 b ≥ 阈值的点**；
   "走最远的点"通常落在 â→0 或 b→0 上，必须排除。

运行: python pwx_barrier_select.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, A0, TARGET, H_CAP,
                      arc_energy_scalar, tangent_basis, reject, geodesic,
                      vlen, vangle, nz, sphere_grad)

cf = CondField(Q1, Q2)


# ═════════════════════════════════════════════ 壁垒余量（正确的定义）
def margins(a):
    """两个约束的相对余量（≥0 即可行，=0 即在边界上）"""
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    mZ = Z / cf.zmin - 1.0
    mT = (abs(k) * Z) / cf.tmin - 1.0
    return mZ, mT, Z, k, e


def _u_of(a):
    return cf.ucond_raw(a)[0]


def select_score(a, h=1e-5):
    """壁垒对齐筛选的三个量：

      m   = min 相对余量（到最近约束边界的距离，=0 即在边界上）
      松弛方向 ŝ = 使 m 增大的切平面方向（= 远离最近边界）
      ρ   = ⟨ĝ_U, ŝ⟩ = ∇U 在松弛方向上的分量
            ρ > 0 ⇒ 能量下降正把解推向边界 ⇒ 壁垒必然起作用 ⇒ 解被钉住（唯一）
            ρ ≈ 0 ⇒ 能量下降对壁垒无所谓 ⇒ 解可沿边界自由滑动 ⇒ 不唯一
            ρ < 0 ⇒ 能量会主动离开边界 ⇒ 自由，最不可取
    返回 (m, rho, mZ, mT, Z, k, E)
    """
    mZ, mT, Z, k, e = margins(a)
    m0 = min(mZ, mT)
    which = 0 if mZ <= mT else 1

    # 数值梯度：直接对 m 求切平面梯度
    def mfun(x):
        mmZ, mmT, _, _, _ = margins(x)
        return min(mmZ, mmT)

    g1, g2, t1, t2 = sphere_grad(mfun, a, cf.scale, h=h)
    gm = t1 * g1 + t2 * g2
    nm = vlen(gm)
    if nm < 1e-300:
        return m0, 0.0, mZ, mT, Z, k, e
    shat = nz(gm)                     # 松弛方向

    gU1, gU2, _, _ = sphere_grad(_u_of, a, cf.scale, h=1e-6)
    gU = t1 * gU1 + t2 * gU2
    nu = vlen(gU)
    rho = float(np.dot(nz(gU), shat)) if nu > 1e-300 else 0.0
    return m0, rho, mZ, mT, Z, k, e


# ═════════════════════════════════════════════ 找"走最远的点"
def walk_farthest(cf, a0, ntheta=180, ns=200):
    """沿球面走到【能量最低】的点（= 走最远，且不看壁垒）"""
    best = (float("inf"), None)
    for i in range(ntheta):
        th = 2 * math.pi * i / ntheta
        t1, t2 = tangent_basis(a0)
        ghat = nz(math.cos(th) * t1 + math.sin(th) * t2)
        for j in range(ns):
            s = H_CAP * j / (ns - 1)
            p = geodesic(a0, ghat, s)
            e = cf.ucond_raw(p)[0]
            if math.isfinite(e) and e < best[0]:
                best = (e, p)
    return best[1], best[0]


print("=" * 100)
print("一、对照：『走最远的点』 vs 『壁垒顶住的点』")
print("=" * 100)
print("  a0 = %s   |a0-target| = %.6f" % (np.array2string(A0, precision=6), vlen(A0 - TARGET)))
far, efar = walk_farthest(cf, A0)
print("  %-14s %12s %12s %10s %10s %10s %10s" %
      ("", "E_raw", "Z", "k", "m=余量", "rho", "|a-t|"))
for nm, a in (("a0 起点", A0), ("走最远的点", far)):
    m, rho, mZ, mT, Z, k, e = select_score(a)
    print("  %-14s %12.4e %12.3e %+10.3e %10.4f %+10.5f %10.5f"
          % (nm, e, Z, k, m, rho, vlen(a - TARGET)))
print()

print("=" * 100)
print("二、撒 400 点，按【壁垒余量 + 松弛对齐】评分")
print("=" * 100)
rng = np.random.default_rng(7)
pts = []
for _ in range(400):
    a = nz(rng.normal(size=3)) * SCALE
    feas, info = cf.feasible(a)
    if not feas:
        continue
    m, rho, mZ, mT, Z, k, e = select_score(a)
    pts.append(dict(a=a, m=m, rho=rho, Z=Z, k=k, U=e, d=vlen(a - TARGET)))
print("  可行点 %d 个" % len(pts))
rs = np.array([r["rho"] for r in pts])
ms = np.array([r["m"] for r in pts])
ds = np.array([r["d"] for r in pts])
print("  rho  : min %+.5f  中位 %+.5f  max %+.5f" % (rs.min(), np.median(rs), rs.max()))
print("  m    : min %.4f  中位 %.4f  max %.4f" % (ms.min(), np.median(ms), ms.max()))
print()
print("  【旧规则】按 |a-target| 最近取前 8：")
print("  %3s %12s %10s %11s %11s" % ("#", "|a-t|", "m", "rho", "Z"))
for i, r in enumerate(sorted(pts, key=lambda r: r["d"])[:8]):
    print("  %3d %12.5f %10.4f %+11.5f %11.3e" % (i, r["d"], r["m"], r["rho"], r["Z"]))
print()
print("  【新规则】要求 rho ≥ 0.5 且 m ≥ 0.05，再按 |a-target| 取前 8：")
cand = [r for r in pts if r["rho"] >= 0.5 and r["m"] >= 0.05]
print("  满足条件的点 %d / %d" % (len(cand), len(pts)))
if cand:
    print("  %3s %12s %10s %11s %11s" % ("#", "|a-t|", "m", "rho", "Z"))
    for i, r in enumerate(sorted(cand, key=lambda r: r["d"])[:8]):
        print("  %3d %12.5f %10.4f %+11.5f %11.3e" % (i, r["d"], r["m"], r["rho"], r["Z"]))
    dl = np.array([r["d"] for r in cand])
    print("  ⇒ 新规则下可达的 |a-t| 范围: %.4f ~ %.4f（旧规则最小 %.4f）"
          % (dl.min(), dl.max(), min(r["d"] for r in pts)))
print()
print("  相关性：corr(rho, |a-t|) = %+.4f   corr(m, |a-t|) = %+.4f"
      % (float(np.corrcoef(rs, ds)[0, 1]) if rs.std() > 0 else 0.0,
         float(np.corrcoef(ms, ds)[0, 1]) if ms.std() > 0 else 0.0))
print("  ⇒ 接近 0 表示『壁垒约束』与『贴合 target』两个判据不冲突，可同时满足")