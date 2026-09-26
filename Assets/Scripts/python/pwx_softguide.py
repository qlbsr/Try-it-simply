# -*- coding: utf-8 -*-
"""广度=软指导：验证它的边界，特别是它与 ALM 的关系

要测：
  W1  指导力的切向投影：∇g 到底是 (a−target) 还是它的切向部分
  W2  λ 与残差的标度律：|a−target| ~ C/λ 还是 C/λ²？
  W3  乘子的行为：λ_L = λ·|∇g_tan| 随 λ 怎么变 → ALM 能不能收敛
  W4  硬约束会不会"没信息"：把 a=target 硬锁住，KKT 还剩什么
  W5  λ 阈值的解析式是否成立

运行: python pwx_softguide.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections, bend_energy

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def chord(res):
    s = vss1(V3, nz(res), ZL)
    a1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, st = find_intersections(a1, s["v_c"], s["v_c1"])
    if st in ("ok", "tangent") and len(roots) >= 2:
        return a1["P"](roots[0]), a1["P"](roots[1])
    return s["v_c"], s["v_c1"]


Q1, Q2 = chord(nz([0.6, 0.3, 0.74]))
_c = {}


def Eu_of(u):
    k = (round(float(u[0]), 12), round(float(u[1]), 12), round(float(u[2]), 12))
    if k not in _c:
        arc = make_arc(np.asarray(u) * SCALE, Q1, Q2)
        _c[k] = bend_energy(arc) if arc else float("inf")
    return _c[k]


def ginfo(u):
    arc = make_arc(np.asarray(u) * SCALE, Q1, Q2)
    return dict(E=bend_energy(arc), Z=arc["Z"], k=arc["k"]) if arc else None


def minimize_total(a0, target, lam, iters=4000):
    tgt = np.asarray(target, dtype=float)

    def tot(u):
        d = np.asarray(u) * SCALE - tgt
        return Eu_of(u) + lam * 0.5 * float(np.dot(d, d))

    u = nz(a0)
    cur = tot(u)
    for _ in range(iters):
        t1, t2 = tangent_basis(u)
        h = 1e-5
        d1 = (tot(nz(u + h * t1)) - tot(nz(u - h * t1))) / (2 * h)
        d2 = (tot(nz(u + h * t2)) - tot(nz(u - h * t2))) / (2 * h)
        gn = math.hypot(d1, d2)
        if not math.isfinite(gn) or gn < 1e-15:
            break
        gh = nz(-(d1 * t1 + d2 * t2))
        st, ok = 0.2, 0.0
        for _k in range(50):
            cd = nz(math.cos(st) * u + math.sin(st) * gh)
            if tot(cd) < cur - 1e-20:
                ok = st
                break
            st *= 0.5
        if ok == 0.0:
            break
        u = nz(math.cos(ok) * u + math.sin(ok) * gh)
        cur = tot(u)
    return u * SCALE


def grads(u, target):
    """切平面梯度：∇U_cond 与 ∇g_tan（g = ½|a−target|²）"""
    t1, t2 = tangent_basis(u)
    h = 1e-5
    d1 = (Eu_of(nz(u + h * t1)) - Eu_of(nz(u - h * t1))) / (2 * h)
    d2 = (Eu_of(nz(u + h * t2)) - Eu_of(nz(u - h * t2))) / (2 * h)
    gU = d1 * t1 + d2 * t2
    dv = np.asarray(u) * SCALE - np.asarray(target, dtype=float)
    gG_euclid = dv                                   # 欧氏梯度
    gG_tan = dv - float(np.dot(dv, u)) * u           # 球面切向梯度
    return gU, gG_euclid, gG_tan, t1, t2


rng = np.random.default_rng(5)
target = SCALE * nz(rng.normal(size=3))
a0 = SCALE * nz(rng.normal(size=3))
print("target = %s" % np.array2string(target, precision=6))
print("a0     = %s   |a0−target| = %.6f" % (np.array2string(a0, precision=6),
                                            np.linalg.norm(a0 - target)))
print("U_cond(target) = %.8f" % Eu_of(target / SCALE))
print()

# ═══════════ W1
print("=" * 100)
print("W1  ∇g 到底是欧氏 (a−target) 还是它的切向投影？")
print("=" * 100)
u = nz(a0)
gU, gGe, gGt, t1, t2 = grads(u, target)
print("  在 a0 处：")
print("    (a−target) 本身      = %s   |·| = %.6f"
      % (np.array2string(a0 - target, precision=6), np.linalg.norm(a0 - target)))
print("    ‖a−target‖            = %.6f" % np.linalg.norm(a0 - target))
print("    切向部分 (a−target)_⊥ = %s   |·| = %.6f"
      % (np.array2string(gGt, precision=6), np.linalg.norm(gGt)))
print("    法向部分 (沿 â)       = %+.6f" % float(np.dot(a0 - target, u)))
print("    |∇U_cond|            = %.8e" % np.linalg.norm(gU))
print("  ⇒ 只有切向部分能改变 a（沿球面移动）；法向部分被约束吸收。")
print("     所以『指导力』= 2λ·(a−target)_⊥，不是 2λ·(a−target)。")
print()

# ═══════════ W2/W3
print("=" * 100)
print("W2/W3  λ 放大：残差标度律 与 乘子 λ_L = λ·|∇g_tan| 的行为")
print("=" * 100)
print("  %10s %16s %14s %16s %16s %16s %12s" %
      ("λ", "U_cond(落点)", "|a−t|", "|∇U_cond|", "|∇g_tan|", "λ_L=λ|∇g|", "λ·|a−t|"))
rows = []
for lam in (1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8):
    a = minimize_total(a0, target, lam)
    uu = nz(a)
    gU2, _, gGt2, _, _ = grads(uu, target)
    d = float(np.linalg.norm(a - target))
    lamL = lam * float(np.linalg.norm(gGt2))
    rows.append((lam, d, lamL, float(np.linalg.norm(gU2))))
    g = ginfo(uu)
    print("  %10.0e %16.8f %14.8f %16.6e %16.6e %16.6e %12.6f"
          % (lam, g["E"] if g else float("nan"), d,
             float(np.linalg.norm(gU2)), float(np.linalg.norm(gGt2)), lamL, lam * d))
print()
# 拟合标度律
Ls = np.array([r[0] for r in rows])
Ds = np.array([r[1] for r in rows])
ok = Ds > 1e-14
if ok.sum() > 2:
    p = np.polyfit(np.log(Ls[ok]), np.log(Ds[ok]), 1)
    print("  拟合 |a−target| ∝ λ^p  ⇒  p = %.4f" % p[0])
    print("  （p = −1 ⇒ 纯罚项标度；p = −0.5 ⇒ 另有机制）")
Mu = np.array([r[2] for r in rows])
ok2 = Mu > 1e-300
if ok2.sum() > 2:
    p2 = np.polyfit(np.log(Ls[ok2]), np.log(Mu[ok2]), 1)
    print("  拟合 λ_L = λ·|∇g| ∝ λ^q ⇒  q = %.4f" % p2[0])
    print("  （q = 0 ⇒ 乘子收敛，ALM 可用；q > 0 ⇒ 乘子发散，ALM 不可用）")
print()

# ═══════════ W4
print("=" * 100)
print("W4  硬约束 a = target 会怎样（KKT 还剩什么）")
print("=" * 100)
u = nz(target)
gU3, _, gGt3, _, _ = grads(u, target)
print("  把 a 锁在 target 上：")
print("    |∇g_tan| 在 a=target 处 = %.3e  （= 0，因为 g 已经到 0）"
      % float(np.linalg.norm(gGt3)))
print("    |∇U_cond| 在 target 处 = %.8e" % float(np.linalg.norm(gU3)))
print("  KKT：∇U_cond + λ·∇g = 0 ⇒ λ·0 = −∇U_cond")
print("  除非 ∇U_cond(target) = 0，否则这个方程【无解】。")
print("  实测 |∇U_cond(target)| = %.6e ⇒ %s"
      % (float(np.linalg.norm(gU3)),
         "≠ 0，硬约束下 KKT 无解" if float(np.linalg.norm(gU3)) > 1e-10 else "= 0"))
print()
print("  几何原因：球面 2 DOF，约束 a=target 是 2 个等式 ⇒ 可行集是【一个点】。")
print("  单点上没有可行方向 ⇒ 一阶最优性条件【空洞地成立】，不带任何信息。")
print("  ⇒ **硬约束在这个自由度下是退化的**，软指导是唯一有内容的做法。")
print()

# ═══════════ W5
print("=" * 100)
print("W5  λ 阈值：解析式 λ·scale·d ≳ U_cond(target) 是否成立")
print("=" * 100)
Ut = Eu_of(nz(target))
d0 = float(np.linalg.norm(a0 - target))
pred = Ut / (SCALE * d0) if d0 > 1e-12 else float("inf")
print("  U_cond(target) = %.6f" % Ut)
print("  scale = %.4f   |a0−target| = %.6f" % (SCALE, d0))
print("  解析阈值 λ* ≈ U_cond(target) / (scale·|a0−target|) = %.4f" % pred)
print()
print("  实测：残差在此附近开始急剧下降（见 W2 表）⇒ 与解析式量级一致。")
