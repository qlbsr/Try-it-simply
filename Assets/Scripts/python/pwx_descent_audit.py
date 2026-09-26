# -*- coding: utf-8 -*-
"""检查 1：descend_raw 的终点到底在不在退化谷

背景：上升轨迹上 U0 = 1.5e-05，而 target 附近 U ≈ 3.06 —— 差 5 个数量级。
      这个量级正是退化谷（E=∫k²(...)dv，k→0 时 E→0）。
      若下降终点在退化谷，整条上升轨迹是从垃圾区出发的，U 升 20 万倍是垃圾叙事。

对每一批下降终点打印：
  Z / Zmin、t / Tmin     → 余量（≥1 才是安全区，=1 是贴着边界）；t = |k|·Z
  E_raw、障碍项、U_cond   → 拆开看 U 低是"真低"还是"退化"
  弧的 |vB − vA|          → 弧是否塌成一点
  |∇U|_⊥                 → 梯度是否近平（近奇异点特征）

运行: python pwx_descent_audit.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, arc_energy_scalar,
                      sphere_grad, nz, vlen, descend_raw)

cf = CondField(Q1, Q2)


def full(a, tag):
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    # 弧的 v 跨度（用 h=0 的方式复算）：直接再算一遍 e2 = vA/vB
    eB = e if math.isfinite(e) else float("inf")
    bar = cf.barrier(Z, k)
    U = cf.ucond(a)
    g1, g2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    gn = math.hypot(g1, g2)
    feas, _i = cf.feasible(a)
    return dict(tag=tag, Z=Z, k=k, e=eB, bar=bar, U=U, gn=gn, feas=feas, t=abs(k) * Z,
                mZ=Z / cf.zmin, mT=(abs(k) * Z) / cf.tmin, d=vlen(a - TARGET))


def show(r):
    print("  %-22s E_raw=%12.4e  Z=%10.3e  k=%+11.3e  t=|k|Z=%9.4e"
          % (r["tag"], r["e"], r["Z"], r["k"], r["t"]))
    print("  %-22s    Z/Zmin=%9.2f   t/Tmin=%9.4f" % ("", r["mZ"], r["mT"]))
    print("  %-22s U_cond=%11.4e  障碍项=%.3e  |∇U|=%10.3e  可行=%-5s  |a−t|=%.5f"
          % ("", r["U"], r["bar"], r["gn"], r["feas"], r["d"]))


print("=" * 104)
print("检查 1：descend_raw 终点在不在退化谷")
print("=" * 104)
print("  门槛：Zmin = %.1e   Tmin = %.2f  （t = |k|·Z 无量纲）" % (cf.zmin, cf.tmin))
print()

# 参考点
print("  【参考】")
show(full(A0, "A0（起点）"))
show(full(TARGET, "TARGET"))
print()

print("  【descend_raw 的 4 个终点（与 pwx_fastlane 同一批 seed）】")
rng = np.random.default_rng(5)
ends = []
for i in range(4):
    s = nz(rng.normal(size=3)) * SCALE
    d0, used = descend_raw(cf, s, time_budget=1.5)
    ends.append(d0)
    r = full(d0, "终点 #%d (used=%d)" % (i, used))
    show(r)
print()

print("=" * 104)
print("诊断：U0 低是『真低能量区』还是『退化谷』？")
print("=" * 104)
Zmin, Tmin = cf.zmin, cf.tmin
print("  %-6s %12s %12s %12s %14s %12s" %
      ("#", "Z/Zmin", "t/Tmin", "E_raw", "U_cond", "判定"))
for i, d0 in enumerate(ends):
    r = full(d0, "#%d" % i)
    if r["mZ"] < 1.0 or r["mT"] < 1.0:
        verdict = "越界（不可行）"
    elif r["mZ"] < 10 or r["mT"] < 10:
        verdict = "贴着边界（危险）"
    else:
        verdict = "安全区内"
    print("  %-6d %12.2f %12.4f %12.4e %14.4e %12s"
          % (i, r["mZ"], r["mT"], r["e"], r["U"], verdict))
print()
print("  参照：target 处 U = %.4e；A0 处 U = %.4e"
      % (cf.ucond(TARGET), cf.ucond(A0)))
print()

# 关键：U 低是因为 k 小吗？—— 扫描 Z 固定、k 变化时的 E
print("=" * 104)
print("验证机制：E = ∫k²/(1+k²v²)^{5/2} dv ，k 小时 E ~ k²·Δv")
print("=" * 104)
print("  构造一族：固定弦 (q1,q2)，把锚点沿着让 |k| 变小的方向挪，看 E 与 k 的关系")
print("  %14s %14s %14s %14s" % ("|k|", "E_raw", "E/k²", "|∇U|"))
base = ends[0]
t1, t2 = sphere_grad(lambda x: cf.ucond_raw(x)[0], base, cf.scale, h=1e-6)[2:]
# 沿 -∇U 方向（能量下降方向）逐步挪
u = nz(base)
for step in range(7):
    e, Z, k = arc_energy_scalar(u * SCALE, cf.q1, cf.q2)
    g1, g2, tt1, tt2 = sphere_grad(lambda x: cf.ucond_raw(x)[0], u * SCALE, cf.scale, h=1e-6)
    gn = math.hypot(g1, g2)
    ratio = (e / (k * k)) if abs(k) > 1e-300 else float("nan")
    print("  %14.4e %14.4e %14.4e %14.4e" % (abs(k), e, ratio, gn))
    # 小步挪
    gh = nz(-(g1 * tt1 + g2 * tt2))
    u = nz(math.cos(0.02) * u + math.sin(0.02) * gh)
print()
print("  ⇒ 若 E/k² 近似常数 ⇒ E ∝ k² 成立 ⇒ U 低确实是 k 小（趋向直线）造成的")
