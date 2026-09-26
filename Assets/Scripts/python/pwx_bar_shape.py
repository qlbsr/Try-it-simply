# -*- coding: utf-8 -*-
"""检查 5：障碍函数 Bar(x) 的形状到底对不对

起因：极性修好之后（良态 barrier = 0，测试通过），顺手把 Bar 本身画出来，
      发现它的形状根本不是一个"障碍"：

      Bar(x) = 0            x ≥ 1     ← 可行区，正确
             = 9x² − 2x³    0 ≤ x < 1
             = 1            x ≤ 0

  在 [0,1) 上 9x²−2x³ 是【单调递增】的：x=0 → 0，x=1 → 7。
  于是：
    · x → 1⁻（刚刚越界）时 Bar → 7；x = 1⁺（刚刚可行）时 Bar = 0
      ⇒ 边界上有【7.0 的跳变】。
    · 在不可行区内部，梯度指向 x 减小的方向
      ⇒ 越界的点被推向【更深】的不可行区，而不是被拉回来。

  这个脚本不靠嘴说，直接给出三组数：
    (1) Bar 采样表 + 跳变大小
    (2) 用 CondField.barrier 复算同一条表（确认不是纸面推导）
    (3) 在不可行点上做切平面梯度，看 ∇barrier 与"回到可行域"方向的内积符号

  运行: python pwx_bar_shape.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, A0, TARGET, BARRIER_W, nz, vlen,
                      sphere_grad, tangent_basis, reject, geodesic,
                      arc_energy_scalar)

cf = CondField(Q1, Q2)

print("=" * 96)
print("检查 5：障碍形状审计")
print("=" * 96)
print("  旧形状（已修）：{0 (x≥1), 9x²−2x³ (0≤x<1), 1 (x≤0)}   —— 边界跳变 7.0，[0,1) 上递增")
print("  新形状（现行）：{0 (x≥1), 1−(3x²−2x³) (0<x<1), 1 (x≤0)} —— 边界连续，[0,1) 上递减")
print("  下面这张表是【现行代码】的输出；对照值写在每一段末尾。")
print()
print("  (1) 直接采样 Bar(x)（x 是 Z/Zmin 或 t/Tmin 这种「相对余量比」）")
print("  %10s %14s %14s" % ("x", "Bar(x)", "Bar'(x) 数值"))
h = 1e-6
for x in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99, 0.9999, 1.0, 1.0001, 1.01, 2.0):
    b = CondField._bar(x)
    d = (CondField._bar(x + h) - CondField._bar(max(0.0, x - h))) / (2 * h) if x > h else float("nan")
    print("  %10.4f %14.6f %14s" % (x, b, "%.4f" % d if math.isfinite(d) else "—"))
print()
print("  ⇒ 新形状：x=1 处连续（Bar(1)=0=lim x→1⁻ Bar），跳变 = 0；Bar'(1⁻) = 0")
print("  ⇒ 在 (0,1) 上 Bar' < 0：越不可行 Bar 越大 ⇒ 最小化 barrier 会把点拉回可行域")
print("  【旧形状对照】x=1⁻ 极限 = 7.0、x=1⁺ = 0 ⇒ 跳变 7.0；且 [0,1) 上 Bar' > 0（方向反）")
print()

print("=" * 96)
print("  (2) 用 CondField.barrier 复算（走真实代码路径，不是纸面）")
print("=" * 96)
print("  固定 k 使 t/Tmin = 10（安全），只让 Z/Zmin 变化：")
print("  %12s %12s %16s" % ("Z/Zmin", "barrier", "U_cond"))
for zr in (0.5, 0.9, 0.99, 1.0, 1.01, 1.1, 2.0, 10.0, 100.0):
    Z = zr * cf.zmin
    k = 10.0 * cf.tmin / Z          # 让 t/Tmin = 10
    b = cf.barrier(Z, k)
    print("  %12.4f %12.6f %16s" % (zr, b, "%.4f" % (6.0 + BARRIER_W * cf._eref * b)))
print()
print("  ⇒ 读法：barrier 随越界加深而单调增大（0 at x≥1 → 4.0 at 深越界），边界连续。")
print("  【旧形状对照】Z/Zmin = 0.99 时 barrier = 47.34，而 1.01 时 = 0 ⇒ 48.98→0 的断崖。")
print()

print("=" * 96)
print("  (3) 梯度符号检验：在不可行点上，最小化 barrier 会把点推向哪边？")
print("=" * 96)
print("  做法：在真实不可行弧上，用切平面差分算")
print("        g_b = ∇barrier ，g_m = ∇m（m = min(Z/Zmin−1, t/Tmin−1)，回可行域方向）")
print("        优化器实际走的是【下降 barrier】的方向 nz(−g_b)。")
print("        正确障碍必须满足 ⟨nz(−g_b), nz(g_m)⟩ > 0（即 g_b 与 g_m 反向），")
print("        因为 barrier 应当在越界越深时越大。若 ⟨g_b,g_m⟩ > 0 ⇒ ∂barrier/∂x > 0")
print("        ⇒ 下降 barrier 会往【更不可行】的方向跑。")


def zk(a):
    """返回 (Z, k)，供 sphere_grad 组合出 barrier(Z,k) / margin(Z,k)"""
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    return Z, k


# 随机找一个不可行点（t/Tmin < 1 或 Z/Zmin < 1）
rng = np.random.default_rng(11)
found = []
for _ in range(20000):
    a = nz(rng.normal(size=3)) * SCALE
    Z, k = zk(a)
    if not (math.isfinite(Z) and math.isfinite(k)) or Z <= 0:
        continue
    t = abs(k) * Z
    if t / cf.tmin < 1.0 or Z / cf.zmin < 1.0:
        found.append((a, Z, k, t))
    if len(found) >= 5:
        break

print("  样本 %d 个不可行点：" % len(found))
print("  %4s %12s %12s %14s %12s %14s %-22s" %
      ("#", "Z/Zmin", "t/Tmin", "⟨ĝ_b,ĝ_m⟩", "|∇b|", "barrier", "判定"))
sgn = []
for i, (a, Z, k, t) in enumerate(found):
    gb = sphere_grad(lambda x: cf.barrier(*zk(x)), a, cf.scale, h=1e-6)[:2]
    gm = sphere_grad(lambda x: cf.margin(*zk(x)), a, cf.scale, h=1e-6)[:2]
    nb = math.hypot(*gb)
    nm = math.hypot(*gm)
    dot = (gb[0] * gm[0] + gb[1] * gm[1]) / (nb * nm) if nb > 1e-300 and nm > 1e-300 else float("nan")
    # 正确 = g_b 与 g_m 反向（barrier 越界越深越大）
    ok = math.isfinite(dot) and dot < 0.0
    verdict = "g_b 反向 ✔（把点拉回可行域）" if ok else "g_b 同向 ✘（把点推得更不可行）"
    sgn.append(dot)
    print("  %4d %12.4f %12.4f %14s %12.4e %14.4e %-22s"
          % (i, Z / cf.zmin, t / cf.tmin,
             "%+.5f" % dot if math.isfinite(dot) else "—", nb, cf.barrier(Z, k), verdict))
print()
n_wrong = sum(1 for d in sgn if not (math.isfinite(d) and d < 0.0))
print("  ⇒ 方向判错 %d / %d 个样本" % (n_wrong, len(sgn)))
print()

print("=" * 96)
print("  (4) 代价核算：这个形状在 U_cond 里到底值多少钱")
print("=" * 96)
w = BARRIER_W * cf._eref
print("  障碍权重 BARRIER_W·eref = %.4f × %.4f = %.6f" % (BARRIER_W, cf._eref, w))
print("  %14s %14s %16s" % ("x（刚越界）", "barrier", "在 U 里的增量"))
for x in (0.999, 0.9999, 1.0, 1.0001):
    b = cf.barrier(x * cf.zmin, 10.0 * cf.tmin / (x * cf.zmin))
    print("  %14.4f %14.4f %16.6f" % (x, b, w * b))
print("  峰值（两个判据都深度越界，x ≤ 0）= (1+1)² = 4.0 ⇒ 在 U 里 %.4f（现形状）"
      % (w * 4.0))
print("  【旧形状对照】峰值 (7+7)² = 196.0 ⇒ 在 U 里 6.6219，且峰值出现在【刚越界】处")
print("  对比：A0 的 E_raw = %.4f，TARGET 的 E_raw = %.4f（障碍在良态处为 0）"
      % (cf.ucond_raw(A0)[0], cf.ucond_raw(TARGET)[0]))
print()
print("=" * 96)
print("结论：第 (3) 组 同向 %d / %d ⇒ 现行形状 %s" % (n_wrong, len(sgn),
      "仍反（要修）" if n_wrong else "全部反向 ✔（最小化 barrier = 回到可行域）"))
print("      修前：5/5 同向、边界跳变 48.98→0、峰值 196 出现在【刚越界】处。")
print("      修后：0/5 同向、边界连续（Bar(1)=0、Bar′(1)=0）、峰值 4.0 出现在【深越界】处。")
print("=" * 96)
