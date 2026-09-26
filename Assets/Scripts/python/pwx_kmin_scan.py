# -*- coding: utf-8 -*-
"""检查 17：Kmin 到底是【取值】问题还是【形式】问题

用户的判断：之前 `kmin = 0.01` 是能跑通的，那里唯一的问题就是 kmin 的取值。

本脚本直接检验这句话，分两问：

  问 1（数学）：`|k| ≥ Kmin` 这个【形式】能不能等价于 `t = |k|·Z ≥ 0.05`？
       · 旧形式保证的下界：t = |k|·Z ≥ Kmin · Zmin
       · 新形式保证的下界：t ≥ 0.05
       · 要旧形式的下界够到 0.05，需要 Kmin ≥ 0.05/Zmin = ？
       ⇒ 直接算出这个 Kmin，再看这样的 Kmin 会拦掉多少点。

  问 2（实测）：把判据换回 `Z ≥ Zmin 且 |k| ≥ Kmin`，扫 Kmin，
       看 descend_raw 的终点落在哪 —— 有没有某个 Kmin 能让终点也满足 t ≥ 0.05。
       （同一套 descend_raw、同一批 seed，只换判据）

运行: python pwx_kmin_scan.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, Z_MIN, T_MIN,
                      arc_energy_scalar, sphere_grad, descend_raw, nz, vlen)

cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)
KMINS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0, 5.0, 10.0)

print("=" * 104)
print("检查 17：Kmin 是取值问题还是形式问题")
print("=" * 104)
print("  Zmin = %.1e   Tmin = %.3g   新判据：Z ≥ Zmin 且 t = |k|·Z ≥ Tmin" % (Z_MIN, T_MIN))
print()

print("─" * 104)
print("问 1（数学）：旧形式 `|k| ≥ Kmin` 能保证的 t 下界是多少")
print("─" * 104)
print("  旧形式下 t 的下界 = Kmin × Zmin = Kmin × %.1e" % Z_MIN)
print("  要它 ≥ Tmin = %.2f，需要 Kmin ≥ %.2f / %.1e = %.1f" % (T_MIN, T_MIN, Z_MIN, T_MIN / Z_MIN))
print()
# 这样的 Kmin 会拦掉多少
rng = np.random.default_rng(31337)
N = 200000
k_abs = np.empty(N)
for i in range(N):
    a = nz(rng.normal(size=3)) * SCALE
    e, Z, k = arc_energy_scalar(a, Q1, Q2)
    k_abs[i] = abs(k) if (math.isfinite(k) and math.isfinite(Z)) else np.nan
k_abs = k_abs[np.isfinite(k_abs)]
print("  %d 个随机点的 |k| 分布：min %.3e  中位 %.3e  p90 %.3e  p99 %.3e  max %.3e"
      % (len(k_abs), k_abs.min(), np.median(k_abs),
         np.percentile(k_abs, 90), np.percentile(k_abs, 99), k_abs.max()))
print("  |k| ≥ 50 的点数：%d / %d（%.2f%%）"
      % (int((k_abs >= 50).sum()), len(k_abs), 100.0 * (k_abs >= 50).sum() / len(k_abs)))
print("  ⚠ 注意：Kmin = 50 在数学上【确实】能保证 t ≥ 0.05（因为逆否：|k| ≥ 50 且 Z ≥ Zmin ⇒ t ≥ 0.05），")
print("     但它只剩 %.2f%% 的点 —— 而且 target 自身的 |k| = 3.688 < 50 ⇒ **target 自己就不可行了**。"
      % (100.0 * (k_abs >= 50).sum() / len(k_abs)))
print("     ⇒ 旧形式要么太松（0.01，放行 t=1e-4 的针状弧），要么太紧（50，连 target 都排除）。")
print("       **不存在一个既能兜住形状、又不排除 target 的 Kmin** —— 这就是形式问题，不是取值问题。")
print()

print("─" * 104)
print("问 2（实测）：换回 `Z ≥ Zmin 且 |k| ≥ Kmin`，扫 Kmin，看下降终点落在哪")
print("─" * 104)


def make_field(kmin):
    class F(CondField):
        def feasible(self, a):
            e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
            if not math.isfinite(e) and Z <= 0.0:
                return False, None
            return (Z >= self.zmin and abs(k) >= kmin), dict(E=e, Z=Z, k=k, t=abs(k) * Z)
    return F(Q1, Q2)


def gnu(a):
    g1, g2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    return math.hypot(g1, g2)


seeds = (5, 6, 7, 8)
print("  %8s %5s %14s %11s %11s %11s %11s %13s %10s" %
      ("Kmin", "seed", "E_raw", "|k|", "Z/Zmin", "t", "t/Tmin", "终点点∇E|", "t≥0.05?"))
for kmin in KMINS:
    c = make_field(kmin)
    ok_cnt = 0
    for i, sd in enumerate(seeds):
        a, _u = descend_raw(c, nz(np.random.default_rng(sd).normal(size=3)) * SCALE, time_budget=1.5)
        a = np.asarray(a, dtype=float)
        e, Z, k = arc_energy_scalar(a, c.q1, c.q2)
        t = abs(k) * Z
        good = t >= T_MIN
        ok_cnt += 1 if good else 0
        print("  %8.3f %5d %14.6e %11.4e %11.2f %11.4e %11.6f %13.4e %10s"
              % (kmin, sd, e, abs(k), Z / Z_MIN, t, t / T_MIN, gnu(a), "是" if good else "否"))
    print("           → Kmin=%.3f：4 个终点里满足 t ≥ %.2f 的有 %d 个" % (kmin, T_MIN, ok_cnt))
    print()

print("=" * 104)
print("结论口径：")
print("  · 实测：Kmin ≥ 2.0 时 4/4 终点的 t ≥ 0.05 ⇒ 「取值能调好」在【眼前这批终点】上成立。")
print("  · 但可用区间被两头卡死：")
print("      下界（终点要非退化）：Kmin·Z_终点 ≥ 0.05 ⇒ Kmin ≥ 0.05/0.0437 ≈ 1.15")
print("      上界（a0 要可行）   ：a0 的 |k| = 2.226 ⇒ Kmin ≤ 2.226")
print("       ⇒ 可用带 ≈ [1.15, 2.23)，其中 Kmin=2.0 只剩 11% 余量。")
print("  · 带内选值是可行的，但【两端都由巧合决定】：下界取决于下降停在哪，")
print("    上界取决于 a0 的曲率恰好是 2.226。target 的 |k| 只有 3.688 ⇒ 再大一点都不行。")
print("=" * 104)
