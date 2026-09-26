# -*- coding: utf-8 -*-
"""py 侧【3】判据复算：改完 sample_starts 排序规则后，GuidedAscent 是否仍达标

对照目标（C# 台架【3】的数值）：
    λ* = 26.7035 → λ = 6488.9576（6 轮）
    g = 2.640e-07（判据 1e-6）   |a−t| = 7.266e-04   U_cond = 3.063207
    Z = 1.372e-01   k = -3.685e+00   可行

本脚本用 py 的 guided_ascent 复算同一件事，确认排序规则改动没有造成回退。

运行: python pwx_guide_new.py
"""
import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, TARGET, A0, guided_ascent,
                      threshold_lambda, vlen, arc_energy_scalar)

cf = CondField(Q1, Q2)

print("=" * 88)
print("py 侧【3】GuidedAscent 复算（sample_starts 改为按 |a−t| 取最近之后）")
print("=" * 88)
print("  λ* = %.4f" % threshold_lambda(cf, A0, TARGET))

info = guided_ascent(cf, A0, TARGET)
a = info["anchor"]
d = vlen(a - TARGET)
e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
g = 0.5 * float(np.dot(a - TARGET, a - TARGET))
print("  落点 |a−t| = %.6e      g = %.6e      U_cond = %.6f" % (d, g, cf.ucond(a)))
print("  Z = %.6e   k = %+.6e   t = %.6e   可行 = %s" % (Z, k, abs(k) * Z, cf.feasible(a)[0]))
print("  外轮数 = %d   λ = %.6g   内层累计 = %d" % (info["rounds"], info["lam"], info["inner"]))
print()
print("  对照 C#（改动前基线）：|a−t| = 7.266E-004  g = 2.640E-007  U_cond = 3.063207")
print("  判据：g < 1e-6")
print("  → %s" % ("通过 ✓" if g < 1e-6 else "不通过 ✗"))
