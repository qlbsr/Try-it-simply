# -*- coding: utf-8 -*-
"""临时诊断：为什么 best_for_theta 在 θ=0 找不到 B≈1.35 的最优点？"""
import math

import numpy as np

from pwx_anchor_traj import (make_profile, stop_by_profile, walk,
                             V3, SCALE, nz, ang)

a0 = nz(V3) * SCALE
target = SCALE * nz([0, 1, 0])

pf = make_profile(a0, 0.0, SCALE, 0.7, 241)
E0, Emin, s_min = pf["E0"], pf["Emin"], pf["s_min"]
print("θ=0：E0=%.6f  Emin=%.6f  s_min=%.6f  ⇒ B 的可用范围 (0, %.6f)" % (E0, Emin, s_min, E0 - Emin))
print()

print("剖面上逐点：s → E → 预算 B=E0−E → 到目标距离")
print("  %9s %12s %12s %14s" % ("s", "E", "B", "到目标距离"))
for s in np.linspace(0.0, s_min, 21):
    p = pf["at"](s)
    E = float(np.interp(s, pf["ss"], pf["Es"]))
    B = E0 - E
    d = float(np.linalg.norm(target - p))
    print("  %9.4f %12.6f %12.6f %14.6f" % (s, E, B, d))
print()

print("用 stop_by_profile 反查：给定 B，它返回的 s 是多少？")
print("  %12s %12s %14s" % ("B", "s", "到目标距离"))
for B in np.linspace(0.05, E0 - Emin - 1e-6, 21):
    st = stop_by_profile(pf, B)
    d = float(np.linalg.norm(target - st["anchor"]))
    print("  %12.6f %12.6f %14.6f" % (B, st["s"], d))
print()

print("用 walk()（同一 θ 走完整流程）：")
print("  %12s %12s %14s" % ("B", "s", "到目标距离"))
for B in np.linspace(0.05, E0 - Emin - 1e-6, 21):
    o = walk(a0, 0.0, B)
    d = float(np.linalg.norm(target - o["anchor"]))
    print("  %12.6f %12.6f %14.6f" % (B, o["s"], d))
print()

print("检查：stop_by_profile 的二分前提是 E 在 [0, s_min] 上单调不增。实测：")
Es = [float(np.interp(s, pf["ss"], pf["Es"])) for s in np.linspace(0, s_min, 200)]
mono = all(Es[i] >= Es[i + 1] - 1e-12 for i in range(len(Es) - 1))
print("  单调不增？ %s" % mono)
if not mono:
    bad = [(i, Es[i], Es[i + 1]) for i in range(len(Es) - 1) if Es[i] < Es[i + 1] - 1e-12]
    print("  违反处（前 5）：%s" % bad[:5])
    print("  ⇒ 单调性不成立 ⇒ 二分无效 ⇒ 这就是找不到最优 B 的原因。")
