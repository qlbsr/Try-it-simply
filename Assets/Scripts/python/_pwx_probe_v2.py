# -*- coding: utf-8 -*-
"""检查：弧1（V_A,V_D）在"锚点跟着走"的弦下，能量是否随锚点变化？"""
import math

import numpy as np

from pwx_anchor_traj import (A0, SCALE, V3, nz, ang, tangent_basis,
                             step_geometry, res_from_theta, energy_fn, stop_first)

g = step_geometry(A0, res_from_theta(A0, 0.0))
arc1 = g["arc1"]
print("弧1 七常量：")
print("  e1 = %s" % np.array2string(arc1["e1"], precision=6))
print("  e2 = %s" % np.array2string(arc1["e2"], precision=6))
print("  vA = %+.6f  vB = %+.6f  Z = %.6f  L = %.6f  k = %+.6f"
      % (arc1["vA"], arc1["vB"], arc1["Z"], arc1["L"], arc1["k"]))
print("  alpha = %+.6f  beta = %+.6f  gamma = %+.6f  L = %.6f"
      % (arc1["alpha"], arc1["beta"], arc1["gamma"], arc1["L"]))
print()

j1 = arc1["P"](arc1["vA"])
j2 = arc1["P"](arc1["vB"])
print("弦 = 弧1 两端：j1 = %s" % np.array2string(j1, precision=6))
print("             j2 = %s" % np.array2string(j2, precision=6))
print("  |j1| = %.6f  |j2| = %.6f  |j2−j1| = %.6f"
      % (np.linalg.norm(j1), np.linalg.norm(j2), np.linalg.norm(j2 - j1)))
print()

E = energy_fn(j1, j2)
u = nz(A0)
t1, t2 = tangent_basis(u)
print("转锚点：E 是否变？（弦固定 = 弧1 两端；锚点绕 v3=原点方向转）")
print("  %10s %14s %14s %14s" % ("转角°", "E", "|anchor|", "Z(锚点段的)"))
for deg in (0, 10, 20, 30, 45, 60, 90, 120, 180):
    th = math.radians(deg)
    a = nz(math.cos(th) * u + math.sin(th) * t1) * SCALE
    # 该锚点与弦构成的抛物线
    e1 = nz(a)
    d = j2 - j1
    perp = d - float(np.dot(d, e1)) * e1
    Z = 0.5 * float(np.linalg.norm(perp))
    print("  %10.1f %14.8f %14.6f %14.6f" % (deg, E(a), np.linalg.norm(a), Z))
print()
print("⇒ 若 E 几乎不变：说明这条弦的能量只由【弦两端相对锚点的几何】决定，")
print("   而锚点绕轴转时该几何不变 ⇒ 预算 B 没有行程，无法用来控制步长。")
