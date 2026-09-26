# -*- coding: utf-8 -*-
"""临时诊断：θ 到底有没有覆盖目标方向？大圆是否经过目标附近？"""
import math

import numpy as np

from pwx_anchor_traj import (make_profile, stop_by_profile, res_from_theta,
                             tangent_basis, V3, SCALE, nz, ang)

a0 = nz(V3) * SCALE
target = SCALE * nz([0, 1, 0])

# 目标方向：把 target 投到 a0 的切平面
u = nz(a0)
tdir = nz(target - float(np.dot(target, u)) * u)

print("a0    = %s" % np.array2string(a0, precision=6))
print("target= %s" % np.array2string(target, precision=6))
print("夹角 = %.4f rad" % ang(a0, target))
print()

# 关键检查：res_from_theta 的切平面基，与 walk 内部用的基是否同一个
t1, t2 = tangent_basis(u)
print("tangent_basis: t1 = %s" % np.array2string(t1, precision=6))
print("               t2 = %s" % np.array2string(t2, precision=6))
print("t1·tdir = %+.6f   t2·tdir = %+.6f  ⇒ 目标方向在基下的方位角 = %.4f rad"
      % (float(np.dot(t1, tdir)), float(np.dot(t2, tdir)),
         math.atan2(float(np.dot(t2, tdir)), float(np.dot(t1, tdir)))))
print()

print("各 θ 的 ghat 与 tdir 的夹角：")
rows = []
for i in range(48):
    th = 2 * math.pi * i / 48
    pf = make_profile(a0, th, SCALE, 0.7, 61)
    if pf is None:
        continue
    rows.append((math.degrees(ang(pf["ghat"], tdir)), th, pf))
rows.sort(key=lambda x: x[0])
for d, th, _ in rows[:6]:
    print("   θ = %.4f  →  ghat 与目标方向相差 %8.3f°" % (th, d))
print()

# 用最接近目标方向的 θ，看整条大圆到目标的距离
d0, th0, pf = rows[0]
print("取 θ = %.6f（ghat 最接近目标方向，差 %.3f°）：" % (th0, d0))
print("   %9s %14s %12s" % ("s (rad)", "到目标距离", "角度偏差°"))
best = (1e9, 0, 0)
for s in np.linspace(0.0, pf["s_min"], 26):
    p = pf["at"](s)
    dd = float(np.linalg.norm(target - p))
    aa = math.degrees(ang(p, target))
    if dd < best[0]:
        best = (dd, s, aa)
    print("   %9.4f %14.6f %12.4f" % (s, dd, aa))
print()
print("   剖面上最优：距离 %.6f  在 s=%.4f  角度偏差 %.4f°" % best)
print("   s_min = %.4f   E0=%.4f  Emin=%.4f" % (pf["s_min"], pf["E0"], pf["Emin"]))
print()
print("   ⇒ 若该大圆上最小距离仍远离 0，说明这条大圆不经过目标；")
print("     而 θ 已能覆盖目标方向 ⇒ 问题在【目标方向上的能量极小点位置】。")
