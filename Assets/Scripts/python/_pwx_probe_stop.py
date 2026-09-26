# -*- coding: utf-8 -*-
"""临时诊断：把 B 的停止点改成「首次到达预算」的逐段二分，再测可达性。"""
import math

import numpy as np

from pwx_anchor_traj import (V3, SCALE, nz, ang, tangent_basis,
                             res_from_theta, _energy_fn, step_geometry)


def profile_table(anchor, theta, scale=SCALE, zLength=0.7, grid_n=1201):
    u = nz(anchor)
    g = step_geometry(u, res_from_theta(u, theta), zLength)
    if g is None:
        return None
    E = _energy_fn(g["j1"], g["j2"])
    r = res_from_theta(u, theta)
    w = r - float(np.dot(r, u)) * u
    t1, _ = tangent_basis(u)
    ghat = nz(w) if float(np.linalg.norm(w)) > 1e-9 else t1
    ss = np.linspace(0.0, math.pi, grid_n)
    Es = np.array([E(nz(math.cos(t) * u + math.sin(t) * ghat) * scale) for t in ss])
    return dict(u=u, ghat=ghat, ss=ss, Es=Es,
                at=lambda t: nz(math.cos(t) * u + math.sin(t) * ghat) * scale,
                E0=float(Es[0]), Emin=float(Es.min()),
                smin=float(ss[int(np.argmin(Es))]))


def stop_first(pf, B, scale=SCALE):
    """首次到达预算：E 降到 E0−B 的【第一处】。逐段线性二分，不做全局插值。
    返回 (s, E, exhausted)；exhausted=True 表示走到能量最低点都没花完。"""
    ss, Es, at = pf["ss"], pf["Es"], pf["at"]
    target = pf["E0"] - B
    for i in range(len(ss) - 1):
        if Es[i] >= target >= Es[i + 1]:
            a, b = float(ss[i]), float(ss[i + 1])
            fa = Es[i] - target
            for _ in range(60):
                m = 0.5 * (a + b)
                fm = pf["E"](m) - target if "E" in pf else None
                if fm is None:
                    # 无单独 E 函数时用线性插值近似（段内单调）
                    fm = Es[i] + (Es[i + 1] - Es[i]) * (m - ss[i]) / (ss[i + 1] - ss[i]) - target
                if fm > 0:
                    a = m
                else:
                    b = m
            s = 0.5 * (a + b)
            E = Es[i] + (Es[i + 1] - Es[i]) * (s - ss[i]) / (ss[i + 1] - ss[i])
            return s, E, False
    return pf["smin"], pf["Emin"], True


a0 = nz(V3) * SCALE
target = SCALE * nz([0, 1, 0])
want = ang(a0, target) * SCALE

print("θ=0 的剖面：用【首次到达预算】扫 B")
pf = profile_table(a0, 0.0)
# 补一个真正可微的 E(s)
g = step_geometry(a0, res_from_theta(a0, 0.0), 0.7)
Efun = _energy_fn(g["j1"], g["j2"])
pf["E"] = lambda t: Efun(pf["at"](t))
print("  E0=%.6f  Emin=%.6f  s_min=%.6f" % (pf["E0"], pf["Emin"], pf["smin"]))
print("  %12s %12s %14s %12s" % ("B", "s", "到目标距离", "花完?"))
best = (1e9,)
for B in np.linspace(0.02, 3.4, 25):
    s, E, ex = stop_first(pf, B)
    d = float(np.linalg.norm(target - pf["at"](s)))
    if d < best[0]:
        best = (d, B, s, ex)
    print("  %12.6f %12.6f %14.6f %12s" % (B, s, d, ex))
print()
print("  最优: 距离 %.6f  B=%.6f  s=%.6f  花完=%s" % best)
print("  判据 1%% 步长 = %.4e" % (0.01 * want))
print()
print("⇒ 若这个距离落到判据以下，说明之前 0.376 完全是【二分找错交点】造成的。")
