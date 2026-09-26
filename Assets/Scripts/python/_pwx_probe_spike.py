# -*- coding: utf-8 -*-
"""临时诊断：能量剖面上的尖峰从何而来？"""
import math

import numpy as np

from pwx_anchor_traj import (make_profile, step_geometry, res_from_theta,
                             V3, SCALE, nz, ang)

a0 = nz(V3) * SCALE
g = step_geometry(a0, res_from_theta(a0, 0.0), 0.7)
j1, j2 = np.asarray(g["j1"]), np.asarray(g["j2"])
d = j2 - j1
print("弦 = 交接处：")
print("  j1 = %s" % np.array2string(j1, precision=6))
print("  j2 = %s" % np.array2string(j2, precision=6))
print("  |d| = %.6f   （= 2Z，半弦 Z = %.6f）" % (np.linalg.norm(d), np.linalg.norm(d) / 2))
print("  弦中点 |Pmid| = %.6f" % np.linalg.norm(0.5 * (j1 + j2)))
print()

u = nz(a0)
r = res_from_theta(a0, 0.0)
w = r - float(np.dot(r, u)) * u
ghat = nz(w)
print("起点 a0 = %s" % np.array2string(a0, precision=6))
print("ghat    = %s" % np.array2string(ghat, precision=6))
print()

print("沿大圆走，看每一步的几何：")
print("  %9s %12s %12s %12s %12s %12s" %
      ("s", "anch·d̂", "anch·ê1", "Z", "alpha", "k"))
for s in np.linspace(0.0, 2.1513, 25):
    a = nz(math.cos(s) * u + math.sin(s) * ghat) * SCALE
    e1 = nz(a)
    dd = float(np.dot(d, e1))
    perp = d - dd * e1
    ne = float(np.linalg.norm(perp))
    Z = 0.5 * ne
    vA = float(np.dot(j1, perp / ne)) if ne > 1e-300 else 0.0
    vB = float(np.dot(j2, perp / ne)) if ne > 1e-300 else 0.0
    gamma = float(np.linalg.norm(a))
    cA, cB = float(np.dot(j1, e1)), float(np.dot(j2, e1))
    det = vA * vA * vB - vB * vB * vA
    alpha = ((cA - gamma) * vB - (cB - gamma) * vA) / det if abs(det) > 1e-300 else float("nan")
    k = 2.0 * Z * Z * alpha if not math.isnan(alpha) else float("nan")
    print("  %9.4f %12.6f %12.6f %12.6f %12.3e %12.4f"
          % (s, dd / max(np.linalg.norm(d), 1e-30), float(np.dot(a, e1)), Z, alpha, k))
print()
print("看 alpha 的分母 det = vA²vB − vB²vA = vA·vB·(vA − vB)：")
print("  当 vA ≈ 0 或 vB ≈ 0 或 vA ≈ vB 时 det → 0 ⇒ alpha → ∞ ⇒ 能量尖峰。")
print()
for s in (0.6454, 1.6135):
    a = nz(math.cos(s) * u + math.sin(s) * ghat) * SCALE
    e1 = nz(a)
    dd = float(np.dot(d, e1))
    perp = d - dd * e1
    ne = float(np.linalg.norm(perp))
    e2 = perp / ne
    vA = float(np.dot(j1, e2))
    vB = float(np.dot(j2, e2))
    det = vA * vA * vB - vB * vB * vA
    print("  s=%.4f: vA=%+.6f vB=%+.6f  det=%+.3e  |d·ê1|=%.6f  Z=%.6f"
          % (s, vA, vB, det, abs(dd), 0.5 * ne))
