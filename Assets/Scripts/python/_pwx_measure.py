# -*- coding: utf-8 -*-
"""把"弦与弧到底交不交"彻底钉死的数值测量（全部在 3D 里做，不用任何抽象坐标）。

三个独立测量：
  M1 弦上采样点到弧（v 参数扫描）的最短距离 —— 复现诊断脚本的 5.26e-4
  M2 弦两端在弧【自己生效的】参数化下的 (u,v) —— 判断它们是否落在弧的参数域内
  M3 弧的参数域内是否存在 v 使 P(v) 落在弦线段上（严格相交判据）
  M4 弧端点 (v = ±Z) 到原点的距离 —— 核对弧的几何位置

运行: python _pwx_measure.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import vss1, nz

ZL = 0.7
Z2 = 1.0 - ZL
V3 = nz([0.160096, 0.0, 0.987101])
s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)

V, VA, VD = s["V"], s["V_A"], s["V_D"]
vc, vc1, Vq1, Vq2 = s["v_c"], s["v_c1"], s["V_q1"], s["V_q2"]

print("=" * 78)
print("输入")
print("=" * 78)
print("  zLength = %.6f   z2 = 1 − zLength = %.6f" % (ZL, Z2))
print("  |V| = %.6f   |V_A| = %.6f   |v_c| = %.6f   |v_c1| = %.6f"
      % (np.linalg.norm(V), np.linalg.norm(VA), np.linalg.norm(vc), np.linalg.norm(vc1)))
print("  |v_c1 − v_c| = %.6f" % np.linalg.norm(vc1 - vc))

# ---- 弧1 的精确参数化：与 GetParabolaSegmentPoints 逐行一致 ----
e1 = nz(V)
d = VD - VA
perp = d - float(np.dot(d, e1)) * e1
Zarc = np.linalg.norm(perp) * 0.5
e2 = perp / np.linalg.norm(perp)
vA = float(np.dot(VA, e2))
vB = float(np.dot(VD, e2))
print()
print("  弧1 参数化 (GetParabolaSegmentPoints):")
print("    e1 = %s" % np.array2string(e1, precision=6))
print("    e2 = %s" % np.array2string(e2, precision=6))
print("    Z  = |Δ|/2 = %.6f      vA = %.6f   vB = %.6f" % (Zarc, vA, vB))
print("    u(v) = zL − (zL/Z²)v²,  v ∈ [%.4f, %.4f]" % (vA, vB))


def arc_point(v):
    return (ZL - (ZL / (Zarc * Zarc)) * v * v) * e1 + v * e2


def uv(p):
    return float(np.dot(p, e1)), float(np.dot(p, e2))


# ================================================================== M1
print()
print("=" * 78)
print("M1  弦 ↔ 弧 的最短距离（3D 直接测量）")
print("=" * 78)
vs = np.linspace(vA, vB, 200001)
arc_pts = np.stack([(ZL - (ZL / (Zarc * Zarc)) * v * v) * e1 + v * e2 for v in vs])
seg_ts = np.linspace(0.0, 1.0, 20001)
seg_pts = np.stack([vc + t * (vc1 - vc) for t in seg_ts])
dmin, arg = np.inf, None
for q in seg_pts[::20]:
    dd = np.linalg.norm(arc_pts - q[None, :], axis=1)
    i = int(np.argmin(dd))
    if dd[i] < dmin:
        dmin, arg = float(dd[i]), (q, vs[i])
print("  min |seg − arc| = %.6e" % dmin)
print("    出现在 弦参数 s ≈ %.6f  弧参数 v ≈ %.6f" %
      (float(np.dot(arg[0] - vc, vc1 - vc) / np.dot(vc1 - vc, vc1 - vc)), arg[1]))
print("  （诊断脚本报 5.2643e-04 ⇒ %s）" %
      ("一致" if abs(dmin - 5.2643e-4) / 5.2643e-4 < 0.2 else "不一致"))

# ================================================================== M2
print()
print("=" * 78)
print("M2  弦两端在弧自己的参数化下的 (u,v)")
print("=" * 78)
for nm, p in (("v_c", vc), ("v_c1", vc1)):
    u, v = uv(p)
    inside = vA - 1e-12 <= v <= vB + 1e-12
    print("  %-5s (u,v) = (%+.6f, %+.6f)   v 在 [%.4f,%.4f] 内? %-5s   |P| = %.6f"
          % (nm, u, v, vA, vB, inside, np.linalg.norm(p)))
print()
print("  ⇒ 弦是 u = %.6f（常数）的水平线段，v ∈ [%.5f, %.5f]" % (uv(vc)[0], uv(vc)[1], uv(vc1)[1]))
print("     弧是 u(v) = %.4f − %.4f·v²" % (ZL, ZL / (Zarc * Zarc)))

# ================================================================== M3
print()
print("=" * 78)
print("M3  弧的参数域内，有没有 v 使 P(v) 落在线段 v_c→v_c1 上（严格判据）")
print("=" * 78)
u_c = uv(vc)[0]
# P(v) 的 u 必须等于 u_c，且对应的 3D 点必须在线段上
lhs = ZL - (ZL / (Zarc * Zarc)) * vs * vs
cand = np.where(np.abs(lhs - u_c) < 1e-6)[0]
print("  弧上满足 u(v) = u_c = %.6f 的 v 个数（容差 1e-6）= %d" % (u_c, cand.size))
if cand.size:
    for i in cand[:4]:
        v = vs[i]
        P = arc_point(v)
        t = float(np.dot(P - vc, vc1 - vc) / np.dot(vc1 - vc, vc1 - vc))
        perp_dist = float(np.linalg.norm(P - (vc + t * (vc1 - vc))))
        print("    v = %+.6f   P = %s   s = %+.6f   P 到弦的垂距 = %.3e"
              % (v, np.array2string(P, precision=6), t, perp_dist))
else:
    print("    ⇒ 没有任何 v 让弧点 u 等于弦的 u ⇒ 【弦与弧不相交】")

# 解析解： zL − (zL/Z²)v² = u_c  ⇒  v² = Z²(zL − u_c)/zL
rhs = Zarc * Zarc * (ZL - u_c) / ZL
print()
print("  解析： v² = Z²(zL − u_c)/zL = %.6f² × (%.4f − %.4f)/%.4f = %.6f"
      % (Zarc, ZL, u_c, ZL, rhs))
if rhs < 0:
    print("  ⇒ v² < 0 ⇒ 【实数域内无解】⇒ 弦与弧确实不相交，最短距离 %.4e 是真实的间隙。"
          % dmin)
else:
    vv = math.sqrt(rhs)
    print("  ⇒ v = ±%.6f ，且需 |v| ≤ Z = %.4f ⇒ %s" %
          (vv, Zarc, "落在参数域内 ⇒ 相交" if vv <= Zarc else "超出参数域 ⇒ 不相交"))

# ================================================================== M4
print()
print("=" * 78)
print("M4  弧端点到原点的距离（核对弧的几何位置）")
print("=" * 78)
for v in (vA, 0.0, vB, -Zarc, Zarc):
    P = arc_point(v)
    print("  v = %+.5f    P = %s   |P| = %.6f" %
          (v, np.array2string(P, precision=6), np.linalg.norm(P)))
print()
print("  zL = %.4f ；V_A 到原点 %.6f ；V_D 到原点 %.6f"
      % (ZL, np.linalg.norm(VA), np.linalg.norm(VD)))
print("  ⇒ 若弧的两端就等于 V_A / V_D，则端点到原点应为 |V_A| = z2 = %.4f" % Z2)
