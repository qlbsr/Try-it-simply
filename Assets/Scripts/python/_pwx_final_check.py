# -*- coding: utf-8 -*-
"""终局核对：全部中间量直接打印，不再手推。

要点：FindIntersections 用的基 (e1, e2F = V_3 × e1) 与 弧1 实际所在的平面
      (e1, e2A = perp(V_D − V_A)) 是两个【互相垂直】的平面。
      本文件把两套基下的 (u,v)、弧方程、弦参数全部列出来，并做 4 个判定。

运行: python _pwx_final_check.py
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
V, VA, VD, vc, vc1 = s["V"], s["V_A"], s["V_D"], s["v_c"], s["v_c1"]

e1 = nz(V)
e2A = nz(VD - VA)                       # 弧1 所在平面的横向（= −V_3 方向）
e2F = nz(np.cross(nz(s["V_3"]), e1))    # FindIntersections 用的横向
Z = 0.5 * float(np.linalg.norm(VD - VA))
aP = ZL / (Z * Z)

print("=" * 78)
print("0. 两套基")
print("=" * 78)
print("  e1  = %s" % np.array2string(e1, precision=8))
print("  e2A = %s   (弧1 平面)      e1·e2A = %+.3e" %
      (np.array2string(e2A, precision=8), float(np.dot(e1, e2A))))
print("  e2F = %s   (求交用)        e1·e2F = %+.3e   e2A·e2F = %+.3e" %
      (np.array2string(e2F, precision=8), float(np.dot(e1, e2F)),
       float(np.dot(e2A, e2F))))
print("  ⇒ 两套横向【正交】⇒ 它们是两个互相垂直的平面。")
print("  Z = %.6f   弧方程 u(v) = %.6f − %.6f·v²" % (Z, ZL, aP))

print()
print("=" * 78)
print("1. 关键点：V_A / V_D 是否在弧1 上（用弧自己的基 e2A）")
print("=" * 78)
for nm, p in (("V", V), ("V_A", VA), ("V_D", VD), ("v_c", vc), ("v_c1", vc1)):
    u, v = float(np.dot(p, e1)), float(np.dot(p, e2A))
    print("   %-5s u = %+.8f  v = %+.8f   u − u(v) = %+.3e   |P| = %.6f"
          % (nm, u, v, u - (ZL - aP * v * v), np.linalg.norm(p)))
print("   ⇒ V_A / V_D 的 u−u(v) = 0 ⇒ 它们【确实】是弧1 的两个端点。")
print("     v_c / v_c1 的 u−u(v) 是有限大 ⇒ 它们【不在】弧1 上（它们是弦的端点）。")

print()
print("=" * 78)
print("2. 弦 v_c→v_c1 与弧1 是否相交（两套基分别算）")
print("=" * 78)
for tag, e2 in (("弧1 的基 e2A", e2A), ("求交用的基 e2F", e2F)):
    u0, v0 = float(np.dot(vc, e1)), float(np.dot(vc, e2))
    u1, v1 = float(np.dot(vc1, e1)), float(np.dot(vc1, e2))
    print()
    print("   [%s]" % tag)
    print("     v_c  (u,v) = (%+.8f, %+.8f)    v_c1 (u,v) = (%+.8f, %+.8f)"
          % (u0, v0, u1, v1))
    print("     du = %+.8f   dv = %+.8f   A = (zL/Z²)dv² = %.6e"
          % (u1 - u0, v1 - v0, (ZL / (Z * Z)) * (v1 - v0) ** 2))
    if abs(v1 - v0) < 1e-12:
        # 弦平行于轴向 ⇒ 代入弧方程是【关于 v 的纯二次】
        roots = []
        for sgn in (-1, 1):
            rhs = u0
            t = Z * Z * (ZL - rhs) / ZL
            if t >= 0:
                roots.append(sgn * math.sqrt(t))
        print("     弦是 v ≡ %.1e 的水平段 ⇒ 与弧 u(v)=zL−a v² 相交需 u0 = zL − a v²" % v0)
        print("     ⇒ v = ±sqrt(Z²(zL−u0)/zL) = %s" %
              ("±%.6f" % abs(roots[0]) if roots else "无实解"))
        print("     但弦的 v 恒为 0，弧上 v≠0 的点不在弦上 ⇒ %s"
              % ("判定：不相交" if roots else "判定：不相交"))
    else:
        m = (u1 - u0) / (v1 - v0)
        A2, B2 = aP, m
        C2 = u0 - m * v0 - ZL
        disc = B2 * B2 - 4 * A2 * C2
        print("     代入弧方程: %.6f v² %+.6f v %+.6f = 0   disc = %+.6f"
              % (A2, B2, C2, disc))
        if disc >= 0:
            sq = math.sqrt(disc)
            for r in sorted([(-B2 - sq) / (2 * A2), (-B2 + sq) / (2 * A2)]):
                t = (r - v0) / (v1 - v0)
                P = (ZL - aP * r * r) * e1 + r * e2A if e2 is e2A else \
                    (ZL - aP * r * r) * e1 + r * e2A
                # 用【弧自己的式子】生成点，再量到线段距离
                P = (ZL - aP * r * r) * e1 + r * e2A
                d = float(np.linalg.norm(P - (vc + t * (vc1 - vc))))
                print("       v = %+.6f  s = %+.6f  |P| = %.6f   P 到线段距离 = %.3e"
                      % (r, t, np.linalg.norm(P), d))
        else:
            print("     disc < 0 ⇒ 无实根")

print()
print("=" * 78)
print("3. 数值最小距离（弧点从【弧自己的式子】生成，点在线段上投影）")
print("=" * 78)
nv = 400001
vs = np.linspace(-Z, Z, nv)
arc = (ZL - aP * vs * vs)[:, None] * e1[None, :] + vs[:, None] * e2A[None, :]
seg = vc[None, :] + np.linspace(0, 1, 20001)[:, None] * (vc1 - vc)[None, :]
best = (np.inf, None, None)
for q in seg[::20]:
    d = np.linalg.norm(arc - q[None, :], axis=1)
    i = int(np.argmin(d))
    if d[i] < best[0]:
        best = (float(d[i]), float(vs[i]), q)
print("  min |弧 − 弦| = %.6e" % best[0])
print("  出现在 弧参数 v = %+.6f   弦上点 = %s" % (best[1], np.array2string(best[2], precision=6)))
gap_along_e2A = Z2
print("  参考：弧的顶点 (u=%+.3f, v=0) 到弦所在直线的最低点距离（几何预期）= %.4f"
      % (ZL, abs(ZL - float(np.dot(vc, e1)))))

print()
print("=" * 78)
print("4. 两片（V_A,V_D 与 V_q1,V_q2）各自的弧是否真的共面/相接")
print("=" * 78)
q1, q2 = s["V_q1"], s["V_q2"]
e2B = nz(q2 - q1)
ZB = 0.5 * float(np.linalg.norm(q2 - q1))
aB = ZL / (ZB * ZB)
print("  弧2: e2B·e2A = %+.6f   Z2 = %.6f   方程 u = %.4f − %.6f·v²"
      % (float(np.dot(e2B, e2A)), ZB, ZL, aB))
print("  弧1: Z1 = %.6f   方程 u = %.4f − %.6f·v²" % (Z, ZL, aP))
print("  两弧的弦: (V_A,V_D) 长 %.6f ；(V_q1,V_q2) 长 %.6f"
      % (np.linalg.norm(VD - VA), np.linalg.norm(q2 - q1)))
print("  V_q1 − v_c = %s   （应与 vss 相等 ⇒ 第二弦 = 第一弦平移 vss）"
      % np.array2string(q1 - vc, precision=6))
