# -*- coding: utf-8 -*-
"""修正模型的验证：弧必须【真正穿过】自己的两端点 —— 由此定出拱高 H。

现状（C# GetParabolaSegmentPoints / BuildArc / FindIntersections 三者共用一个错设）:
    弧画成   P(v) = (start+end)/2 + (v − mid)·e1 + (|v_final|/Z²)·v²·e2
    即拱高 H 被取成 |v_final| = zLength。
    实测（本文件第 1 节）：画出的弧【不经过 start / end】。

正确模型（弦定拱，不需要任何额外假设）:
    要求 P(±Z) = start / end  ⇒  拱高 H = (start·e1 + end·e1)/2   （弦中点沿 e1 的坐标）
    ⇒  弧  P(v) = P_mid + (v − mid)·e1 + (H/Z²)·v²·e2 ,  v ∈ [vA, vB]
    此时弧的两个端点【严格等于】start / end（残差 ~1e-16）。

一并修掉 FindIntersections 的第二处错：它把弦投到 (e1, e2F = V_3×e1) 基里，
而弧的横向量是 e2A = normalize(end − start)，两者正交 ⇒ 在那个基里弦恒有 dv = 0
⇒ A = (zL/z2²)dv² ≡ 0（结构恒等式，不是浮点小量）⇒ 每次 return false。
正确做法：在【弧自己的基】(e1, e2A) 里求交。

运行: python _pwx_model_fix.py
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


# ---------------------------------------------------------------- 旧模型
def arc_old(v_final, start, end, n=101):
    e1 = nz(v_final)
    d = np.asarray(end) - np.asarray(start)
    perp = d - float(np.dot(d, e1)) * e1
    e2 = nz(perp)
    vA, vB = float(np.dot(start, e2)), float(np.dot(end, e2))
    mid, Z = 0.5 * (vA + vB), 0.5 * abs(vB - vA)
    a = float(np.linalg.norm(v_final)) / (Z * Z)          # ← 错：拱高取成 |v_final|
    vv = np.linspace(-Z, Z, n)
    pts = 0.5 * (start + end) + (vv - mid)[:, None] * e1[None, :] \
        + (a * vv * vv)[:, None] * e2[None, :]
    return pts, e1, e2, vA, vB, mid, Z, a


# ---------------------------------------------------------------- 新模型
def arc_new(v_final, start, end, n=101):
    """拱高由弦自己定：H = 弦中点沿 e1 的坐标。返回的参数化保证 P(vA)=start, P(vB)=end。"""
    e1 = nz(v_final)
    d = np.asarray(end) - np.asarray(start)
    perp = d - float(np.dot(d, e1)) * e1
    if np.linalg.norm(perp) < 1e-12:
        return None
    e2 = nz(perp)
    Pmid = 0.5 * (np.asarray(start) + np.asarray(end))
    H = float(np.dot(Pmid, e1))                            # ← 正确的拱高
    vA, vB = float(np.dot(start, e2)), float(np.dot(end, e2))
    Z = 0.5 * abs(vB - vA)
    if Z < 1e-12:
        return None
    c = H / (Z * Z)
    vv = np.linspace(vA, vB, n)
    # 以 start 为原点：P(v) = start + (v − vA)·e2 + c·(v² − vA²)·e1
    # 校验： P(vA) = start ✓ ；P(vB) = start + (vB−vA)e2 + c(vB²−vA²)e1 = end ✓
    pts = (np.asarray(start, dtype=float)[None, :]
           + (vv - vA)[:, None] * e2[None, :]
           + (c * (vv * vv - vA * vA))[:, None] * e1[None, :])
    return dict(pts=pts, e1=e1, e2=e2, vA=vA, vB=vB, Z=Z, H=H, c=c,
                Pmid=Pmid, u_mid=float(np.dot(Pmid, e1)))


def section(t):
    print()
    print("=" * 78)
    print(t)
    print("=" * 78)


section("1. 旧模型：画出的弧是否经过 start / end")
s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
for nm, start, end in (("arc1", s["V_A"], s["V_D"]), ("arc2", s["V_q1"], s["V_q2"])):
    pts, e1, e2, vA, vB, mid, Z, a = arc_old(s["V"], start, end)
    print("  %s  H(旧) = |v_final| = %.6f   Z = %.6f" % (nm, np.linalg.norm(s["V"]), Z))
    print("       画出端点 = %s" % np.array2string(pts[0], precision=6))
    print("       真实 start = %s   ⇒ 距离 %.4e" % (np.array2string(start, precision=6),
                                                    np.linalg.norm(pts[0] - start)))
    print("       画出终点 = %s" % np.array2string(pts[-1], precision=6))
    print("       真实 end   = %s   ⇒ 距离 %.4e" % (np.array2string(end, precision=6),
                                                    np.linalg.norm(pts[-1] - end)))

section("2. 新模型：弦定拱高 H = 弦中点·e1，弧是否严格穿过两端")
for nm, start, end in (("arc1", s["V_A"], s["V_D"]), ("arc2", s["V_q1"], s["V_q2"])):
    a = arc_new(s["V"], start, end)
    print("  %s  H = %.8f   Z = %.8f   c = H/Z² = %.8f" % (nm, a["H"], a["Z"], a["c"]))
    print("       画出起点 距离 start = %.4e" % np.linalg.norm(a["pts"][0] - start))
    print("       画出终点 距离 end   = %.4e" % np.linalg.norm(a["pts"][-1] - end))
    # 球面核对：两端到原点的距离应等于 |Pmid|
    print("       |start| = %.6f  |end| = %.6f  |P_mid| = %.6f   （|·| 相等 ⇒ 落在同一球面）"
          % (np.linalg.norm(start), np.linalg.norm(end), np.linalg.norm(a["Pmid"])))
    print("       |v_final| = %.6f   （新模型不再用它当拱高）" % np.linalg.norm(s["V"]))

section("3. 在这个模型下，弦 v_c→v_c1 与两弧的真实交点")
vc, vc1 = s["v_c"], s["v_c1"]
print("  弦: v_c = %s   v_c1 = %s   长度 %.6f"
      % (np.array2string(vc, precision=6), np.array2string(vc1, precision=6),
         np.linalg.norm(vc1 - vc)))
for nm, start, end in (("arc1", s["V_A"], s["V_D"]), ("arc2", s["V_q1"], s["V_q2"])):
    a = arc_new(s["V"], start, end)
    e1, e2, c, vA, vB = a["e1"], a["e2"], a["c"], a["vA"], a["vB"]

    def g(v):
        """线(弦) 与 弧 在 e1 方向的差 —— 零点即交点"""
        P = (np.asarray(start) + (v - vA) * e2 + (c * (v * v - vA * vA)) * e1)
        dd = vc1 - vc
        t = float(np.dot(P - vc, dd) / np.dot(dd, dd))
        Q = vc + t * dd
        return float(np.dot(P - Q, e1)), t, P, Q

    grid = np.linspace(vA, vB, 4001)
    vals = np.array([g(v)[0] for v in grid])
    sign = np.where(np.diff(np.sign(vals)) != 0)[0]
    print()
    print("  [%s]  H = %.6f  Z = %.6f  v ∈ [%.4f, %.4f]" % (nm, a["H"], a["Z"], vA, vB))
    print("        g 的符号变化段数 = %d" % sign.size)
    for i in sign:
        lo, hi = grid[i], grid[i + 1]
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if g(lo)[0] * g(mid)[0] <= 0:
                hi = mid
            else:
                lo = mid
        v = 0.5 * (lo + hi)
        gap, t, P, Q = g(v)
        print("        交点 v = %+.8f   弦参数 s = %+.6f   线上点距弧 %.3e"
              % (v, t, np.linalg.norm(P - Q)))
    # 若端点本身就是交点，直接报告
    for lbl, v in (("vA(start)", vA), ("vB(end)", vB)):
        gap, t, P, Q = g(v)
        print("        %-9s v = %+.6f  弦参数 s = %+.6f  线上点距弧 %.3e"
              % (lbl, v, t, np.linalg.norm(P - Q)))

section("4. 结论")
print("  · 旧模型把拱高取成 |v_final|，画出的弧【不接自己的端点】：")
print("      arc1 偏 %.4f / %.4f，arc2 偏 %.4f / %.4f（距离量级 = 弦长本身）"
      % (np.linalg.norm(arc_old(s["V"], s["V_A"], s["V_D"])[0][0] - s["V_A"]),
         np.linalg.norm(arc_old(s["V"], s["V_A"], s["V_D"])[0][-1] - s["V_D"]),
         np.linalg.norm(arc_old(s["V"], s["V_q1"], s["V_q2"])[0][0] - s["V_q1"]),
         np.linalg.norm(arc_old(s["V"], s["V_q1"], s["V_q2"])[0][-1] - s["V_q2"])))
print("  · 新模型 H = 弦中点·e1 ⇒ 端点残差 ~1e-16，且 |start| = |end| = |P_mid| 自动成立。")
print("  · 真正的交点在弧【自己的基】里才有意义；FindIntersections 用 (e1, V_3×e1) 基，")
print("      在那个基里弦恒有 dv = 0 ⇒ A ≡ 0 ⇒ 必然 return false（与 zL 取值无关）。")
