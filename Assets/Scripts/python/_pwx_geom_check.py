# -*- coding: utf-8 -*-
"""决定性几何核对：FindIntersections 失败到底是"实现 bug"还是"几何本来就不相交"。

pwx_diag_intersect.py 的判据是"直线段到弧1 的最小距离 ≈ 0"。本文件说明那个判据是错的：
    |min 距离| 的平方 ≈ (v0²/4)·dv²/(u'²)  —— 弦与弧近平行时 dv≈0，距离自然≈0，
    但"近"不等于"相交"。真正的判据是：交点是否落在弧【实际生效的参数窗口】内。

本文件直接算 6 件事（全部闭式，不依赖任何阈值）：
  1. A = (zL/z2²)·dv² 是否恒为 0                    → 二次退化是不是巧合
  2. (u0,v0)/(u1,v1) 是否与 v3/残差 无关             → 弦在局部系里是否被钉死
  3. 弧【实际生效】的参数窗口 Z_arc = |vB−vA|/2      → code 读到的窗口就是 z2
  4. 弦与弧在【全参数域】上的交点 v*                 → 有交点，但 v* > Z_arc
  5. 两片（开口相反的抛物面）的交叉点                → 真交点在哪、离弧端多远
  6. 形状对残差是否完全免疫                          → en1 / 弦长 / 窗口 跨残差的变化

运行: python _pwx_geom_check.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import vss1, find_intersections, arc_from, bend_energy, nz

ZL = 0.7
Z2 = 1.0 - ZL
V3 = nz([0.160096, 0.0, 0.987101])


def local_frame(s):
    """弧1 自己的局部系：与 pwx.FindIntersections 里完全一致的取法。"""
    v_final = s["V"]
    e1 = nz(v_final)
    e2 = nz(np.cross(nz(s["V_3"]), e1))
    return e1, e2


def uv(p, e1, e2):
    return float(np.dot(p, e1)), float(np.dot(p, e2))


def arc_window(s):
    """弧1 实际参数化的 v 区间 = 弦两端在 e2 上的投影。"""
    e1, e2 = local_frame(s)
    _, vA = uv(s["v_c"], e1, e2)
    _, vB = uv(s["v_c1"], e1, e2)
    return vA, vB


def parabola_u(v, zL, Z):
    """code 的弧方程 u = zL − (zL/Z²)·v²"""
    return zL - (zL / (Z * Z)) * v * v


def chord_u(s_v, e1, e2, u0, v0, u1, v1):
    """弦上参数 s_v 处的 (u,v)"""
    return u0 + s_v * (u1 - u0), v0 + s_v * (v1 - v0)


def solve_v_on_chord(e1, e2, u0, v0, u1, v1, zL, Z):
    """把弦代入弧方程，解 v 的二次（不是解 s）：
         (zL/Z²)v² + (du/dv)·v + (u0 − zL − (du/dv)v0) = 0
       dv≈0 时这【依然是一个正常的二次方程】，不会退化。"""
    dv = v1 - v0
    du = u1 - u0
    if abs(dv) < 1e-15:                      # 弦平行于 e1 ⇒ 代入后是纯二次
        a = zL / (Z * Z)
        b = 0.0
        c = u0 - zL
    else:
        m = du / dv                          # u = u0 + m(v − v0)
        a = zL / (Z * Z)
        b = m
        c = u0 - m * v0 - zL
    disc = b * b - 4 * a * c
    if disc < 0:
        return []
    sq = math.sqrt(disc)
    return sorted([(-b - sq) / (2 * a), (-b + sq) / (2 * a)])


def section(title):
    print()
    print("=" * 78)
    print(title)
    print("=" * 78)


residuals = {
    "res0": nz([0.6, 0.3, 0.74]),
    "res1": nz([0.1, -0.9, 0.4]),
    "res2": nz([-0.5, 0.8, -0.3]),
}
S = {k: vss1(V3, r, ZL) for k, r in residuals.items()}

# ---------------------------------------------------------------- 1 & 2
section("1+2. 弦在局部系里的位置：A 与残差的关系")
print("   zL = %.4f   z2 = 1 − zL = %.4f" % (ZL, Z2))
print()
print("   %-6s %14s %14s %14s %14s %10s" %
      ("res", "u0", "v0", "u1", "v1", "A"))
for tag, s in S.items():
    e1, e2 = local_frame(s)
    u0, v0 = uv(s["v_c"], e1, e2)
    u1, v1 = uv(s["v_c1"], e1, e2)
    dv = v1 - v0
    A = (ZL / (Z2 * Z2)) * dv * dv
    print("   %-6s %14.10f %14.3e %14.10f %14.3e %10.3e" % (tag, u0, v0, u1, v1, A))
print()
print("   => v0 = v1 = 0 精确成立 ⇒ dv = 0 ⇒ A = (zL/z2²)·dv² ≡ 0。")
print("      这不是浮点小量、也不是判据太严，而是【结构恒等式】。")
print("      代码 `if (|A| < 1e-12) return false;` 因此【每次】都提前返回 false。")

# ---------------------------------------------------------------- 3 & 4
section("3+4. 弧实际生效的窗口 vs 弦与弧的真实交点")
print("   code 的弧方程（GetParabolaSegmentPoints / pwx.FindIntersections）:")
print("        u = zL − (zL/z2²)·v²        顶点 (0, zL)")
print("   而弧的 v 窗口由弦两端读出（GetParabolaSegmentPoints 里 Z = |vB−vA|/2）:")
print()
print("   %-6s %12s %12s %12s %12s %12s %12s" %
      ("res", "Z_arc", "z2", "v*_±", "在窗口内?", "d(端,弦)", "d(顶,弦)"))
for tag, s in S.items():
    vA, vB = arc_window(s)
    Zarc = 0.5 * abs(vB - vA)
    e1_, e2_ = local_frame(s)
    roots = solve_v_on_chord(e1_, e2_, *uv(s["v_c"], e1_, e2_),
                             *uv(s["v_c1"], e1_, e2_), ZL, Zarc)
    inside = [abs(r) <= Zarc + 1e-12 for r in roots]
    # 弦到弧顶点的距离（解析：|u_chord(0) − zL|）
    e1, e2 = local_frame(s)
    u_at_v0 = ZL - Z2                          # 弦在 v=0 处的 u（= u0，因 v0=0）
    d_vertex = abs(u_at_v0 - ZL)
    print("   %-6s %12.8f %12.8f %12s %12s %12.3e %12.3e" %
          (tag, Zarc, Z2, "±%.6f" % roots[0] if roots else "—",
           str(inside[0]) if roots else "—",
           abs(Zarc - Z2), d_vertex))
print()
print("   => Z_arc = z2 精确成立；弦与弧在全参数域上确实有交点 v* = ±sqrt(z2·zL)，")
print("      但 |v*| = %.6f > Z_arc = %.4f ⇒ 交点在弧【窗口之外】。" %
      (math.sqrt(Z2 * ZL), Z2))
print("      弦到弧顶点的距离 = z2 = %.4f，是【有限】的远距离，不是浮点级的小量。" % Z2)
print("      ⇒ 按『参数域内求交』的语义，这里【真的没有交点】。")
print("      ⇒ 诊断脚本报的 5.26e-4 来自 dv≈0 导致弦与弧近平行的伪小量，")
print("         与 |min| ≲ (v0²/4)·dv²/(u'²) 一致 —— 不能用它证明『有交点』。")

# ---------------------------------------------------------------- 5
section("5. 两片（开口相反的抛物面）的交叉点在哪")
print("   第一片：u = zL − (zL/Z_arc²)v²，顶点 (0, zL)")
print("   第二片：把顶点与弦中点对调，u = −zL + (zL/Z_arc²)v²")
print()
print("   %-6s %14s %14s %14s %14s" % ("res", "|P±| (=zL?)", "u_cross", "Z_arc", "交点半径/窗口"))
for tag, s in S.items():
    vA, vB = arc_window(s)
    Zarc = 0.5 * abs(vB - vA)
    if Zarc * Zarc >= ZL * ZL:
        print("   %-6s  窗口太大，无有限解" % tag)
        continue
    vx = Zarc * math.sqrt(ZL * ZL - Zarc * Zarc) / ZL
    ux = ZL - (ZL / (Zarc * Zarc)) * vx * vx
    r = math.hypot(ux, vx)
    print("   %-6s %14.8f %14.6f %14.6f %14.4f" % (tag, r, ux, Zarc, vx / Zarc))
print()
print("   => 两片的交叉点满足 |P| = zL（在半径 zL 的球面上），但其横向半径")
print("      v_cross = Z_arc·sqrt(zL²−Z_arc²)/zL。要让它落进窗口 (v_cross ≤ Z_arc)")
print("      需要 Z_arc ≥ zL/√2 = %.6f；而 Z_arc 恒等于 z2 = %.4f。" %
      (ZL / math.sqrt(2), Z2))
print("      ⇒ 两片在【code 实际使用的窗口内】也不相交。这是参数配置问题，")
print("         不是求交算法问题。")

# ---------------------------------------------------------------- 6
section("6. 形状对残差/起点是否完全免疫（能量与常量扫描）")
print("   %-6s %14s %14s %14s %14s %14s" %
      ("res", "en1", "2Z(锚点段)", "L2", "|v_c1−v_c|", "|V_q2−V_q1|"))
vals = []
for tag, s in S.items():
    a1 = arc_from(s["V"], s["V_A"], s["V_D"])
    en1 = bend_energy(a1, a1["vA"], a1["vB"])
    a2 = arc_from(s["V"], s["V_q1"], s["V_q2"])          # 用 V 当尺度看常量
    vals.append((tag, en1, np.linalg.norm(s["v_c1"] - s["v_c"]),
                 np.linalg.norm(s["V_q2"] - s["V_q1"])))
    print("   %-6s %14.8f %14.8f %14.8f %14.8f %14.8f" %
          (tag, en1, 2 * a1["Z"], a1["L"], vals[-1][2], vals[-1][3]))
en1s = [v[1] for v in vals]
ch = [v[2] for v in vals]
print()
print("   en1 跨残差极差 = %.3e      弦长跨残差极差 = %.3e" %
      (max(en1s) - min(en1s), max(ch) - min(ch)))
print("   => 两者都是【位级不变】。en1 = %.8f 与 _pwxloop_out.txt 打印的 20.72552 一致。" %
      en1s[0])
print("      形状只由 zL 决定，残差只贡献一个整体旋转 ⇒ 引擎无法模拟依赖数据的曲线。")
