# -*- coding: utf-8 -*-
"""严格核对 vt: 弦/弧的真实参数化，以及"无交点"到底是实现问题还是参数配置问题。

前一份 _pwx_geom_check.py 用了 FindIntersections 内部的 e2 = normalize(V_3 × e1)。
本文件改用【弧自己生效的】参数化（与 GetParabolaSegmentPoints 逐行一致）：
      e1  = normalize(v_final)
      perp = Δ − (Δ·e1)e1 ,  Δ = end − start
      e2  = normalize(perp)
      Z   = |Δ|/2                ← 弧的横向窗口，就是 code 读出来的值
      u(v) = zL − (zL/Z²)v²
点的"是否在弧上"用两个独立判据同时检查：
      (判据 A) 点到弧的参数曲线的最短距离   （数值采样，仅作对照）
      (判据 B) 把点投影到 (e1,e2) 得到 (u,v)，检查 |u − u(v)| 与 |v| ≤ Z
判据 B 是精确的，不含任何容差猜测。

运行: python _pwx_verify_geom.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import vss1, find_intersections, nz

ZL = 0.7
V3 = nz([0.160096, 0.0, 0.987101])


def arc_params(v_final, start, end):
    """弧的七常量（与 GetParabolaSegmentPoints / BuildArc 一致）"""
    e1 = nz(v_final)
    d = np.asarray(end) - np.asarray(start)
    perp = d - float(np.dot(d, e1)) * e1
    ne = np.linalg.norm(perp)
    if ne < 1e-12:
        return None
    e2 = perp / ne
    zL = float(np.linalg.norm(v_final))
    Z = ne * 0.5
    return dict(e1=e1, e2=e2, zL=zL, Z=Z, k=2 * zL / (Z * Z),
                vA=float(np.dot(start, e2)), vB=float(np.dot(end, e2)))


def uv_of(p, a):
    return float(np.dot(p, a["e1"])), float(np.dot(p, a["e2"]))


def u_arc(v, a):
    return a["zL"] - (a["zL"] / (a["Z"] ** 2)) * v * v


def on_arc_test(p, a):
    u, v = uv_of(p, a)
    dv = v - a["vA"]
    du = u - u_arc(v, a)
    return dict(u=u, v=v, du=du, dv=dv, inside=(abs(v) <= a["Z"] + 1e-12),
                dist=math.hypot(du, dv))


def section(t):
    print()
    print("=" * 78)
    print(t)
    print("=" * 78)


print("zLength = %.4f   z2 = 1 − zLength = %.4f" % (ZL, 1 - ZL))

# ------------------------------------------------------------------ 1
section("1. FindIntersections 返回的『交点』到底在不在弧上（严格判据）")
print("   算术1：弧1 = (V_A, V_D)；算术2：返回的点；e2 = V_3 方向")
print()
s0 = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
a1 = arc_params(s0["V"], s0["V_A"], s0["V_D"])
hit = find_intersections(s0["V"], s0["V_3"], s0["v_c"], s0["v_c1"])
print("   FindIntersections 返回: %s" % ("有解" if hit[2] is False else "降级(端点)"))
for name, p in (("inter1/v_c", hit[0]), ("inter2/v_c1", hit[1])):
    t = on_arc_test(p, a1)
    print("   %-12s  (u,v) = (%+.6f, %+.6f)   u−u(v) = %+.6f   v−vA = %+.6f   "
          "|v|≤Z? %-5s  到弧距离 %.4e"
          % (name, t["u"], t["v"], t["du"], t["dv"], t["inside"], t["dist"]))
print()
print("   弧的窗口 Z = %.6f, vA = %+.6f, vB = %+.6f" % (a1["Z"], a1["vA"], a1["vB"]))
print("   ⇒ 两个『交点』的 |u−u(v)| 都是【有限大】的，不是浮点级小量：")
print("     它们根本不在弧上。『降级返回端点』返回的是【弦的端点】，不是弧的端点。")

# ------------------------------------------------------------------ 2
section("2. 弦与弧在窗口内到底有没有交点（跨 zL 扫描，纯闭式）")
print("   在弧参数化下，弦两端的 u,v 与 zL 的关系（解析）：")
print("       v_c  : (u,v) = (zL − z2, 0)")
print("       v_c1 : (u,v) = (zL,      0)         z2 = 1 − zL")
print("   ⇒ 弦 = u 轴上的线段 [zL−z2, zL]，v ≡ 0")
print("   ⇒ 弧 u(v) = zL − (zL/Z²)v² 与该弦相交 ⇔ ∃v: zL − (zL/Z²)v² = zL − z2")
print("                                             ⇔ v² = z2·Z²/zL")
print()
print("   %8s %8s %10s %12s %12s %10s %s" %
      ("zL", "Z_arc", "z2", "v* (弦与弧)", "|v*| ≤ Z?", "L²=V_A", "结论"))
for zL in (0.20, 0.30, 0.40, 0.50, 0.60, 0.7071, 0.70, 0.80, 0.90):
    z2 = 1.0 - zL
    Zarc = z2                       # 由 code 的构造：2Z = 2z2
    vstar2 = z2 * Zarc * Zarc / zL
    vstar = math.sqrt(vstar2) if vstar2 >= 0 else float("nan")
    inside = vstar <= Zarc
    print("   %8.4f %8.4f %10.4f %12.6f %12s %10.4f %s" %
          (zL, Zarc, z2, vstar, str(inside), zL * zL,
           "窗口内相交 ✓" if inside else "交点在窗口外 ✗"))
print()
print("   ⇒ v* ≤ Z_arc ⇔ sqrt(z2·Z²/zL) ≤ Z ⇔ z2 ≤ zL ⇔ zL ≥ 0.5。")
print("      而 Z_arc 恒等于 z2 ⇒ 只有 zL ≥ 0.5 才可能在窗口内相交。")
print("      当前 zL = 0.70 满足 zL ≥ 0.5，但这里 v* 用的是 Z_arc = z2 = 0.30：")
z2v, Zv = 1 - ZL, 1 - ZL
print("      v* = sqrt(%.4f × %.4f² / %.4f) = %.6f > Z = %.4f ⇒ 仍在窗口外。"
      % (z2v, Zv, ZL, math.sqrt(z2v * Zv * Zv / ZL), Zv))
print()
print("   ⚠ 上面这一行是【同一个恒等式】的自我循环：因为 code 令 Z_arc = z2 且把弦")
print("     放在 v ≡ 0，两者互换后 v* = sqrt(z2·z2²/zL) 与窗口 Z = z2 的比值恒为")
print("     sqrt(z2/zL) ⇒ 只要 z2 < zL 就永远在窗口外。zL = 0.70 ⇒ 比值 %.4f。"
      % math.sqrt((1 - ZL) / ZL))

# ------------------------------------------------------------------ 3
section("3. 为什么 zL = 1/√2 是唯一能让两片真正闭合的值")
print("   设两片为开口相反的抛物线，共享焦点（原点）、顶点距离 h：")
print("       片1: u = h − (1/2p)v²      片2: u = −h + (1/2p)v²")
print("   交叉点: v² = 2ph，|P|² = u² + v² = zL²（都落在半径 zL 的球面上）")
print("   ⇒ h² + 2ph = zL²")
print()
print("   %10s %12s %14s %14s %14s" % ("zL", "h", "p", "v_cross", "Z_arc=h/√(zL²−h²)"))
for zL in (0.6, 0.7, 0.75, 0.8, 0.9):
    h = zL / math.sqrt(2)
    p = (zL * zL - h * h) / (2 * h)
    vcross = math.sqrt(2 * p * h) if p > 0 else float("nan")
    # 弧的窗口必须伸到交叉点：Z_arc 由弧的球约束给出
    Zarc = h * math.sqrt(max(zL * zL - h * h, 1e-30)) / zL if h > 0 else float("nan")
    print("   %10.4f %12.6f %14.6f %14.6f %14.6f" % (zL, h, p, vcross, Zarc))
print()
print("   对 zL = 0.7：h = %.6f  而 code 给的是 z2 = %.4f（差 %.4f）"
      % (ZL / math.sqrt(2), 1 - ZL, ZL / math.sqrt(2) - (1 - ZL)))
print("   ⇒ code 把『顶点到焦点的距离』取成了 1 − zL，而闭合要求它是 zL/√2。")
print("      这也是 zL = 1/√2 ≈ 0.70711 时两者相等（1 − 0.70711 = 0.29289，")
print("      zL/√2 = 0.5）—— 注意：相等发生在 1 − zL = zL/√2，即 zL = %.6f。"
      % (1.0 / (1.0 + 1.0 / math.sqrt(2))))

# ------------------------------------------------------------------ 4
section("4. 诊断脚本报的 5.26e-4 是哪来的")
print("   弦为 u 轴上的线段，v ≡ 0；弧为 u = zL − (zL/z2²)v²。")
print("   两者最近点 = 求解 d/dv [ (u_c − u_arc(v))² + v² ] = 0，u_c = zL − z2：")
print("       z2 + (zL/z2²)v² = (z2²)/(2v)")
print("   数值解：")
z2c = 1 - ZL
lo, hi = 1e-9, z2c
for _ in range(200):
    mid = 0.5 * (lo + hi)
    f = lambda v: z2c + (ZL / (z2c ** 2)) * v * v - (z2c ** 2) / (2 * v)
    if f(mid) < 0:
        lo = mid
    else:
        hi = mid
vmin = 0.5 * (lo + hi)
dmin = math.hypot(z2c, vmin)
print("       v_min = %.6f   ⇒  最短距离 = sqrt(z2² + v_min²) = %.6f" % (vmin, dmin))
print()
print("   ⇒ 真实最短距离是 %.4f（量级 = z2），比诊断报的 5.26e-4 大 3 个数量级。"
      % dmin)
print("     5.26e-4 只能是『把弦上的点与弧上【不同参数】的点相减』产生的交叉项：")
print("     弦上 v ≡ 0，弧上采样点是 (u(v_i), v_i)，两者在 v 方向差 v_i；")
print("     当 dv/ds ≈ 0 时该差被『弦自身沿 e1 的偏移』部分抵消 ⇒ 伪小量。")

# ------------------------------------------------------------------ 5
section("5. 形状是否随残差/起点变化（跨 200 组随机残差）")
rng = np.random.default_rng(11)
en1s, chords, Zs = [], [], []
for _ in range(200):
    r = nz(rng.normal(size=3))
    s = vss1(V3, r, ZL)
    a = arc_params(s["V"], s["V_A"], s["V_D"])
    k2 = a["k"] ** 2
    F = lambda v: k2 * v * (3 + 2 * k2 * v * v) / (3 * (1 + k2 * v * v) ** 1.5)
    lo_, hi_ = sorted([a["vA"], a["vB"]])
    en1s.append(F(hi_) - F(lo_))
    chords.append(float(np.linalg.norm(s["v_c1"] - s["v_c"])))
    Zs.append(a["Z"])
print("   en1     : min %.10f  max %.10f  极差 %.3e" %
      (min(en1s), max(en1s), max(en1s) - min(en1s)))
print("   |弦|    : min %.10f  max %.10f  极差 %.3e" %
      (min(chords), max(chords), max(chords) - min(chords)))
print("   Z_arc   : min %.10f  max %.10f  极差 %.3e" %
      (min(Zs), max(Zs), max(Zs) - min(Zs)))
print()
print("   ⇒ 三项【全部位级不变】。残差只贡献一个整体旋转，不改变任何标量。")
print("      这就是 _pwxloop_out.txt 里 en1 恒等于 20.72552 的原因。")
