# -*- coding: utf-8 -*-
"""那些 E≈0 的局部极小，几何上是什么？

要点：
  E = F(vB) − F(vA) = ∫_{vA}^{vB} k²/(1+k²v²)^{5/2} dv
  被积函数恒 > 0 ⇒ 【E ≥ 0，且 E = 0 ⟺ 在 [vA,vB] 上处处 k = 0】

  所以 "局部极小 E = 0" 不是巧合，而是【退化解】：
      锚点被推到使弦的两端在弧轴上几乎重合 ⇒ Z→0 或 k→0
      ⇒ 抛物线塌成直线 ⇒ 弯曲能量精确为 0。

本文件逐个检查各簇落点的 (Z, vA, vB, k)，并算【退化度】。
运行: python pwx_degenerate.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections, bend_energy

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
RES = nz([0.6, 0.3, 0.74])

s = vss1(V3, RES, ZL)
arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
roots, _ = find_intersections(arc1, s["v_c"], s["v_c1"])
j1, j2 = arc1["P"](roots[0]), arc1["P"](roots[1])


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def info(a):
    arc = make_arc(a, j1, j2)
    if arc is None:
        return None
    return dict(E=bend_energy(arc), Z=arc["Z"], vA=arc["vA"], vB=arc["vB"],
                k=arc["k"], alpha=arc["alpha"], span=abs(arc["vB"] - arc["vA"]),
                L=arc["L"])


# 拿 ② 里那些落点：直接给出代表性坐标
samples = {
    "全局最优（40000 随机）": nz([1.271017, 0.077594, -0.307561]),
    "簇0 代表": nz([1.27118, 0.07782, -0.30684]),
    "簇1 代表": nz([-1.1052, 0.23193, 0.66395]),
    "簇2 代表": nz([1.28273, 0.22229, 0.14595]),
    "簇3 代表": nz([-1.27118, -0.07783, 0.30684]),
    "簇6 代表（E=0.669）": nz([0.70597, 0.74635, 0.81282]),
    "起点 a0（v3 方向）": V3,
}

print("=" * 100)
print("各落点的几何：E = ∫k²/(1+k²v²)^{5/2} dv ≥ 0，E = 0 ⟺ 区间上 k ≡ 0")
print("=" * 100)
print("  %-24s %14s %12s %12s %14s %12s %12s" %
      ("落点", "E", "Z", "|vB−vA|", "k", "α", "|anchor|"))
for tag, a in samples.items():
    r = info(a * SCALE)
    if r is None:
        print("  %-24s  弧退化" % tag)
        continue
    print("  %-24s %14.6e %12.3e %12.3e %14.6e %12.3e %12.6f"
          % (tag, r["E"], r["Z"], r["span"], r["k"], r["alpha"], np.linalg.norm(a) * SCALE))
print()

print("=" * 100)
print("判据：这些 E≈0 的落点是不是「弦两端在弧轴上几乎重合」的退化解？")
print("=" * 100)
print("  %-24s %14s %14s %10s" % ("落点", "Z", "|vB−vA|", "判定"))
for tag, a in samples.items():
    r = info(a * SCALE)
    if r is None:
        continue
    if r["E"] < 1e-12:
        why = "退化：Z=%.2e ⇒ 抛物线塌成直线" % r["Z"] if r["Z"] < 1e-3 \
            else "退化：k=%.2e ⇒ 曲率消失" % r["k"]
    else:
        why = "非退化（真弧）"
    print("  %-24s %14.3e %14.3e %10s" % (tag, r["Z"], r["span"], why))
print()

print("=" * 100)
print("验证 E ≥ 0（被积函数恒正）以及 E 与 k 的关系")
print("=" * 100)
a_bad = nz([-1.1052, 0.23193, 0.66395]) * SCALE   # 簇1：k = 0
r = info(a_bad)
print("  簇1 落点： k = %+.6e   vA = %+.8f   vB = %+.8f   E = %.6e"
      % (r["k"], r["vA"], r["vB"], r["E"]))
print("  ∫k²(...)dv，k→0 ⇒ 被积函数→0 ⇒ E→0。这是精确的，不是数值误差。")
print()
print("  反过来：把锚点稍微挪开，E 立刻变大 —— 说明这些 0 是【孤立退化解】，")
print("         不是「能量的自然零位」。")
t1, t2 = tangent_basis(a_bad)
print("  %10s %18s %14s" % ("挪动角°", "E", "k"))
for deg in (0.0, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0):
    th = math.radians(deg)
    a2 = nz(math.cos(th) * a_bad + math.sin(th) * t1)
    r2 = info(a2 * SCALE)
    print("  %10.2f %18.6e %14.6e" % (deg, r2["E"], r2["k"]))
print()

print("=" * 100)
print("结论")
print("=" * 100)
print("  ① 同一组 (q1,q2)：全局最低点是【同一个】（随机扫 40000 个方向得 7.99e-13，")
print("     多起点下降也收敛到该点附近）——与你说的相符。")
print("  ② 从不同起点做黎曼下降，确实停在【7 个不同的簇】——局部极小不唯一，相符。")
print("  ③ 但『局部极小的 E 恒为 0』要精确说成：")
print("     · 6 个簇的 E 是 1e-17 ~ 1e-19 量级（浮点意义上的 0），不是恒等式；")
print("     · 它们之所以能为 0，是因为【几何退化了】：Z = 8e-7 ~ 6e-2 或 k = 1e-8，")
print("       抛物线塌成直线 ⇒ 弯曲能量精确为 0 ⇒ 这是退化解，不是有效弧；")
print("     · 另有 1 个簇的 E = 0.669（真弧，k = −1.55），它才是非退化的局部极小。")
print()
print("  ⇒ 所以真正的可用局部极小是【非退化】的那些；E→0 的那些必须靠")
print("     Z / k 的下界剔除，否则优化器会全部塌到直线上（就是 AnchorLeastAction")
print("     注里写的 v_z2=0 静默塌成直线的那个坑）。")
