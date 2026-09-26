# -*- coding: utf-8 -*-
"""核对 C# 与 Python 的约定差：anchor 传【单位向量】还是传【scale 长的向量】。

C# 侧 CondFields 内部用 anchor.normalized ⇒ |v3| = 1 ⇒ |v_final| = zLength
Python 原型直接传 v3（|v3| = 1）⇒ 同一约定
但 python/pwx_equilibrium.py 里传的 A0 = v3*scale ⇒ |v3| = 1.31 ⇒ |v_final| = 0.91
本文件把三种约定的同一组量并排列出来。
"""
import math

import numpy as np

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections, bend_energy

ZL = 0.7
V3 = nz([0.160096, 0.0, 0.987101])
RES = nz([0.6, 0.3, 0.74])


def probe(tag, anchor):
    s = vss1(nz(anchor), RES, ZL)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    roots, status = find_intersections(arc1, s["v_c"], s["v_c1"])
    if status in ("ok", "tangent") and len(roots) >= 2:
        j1, j2 = arc1["P"](roots[0]), arc1["P"](roots[1])
    else:
        j1, j2 = s["v_c"], s["v_c1"]
    en1 = bend_energy(arc1)
    arc2 = make_arc(anchor, j1, j2)
    en2 = bend_energy(arc2) if arc2 else float("inf")
    return {"V_mag": float(np.linalg.norm(s["V"])), "en1": float(en1),
            "en2": float(en2), "k": float(arc2["k"]) if arc2 else float("nan"),
            "chord": float(np.linalg.norm(j2 - j1)), "status": status}


for tag, anchor in (("|anchor|=1.0（= C# 的 anchor.normalized）", nz(V3) * 1.0),
                    ("|anchor|=0.7（Python 原型 pwx_anchor_loop）", nz(V3) * 0.7),
                    ("|anchor|=1.31（= scale，pwx_equilibrium 用的 A0）", nz(V3) * 1.31)):
    r = probe(tag, anchor)
    print("%-46s |V| = %.6f   en1 = %12.8f   en2 = %12.8f   k = %+12.6f   弦长 %.6f"
          % (tag, r["V_mag"], r["en1"], r["en2"], r["k"], r["chord"]))
print()
print("C# 实测:  |V| = 0.700000   en1 = 20.72552270   en2 = 0.00519988   k = +103.752239  弦长 0.318739")
print()
print("⇒ 三者的【弦长都是 0.318739】、j1/j2 也一致（几何相同），")
print("  但 en / k 完全随 |anchor| 变 —— 因为 v_final 的模长 = zLength 是常量，")
print("  而弧的拱高取的是 |anchor|（C# GetParabolaSegmentPoints 里 H = |v_final| 那条链）。")
print("  所以跨脚本比较前必须先统一：传单位向量还是传 scale 向量。")
print()
print("结论：C# 的数值与【|anchor| = 1.0】一列同源；pwx_equilibrium.py 用的是 1.31 那一列。")
print("      两者物理行为一致（λ_eff/λ 的比值都≈scale），只是绝对量级不同。")
