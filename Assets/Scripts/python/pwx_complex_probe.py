# -*- coding: utf-8 -*-
"""追问：make_arc 返回 None 是【结构散架】还是【取值域问题】？复数能否救？

make_arc 有 4 个 return None 出口，逐个查它们此刻到底触发了哪一条：
  G1  na < EPS               锚点模长→0 ⇒ 轴方向 e1 未定义（不可归一化）
  G2  ne < EPS               perp→0     ⇒ d ∥ e1 ⇒ 二维平面退化，e2 未定义
  G3  Z  < EPS               vA≈vB     ⇒ 弦在横轴上投影为一点
  G4  |det| < 1e-15          det=vA·vB·(vA−vB) ⇒ 解 (α,β) 的 2×2 线性系统奇异

并对每条判：把 ℝ 换成 ℂ 有没有意义。
运行: python pwx_complex_probe.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections

ZL = 0.7
SCALE = 1.31
EPS = 1e-12
V3 = nz([0.160096, 0.0, 0.987101])

s = vss1(V3, nz([0.6, 0.3, 0.74]), ZL)
arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
roots, _ = find_intersections(arc1, s["v_c"], s["v_c1"])
q1, q2 = arc1["P"](roots[0]), arc1["P"](roots[1])
d = q2 - q1
d_hat = nz(d)
print("弦 q1 = %s" % np.array2string(q1, precision=6))
print("   q2 = %s   |d| = %.8f   d̂ = %s"
      % (np.array2string(q2, precision=6), np.linalg.norm(d),
         np.array2string(d_hat, precision=6)))
print()


def probe(anchor, label):
    """手工复算 make_arc 的每一步，指出触发哪个出口"""
    a = np.asarray(anchor, dtype=float)
    na = float(np.linalg.norm(a))
    row = dict(label=label, na=na, ne=None, Z=None, det=None, gate=None)
    if na < EPS:
        row["gate"] = "G1  na<EPS（轴未定义）"
        return row
    e1 = a / na
    dd = q2 - q1
    perp = dd - float(np.dot(dd, e1)) * e1
    ne = float(np.linalg.norm(perp))
    row["ne"] = ne
    if ne < EPS:
        row["gate"] = "G2  ne<EPS（d ∥ e1，平面退化）"
        return row
    e2 = perp / ne
    vA = float(np.dot(q1, e2))
    vB = float(np.dot(q2, e2))
    Z = 0.5 * abs(vB - vA)
    row["Z"] = Z
    if Z < EPS:
        row["gate"] = "G3  Z<EPS（vA≈vB）"
        return row
    det = vA * vA * vB - vB * vB * vA
    row["det"] = det
    # 2x2 系统： α·vA² + β·vA = cA−γ ;  α·vB² + β·vB = cB−γ
    cA = float(np.dot(q1, e1))
    cB = float(np.dot(q2, e1))
    gamma = na
    row["rhs1"] = cA - gamma
    row["rhs2"] = cB - gamma
    row["vA"], row["vB"] = vA, vB
    if abs(det) < 1e-15:
        row["gate"] = "G4  |det|<1e-15（系统奇异）"
        return row
    row["gate"] = "（通过）"
    return row


print("=" * 100)
print("沿着 ±d̂ 逼近，看触发的是哪一条")
print("=" * 100)
print("  %-26s %14s %14s %14s %14s" % ("锚点", "ne=|perp|", "Z", "det", "触发"))
for eps_deg in (30.0, 10.0, 3.0, 1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.001, 0.0):
    th = math.radians(eps_deg)
    perp_dir = nz(np.cross(d_hat, nz(0.5 * (q1 + q2))))
    a = nz(math.cos(th) * d_hat + math.sin(th) * perp_dir)
    r = probe(a * SCALE, "∠d̂=%g°" % eps_deg)
    print("  %-26s %14.3e %14.3e %14.3e %14s"
          % (r["label"], r["ne"] if r["ne"] is not None else float("nan"),
             r["Z"] if r["Z"] is not None else float("nan"),
             r["det"] if r["det"] is not None else float("nan"),
             r["gate"]))
print()

print("=" * 100)
print("逐个出口的性质判定：ℝ → ℂ 有没有意义")
print("=" * 100)

# G1：锚点模长 → 0
print("G1  锚点模长 na → 0")
r = probe(np.zeros(3), "a=0")
print("    实测：%s" % r["gate"])
print("    ⇒ e1 = a/|a| 是 0/0：**轴方向本身不存在**。")
print("      这不是取值域问题，是【几何对象缺失】——没有任何 ℂ 解可补。")
print()

# G2：d ∥ e1
print("G2  perp = d − (d·e1)e1 → 0，即 d ∥ e1（锚点轴与弦共线）")
r = probe(d_hat * SCALE, "a ∥ d̂")
print("    实测：%s" % r["gate"])
print("    手工核对：此时 |perp| = %.3e" % r["ne"])
print("    ⇒ 弦【整体沿轴】，横向展布为 0；e2 = perp/|perp| 是 0/0。")
print("      但注意：这时弦两端 q1/q2 在 e1 上的投影【不同】(纯轴向弦)，")
print("      所以抛物线其实存在（就是沿轴的退化抛物线），缺的只是【横向基 e2】。")
print("      ⇒ 这是【可补的】：e2 换成任意与 e1 垂直的单位向量都能解析地延拓。")
print("        复数在这里【不需要】，需要的是『任选一个垂直方向』这个规范。")
print()

# G3：vA ≈ vB
print("G3  Z = ½|vB − vA| → 0，即弦两端在 e2 上投影重合")
print("    ⇒ 弦垂直于 e2 ⇒ 弦沿 e1 ⇒ 与 G2 是同一件事的两面。")
print("      实测：只要 ne ≥ EPS，Z 就不可能是 0（Z = ½·ne）。")
print("      ⇒ **G3 永远不会在 G2 之前触发**（代码顺序上 G2 先拦）。")
print("        这条守卫是冗余的，不构成独立机制。")
print()

# G4：det = 0
print("G4  det = vA·vB·(vA−vB) → 0")
print("    这是解 (α,β) 的 2×2 系统：")
print("        α·vA² + β·vA = r1")
print("        α·vB² + β·vB = r2")
print("    矩阵 M = [[vA², vA], [vB², vB]]，det(M) = vA·vB·(vA−vB)  ← 正是 det")
print("    ⇒ 三个子情形：")
print("        (i)  vA = vB  : 两式完全重复（端点同在 e2 的同一侧同一点）")
print("             ⇒ 只要 q1≠q2 则 |q1−q2| = |vA−vB| = 0 矛盾 ⇒ 实际不会发生")
print("        (ii) vA = 0   : 第一式变成 0 = r1，是【可满足的约束】；")
print("             第二式 α·vB² + β·vB = r2 只给 1 个方程、2 个未知 ⇒ 欠定")
print("        (iii)vB = 0   : 对称地欠定")
print("    ⇒ 所以 G4 是【欠定】(rank 1)，不是【矛盾】(rank 2)，")
print("      即 1 参数解族。ℝ 和 ℂ 都是欠定的——换到复数【同样】不会变成唯一。")
print()

print("=" * 100)
print("结论")
print("=" * 100)
print("  G1（|a|→0）      → 结构上彻底散架（轴不存在）。ℂ 也救不了。")
print("  G2（d ∥ e1）     → 不是散架，是【横向基 e2 未定义】。")
print("                     可用『任取垂直方向』解析延拓；不需要复数。")
print("  G3（Z→0）        → 与 G2 等价（Z = ½|perp|），是冗余守卫。")
print("  G4（det→0）      → 【欠定】(rank 1)，不是矛盾。")
print("                     复数给的是『多一个解』，但这里缺的是【一个方程】；")
print("                     换 ℂ 只会把 1 参数实解族变成 1 参数复解族，仍不唯一。")
print()
print("  ⇒ 所以【不能】用复数让它『全有解』。真正缺的是：")
print("     ① G2/G3：一个【横向方向规范】（任选 ⟂ e1 的方向），")
print("     ② G4  ：一个【额外约束】来定那 1 个自由度")
print("             （几何上最自然的是：让弧的对称轴取弦中点方向，")
print("              即要求 â·e2 = 0 —— 这正是三点定弧里那句 anchor·e2 ≈ 0）。")
print()
print("  而复数真正【有用】的地方是另外一个问题：")
print("     FindIntersections 里 disc < 0（弦与弧在实平面上不相交）——")
print("     那里是【判别式为负】，复数确实能给出两共轭根，")
print("     对应『弧与弦在复化平面上相交』，可解析延拓。")
