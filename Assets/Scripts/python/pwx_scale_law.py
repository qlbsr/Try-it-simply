# -*- coding: utf-8 -*-
"""检查 23：整体相似变换（A0/Q1/Q2 同比缩放）下的标度律 —— scale 能不能自由改

用户的问题：Q1/Q2 也是输入，那整体改输入不就行了？
本脚本量：真实相似变换下，判据里的量各按什么幂律走。

  f=1 就是现状（SCALE=1.31、Q1/Q2 是那组硬编码值）。
"""
import math

import numpy as np

from pwx_fixed_geom import make_arc

Q1 = np.array([0.433826, 0.316259, 0.300386])
Q2 = np.array([0.124533, 0.297323, 0.375043])
DIR = [0.452831, 1.223553, 0.118157]


def nz(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def arc_at(f):
    sc = 1.31 * f
    A0 = nz(DIR) * sc
    q1, q2 = Q1 * f, Q2 * f
    n = np.cross(q1, q2)
    n = n / np.linalg.norm(n)
    ai = A0 - float(np.dot(A0, n)) * n
    A0p = ai / np.linalg.norm(ai) * float(np.linalg.norm(A0))
    return make_arc(A0p, q1, q2)


print("=" * 104)
print("检查 23：整体相似变换（A0/Q1/Q2 同比缩放 f）下的标度律")
print("=" * 104)
print("  f = 1 即现状：SCALE = 1.31，Q1/Q2 为那组硬编码绝对坐标")
print()
print("  %6s %13s %13s %15s %15s %15s %13s" %
      ("f", "|k|_code", "Z", "t_code=|k|Z", "2L/Z (注释定义)", "|2a|*Z", "KMin 余量"))
rows = []
for f in (0.5, 0.8, 1.0, 1.31, 2.0, 4.0):
    A = arc_at(f)
    al, Z = A["alpha"], A["Z"]
    k_code = 2.0 * Z * Z * al
    t_code = abs(k_code) * Z
    t_dimless = 2.0 * abs(al) * Z * Z / Z      # 2L/Z，L = |al|*Z^2
    t_true = abs(2.0 * al) * Z                 # k 取真曲率 2a 时的 |k|Z
    rows.append((f, abs(k_code), Z, t_code, t_dimless, t_true))
    print("  %6.2f %13.6f %13.6f %15.6e %15.6f %15.6f %13.4f"
          % (f, abs(k_code), Z, t_code, t_dimless, t_true, abs(k_code) / 2.0))

print()
print("  幂律拟合（对 f）：")
for nm, col in (("|k|_code", 1), ("Z", 2), ("t_code = |k|Z", 3),
                ("2L/Z（注释定义）", 4), ("|2a|Z（k 修对后）", 5)):
    fs = np.array([r[0] for r in rows])
    ys = np.array([r[col] for r in rows])
    p = np.polyfit(np.log(fs), np.log(ys), 1)[0]
    print("    %-22s ∝ f^%+.4f   %s" % (nm, p, "→ 尺度不变 ✓" if abs(p) < 1e-6 else "→ 随 scale 漂"))

print()
print("=" * 104)
print("结论")
print("=" * 104)
print("  1. 整体改输入（SCALE、Q1、Q2 同比缩放）是合法操作，代码不用改结构 —— 三个常量而已。")
print("  2. 但判据量随 scale 漂：")
print("       |k|_code ∝ f      ⇒ 形式 A 判据 |k| >= KMin   随 f 漂")
print("       t_code   ∝ f^2    ⇒ 形式 B 判据 t  >= Tmin   随 f^2 漂（更快）")
print("  3. 根因：代码用 k = 2Z^2*alpha，而 t 的定义该是 2L/Z（注释自己写的、无量纲）。")
print("     实测 2L/Z 与 |2a|Z 完全相等、且 ∝ f^0（尺度不变），")
print("     而 t_code = Z^2 * (2L/Z) ⇒ 多了一个 Z^2。")
print("  ⇒ 把 k 改成 2*alpha（= 真曲率）后，t = |k|Z 就真的无量纲、随 scale 不变。")
