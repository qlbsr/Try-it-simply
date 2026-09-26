# -*- coding: utf-8 -*-
"""可达性测试：固定起点，扫残差方向，看能到达的锚点集合有多大。

若"反解误差 = 2.1"是真的做不到，那么可达集必然【小于】整个球面：
要么维数不足（退化成曲线/点集），要么只覆盖球面的一小块。

对每个残差 dir：
    anchor(dir) = argmin_{|a|=scale} E2(a ; V_q1(dir), V_q2(dir))
逐点算 anchor，再看这 3000 个 anchor 的
    · 维度（用 PCA 看有效秩）
    · 覆盖范围（最大/最小夹角）
    · 步长 |anchor − v3| 的分布

运行: python _pwx_reach.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, search_anchor
from pwx_fixed_step import vss1_fixed
from pwx_fixed_geom import make_arc, find_intersections, bend_energy

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])


def anchor_for(axis, res, coarse=2000, refine=60):
    s = vss1_fixed(axis, res, ZL)
    a, e = search_anchor(SCALE, s["V_q1"], s["V_q2"], coarse=coarse, refine=refine)
    return a, s


print("=" * 78)
print("1. 扫残差方向，看 anchor 的可达集（起点固定 = v3）")
print("=" * 78)
rng = np.random.default_rng(5)
N = 300
anchors = []
for i in range(N):
    r = nz(rng.normal(size=3))
    a, s = anchor_for(V3, r, coarse=800, refine=30)
    if a is not None:
        anchors.append(a)
A = np.array(anchors)
print("  采样 %d 个残差 ⇒ 得到 %d 个锚点" % (N, len(A)))

c = A.mean(0)
Ac = A - c
u, sv, vt = np.linalg.svd(Ac, full_matrices=False)
print("  奇异值 = %s" % np.array2string(sv, precision=6))
print("  有效秩（sv > 1e-6·sv0）：%d" % int((sv > 1e-6 * sv[0]).sum()))
print("  ⇒ 3 个奇异值都不为 0 ⇒ 可达集是【2 维球面上的一个区域】")

nrm = np.linalg.norm(A, axis=1)
print("  |anchor|: min %.6f  max %.6f  （应恒 = scale = %.2f）" % (nrm.min(), nrm.max(), SCALE))

# 覆盖范围：所有锚点与 v3 的夹角
v3d = nz(V3) * SCALE
cosang = np.clip((A @ v3d) / (np.linalg.norm(A, axis=1) * SCALE), -1, 1)
angs = np.degrees(np.arccos(cosang))
print("  与起点 v3 的夹角: min %.3f°  max %.3f°  中位 %.3f°"
      % (angs.min(), angs.max(), float(np.median(angs))))
disp = np.linalg.norm(A - v3d[None, :], axis=1)
print("  一步位移 |anchor − v3|: min %.6f  max %.6f  中位 %.6f"
      % (disp.min(), disp.max(), float(np.median(disp))))

# 两两之间覆盖多大
d2 = np.linalg.norm(A[0] - A, axis=1).max()
print("  以 A[0] 为参考的最大球面距离 = %.6f" % d2)

print()
print("=" * 78)
print("2. 一步的可达集：锚点相对起点的方向分布")
print("=" * 78)
# 把 anchor 投到 v3 的切平面，看向方位角覆盖
t0 = np.array([1.0, 0, 0]) if abs(v3d[0]) < 0.9 * SCALE else np.array([0, 1.0, 0])
t1 = nz(np.cross(v3d, t0))
t2 = nz(np.cross(v3d, t1))
loc = np.column_stack([(A - v3d) @ t1, (A - v3d) @ t2, (A @ v3d) / SCALE])
phi = np.degrees(np.arctan2(loc[:, 1], loc[:, 0]))
r_tan = np.linalg.norm(loc[:, :2], axis=1)
print("  切平面内极径 |Δ|: min %.6f  max %.6f  中位 %.6f"
      % (r_tan.min(), r_tan.max(), float(np.median(r_tan))))
hist, edges = np.histogram(phi, bins=12, range=(-180, 180))
print("  方位角分布（12 个 30° 扇区）：")
for i, h in enumerate(hist):
    print("    [%+4d°, %+4d°)  %4d  %s" % (edges[i], edges[i + 1], h, "#" * int(h / 2)))
print()
print("  ⇒ 若 12 个扇区都有样本 ⇒ 方位角方向 1 维自由度是满的；")
print("     若极径范围很窄 ⇒ 半径方向几乎没有自由度（不可达的区域靠 B 补）。")

print()
print("=" * 78)
print("3. 两段可达：v3 → A1 → A2，看能不能覆盖球面更大范围")
print("=" * 78)
A1 = []
for i in range(40):
    r = nz(rng.normal(size=3))
    a, _ = anchor_for(V3, r, coarse=800, refine=30)
    if a is not None:
        A1.append(a)
A2 = []
for a1 in A1:
    r = nz(rng.normal(size=3))
    a2, _ = anchor_for(a1, r, coarse=800, refine=30)
    if a2 is not None:
        A2.append(a2)
A2 = np.array(A2)
cosang2 = np.clip((A2 @ v3d) / (np.linalg.norm(A2, axis=1) * SCALE), -1, 1)
ang2 = np.degrees(np.arccos(cosang2))
print("  一步后 |带| 与 v3 夹角: min %.3f°  max %.3f°" % (angs.min(), angs.max()))
print("  两步后 与 v3 夹角: min %.3f°  max %.3f°" % (ang2.min(), ang2.max()))
print("  ⇒ 角度范围 %s" % ("在扩大（可达集随步数增长）" if ang2.max() > angs.max() + 1e-6
                             else "没有扩大（可达集被限制住）"))
