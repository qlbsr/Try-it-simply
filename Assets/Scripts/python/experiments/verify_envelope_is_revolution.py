# -*- coding: utf-8 -*-
"""检验"穷尽旋转 => 点必在圆锥上"这一步。

几何事实（精确，不依赖数据）：绕轴旋转保持每个点的 (轴向坐标 z, 垂距 r) 不变。
所以旋转并集的径向包络 r_max(z) 与原点云【完全相同】，旋转多少次都不会把非锥变成锥。
包络永远只是【旋转体】；它是【锥】当且仅当剖线 r(z) ∝ z。

本脚本：(1) 数值确认旋转不变性；(2) 量出 points2 的剖线 r_max(z) 是否线性。
"""
import math
import numpy as np
from verify_sx_cone import load_points, pca_axis, rot_about

PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points2.json"
D2 = 44.7135272767


def main():
    X = load_points(PTS)
    v3 = pca_axis(X)
    jj = int(360 / D2)
    angles = [i * D2 for i in range(jj)]

    def coords(Q):
        z = Q @ v3
        r = np.linalg.norm(Q - np.outer(z, v3), axis=1)
        return z, r

    z0, r0 = coords(X)
    allz, allr = [z0], [r0]
    for a in angles[1:]:
        Q = np.array([rot_about(p, v3, a) for p in X])
        z, r = coords(Q)
        allz.append(z); allr.append(r)
    z = np.concatenate(allz); r = np.concatenate(allr)

    # (1) 旋转不变性：把并集按角度分组，比较每组的 (z, r) 与原点云
    print("--- 1) 绕轴旋转是否改变 (z, r) ---")
    for k, a in enumerate(angles):
        k0, k1 = k * len(X), (k + 1) * len(X)
        dz = np.abs(np.sort(z[k0:k1]) - np.sort(z0)).max()
        dr = np.abs(np.sort(r[k0:k1]) - np.sort(r0)).max()
        print("  旋转 %7.2f°: max|Δz| = %.3e, max|Δr| = %.3e" % (a, dz, dr))
    print("  => 完全不变；旋转不产生任何新的半径信息")

    # (2) 剖线 r_max(z) 是否 ∝ z
    print("\n--- 2) 旋转并集的剖线 r_max(z)（锥面要求 r/z = 常数）---")
    zmin, zmax = z.min(), z.max()
    edges = np.linspace(zmin, zmax, 9)
    rows = []
    for i in range(len(edges) - 1):
        m = (z >= edges[i]) & (z < edges[i + 1])
        if m.sum() < 3:
            continue
        rmax = r[m].max()
        zc = 0.5 * (edges[i] + edges[i + 1])
        rows.append((zc, rmax, rmax / abs(zc) if abs(zc) > 1e-9 else float("nan"), int(m.sum())))
    print("   z 中心      r_max       r_max/|z|      点数")
    for zc, rmax, ratio, n in rows:
        print("  %+8.4f   %8.4f    %8.4f      %4d" % (zc, rmax, ratio, n))
    ratios = np.array([x[2] for x in rows if np.isfinite(x[2])])
    if len(ratios):
        print("  r_max/|z| 的跨度: %.4f → %.4f（比 %.2f 倍）；锥面要求恒为常数 tan(a) = %.6f" %
              (ratios.min(), ratios.max(), ratios.max() / max(ratios.min(), 1e-12), math.tan(math.radians(D2))))
    print("\n  结论：并集是旋转体；只有当 r_max(z)/|z| 恒定时它才是锥 —— 旋转本身给不出这个性质")


if __name__ == "__main__":
    main()
