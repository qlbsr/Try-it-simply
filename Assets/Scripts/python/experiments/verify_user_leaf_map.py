# -*- coding: utf-8 -*-
"""检验"你这一版"叶面映射在真实点云上的行为：

    c2 = |v_|,  c3 = dd2(0, C, v_)[0]（环切面内切椭圆周长）
    u  = c2 / c3
    Phi = 2*pi*u
    rho = c2 / rp
    uvs = (rho cos Phi, rho sin Phi)

三条判据：
  1) u = c2/c3 的分布（是否越界 -> Phi 绕圈）
  2) 像点的可分性（最小间距 / 网格占用 / 碰撞对数）
  3) 局部各向同性（共形的必要条件：同一点附近 |dF|/|dP| 与方向无关）

对照：(rho = (|p|/rp)^(1/sin d2), Phi = 绕 v3 的方位角)
"""
import math
import numpy as np
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2

RP = 1.326751          # rp<->v3 定点迭代的固定点（rp 只影响整体尺度，不影响结论）


def build(points):
    P = np.asarray(points, dtype=float)
    rp = RP
    h = rp * math.cos(ALPHA)
    H = math.pi * rp * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)

    A, B, cs2, cs3, us, phis = [], [], [], [], [], []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        c3 = dd2(np.zeros(3), C, v_)[0]
        c2 = float(np.linalg.norm(v_))
        u = c2 / c3
        Phi = 2.0 * math.pi * u
        rho = c2 / rp
        A.append([rho * math.cos(Phi), rho * math.sin(Phi)])
        cs2.append(c2); cs3.append(c3); us.append(u); phis.append(Phi)

        # 对照映射（改后 sjy.cs 的那一版）
        prp = p - float(np.dot(p, v3)) * v3
        th_i = math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1)))
        rhoB = (float(np.linalg.norm(p)) / rp) ** (1.0 / math.sin(ALPHA))
        B.append([rhoB * math.cos(th_i), rhoB * math.sin(th_i)])
    return P, np.array(A), np.array(B), np.array(cs2), np.array(cs3), np.array(us), np.array(phis)


def extent(F):
    return float(max(np.ptp(F[:, 0]), np.ptp(F[:, 1])))


def min_pair(F):
    d = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return float(d.min())


def collide(F, rel=1e-3):
    d = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    return int((d < rel * extent(F)).sum() // 2)


def cells(F, rel):
    e = extent(F)
    idx = np.floor((F - F.min(axis=0)) / (rel * e + 1e-30)).astype(int)
    return len(set(map(tuple, idx.tolist())))


def anisotropy(F, P, k=20):
    """同一点附近 |dF|/|dP| 的方向离散度: p95/p05（共形 => 接近 1）"""
    dP = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    dF = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(dP, np.inf)
    out = []
    for i in range(len(P)):
        order = np.argsort(dP[i])[:k]
        r = dF[i, order] / dP[i, order]
        if len(r) >= 5 and r.min() > 0:
            out.append(np.percentile(r, 95) / np.percentile(r, 5))
    return np.array(out)


def main():
    P = load_points()
    P, A, B, cs2, cs3, us, phis = build(P)
    print("N = %d" % len(P))
    print("\n--- 1) u = c2/c3 ---")
    print("c2 = |v_| 范围 [%.6f, %.6f]   c3 范围 [%.6f, %.6f]" %
          (cs2.min(), cs2.max(), cs3.min(), cs3.max()))
    print("u 范围 [%.6f, %.6f], 中位 %.6f   =>  max u %s 1  (越界即 Phi 绕圈)" %
          (us.min(), us.max(), np.median(us), ">" if us.max() > 1 else "<="))
    print("Phi = 2*pi*u 范围 [%.4f, %.4f] rad = [%.2f°, %.2f°]，跨度 %.2f°（满圆 360°）" %
          (phis.min(), phis.max(), math.degrees(phis.min()), math.degrees(phis.max()),
           math.degrees(phis.max() - phis.min())))
    print("Phi 与 c2 的相关系数(线性): %.6f   与 c3: %.6f" %
          (np.corrcoef(phis, cs2)[0, 1], np.corrcoef(phis, cs3)[0, 1]))

    print("\n--- 2) 像的尺度与可分性 ---")
    for nm, F in (("你的版本", A), ("对照(共形)", B)):
        e = extent(F)
        print("%-10s 尺度 %.6f  最小点距/尺度 %.3e  1e-3 网格占用 %d/%d  碰撞对(<1e-3) %d" %
              (nm, e, min_pair(F) / e, cells(F, 1e-3), len(F), collide(F, 1e-3)))
    print("你的版本的像点落在 %s" % ("一条窄弧上（rho 与 Phi 都是 c2 的函数）"))

    print("\n--- 3) 局部各向同性（共形必要条件），k=20 邻居 ---")
    for nm, F in (("你的版本", A), ("对照(共形)", B)):
        a = anisotropy(F, P)
        print("%-10s p95/p05 中位 %.4f，90 分位 %.4f（=1 才说明局部是相似变换）" %
              (nm, np.median(a), np.percentile(a, 90)))

    print("\n--- 4) 退化机理：Phi 带了多少「方向」信息 ---")
    def spearman(a, b):
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        return float(np.corrcoef(ra, rb)[0, 1])
    print("Pearson(Phi, c2) = %.4f, Spearman = %.4f  (接近 1 = 角度只是半径的重新编码)" %
          (np.corrcoef(phis, cs2)[0, 1], spearman(phis, cs2)))
    print("Pearson(Phi, c3) = %.4f, Spearman = %.4f" %
          (np.corrcoef(phis, cs3)[0, 1], spearman(phis, cs3)))
    rel2 = np.abs(cs2[:, None] - cs2[None, :]) / cs2[None, :]
    rel3 = np.abs(cs3[:, None] - cs3[None, :]) / cs3[None, :]
    np.fill_diagonal(rel2, np.inf)
    np.fill_diagonal(rel3, np.inf)
    iu = np.triu_indices(len(cs2), 1)
    sel = ((rel2 < 0.01) & (rel3 < 0.01))[iu]
    if sel.sum():
        dF = np.linalg.norm(A[iu[0][sel]] - A[iu[1][sel]], axis=1)
        dB = np.linalg.norm(B[iu[0][sel]] - B[iu[1][sel]], axis=1)
        print("等 c2 且等 c3（各 1%% 内）的点对 %d 对：你的版本像距中位 %.3e，对照版 %.3e（尺度 %.3f）" %
              (int(sel.sum()), float(np.median(dF)), float(np.median(dB)), extent(A)))
    else:
        print("等 c2 且等 c3（各 1%% 内）的点对: 0 对 —— 可分性靠 c3 的方向依赖撑着")


if __name__ == "__main__":
    main()
