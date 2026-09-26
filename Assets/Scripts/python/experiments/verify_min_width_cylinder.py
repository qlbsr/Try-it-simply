# -*- coding: utf-8 -*-
"""AH: 正确形式化的联合目标 —— min_{v, C} max_i dist(p_i, line{C,v})  (最小宽度柱面)

向量化实现, 粗扫 + 精修。
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2 = 44.7135272767
SIN_A = math.sin(math.radians(D2))
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"


def load_points(path=PTS):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def pick(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return pick(o[k])
            return [[o["x"], o["y"], o["z"]]]
        return o
    return np.array(pick(raw), dtype=float).reshape(-1, 3)


def soft_max(x, beta):
    mx = np.max(x)
    return float(mx + np.log(np.sum(np.exp(beta * (x - mx)))) / beta)


def maxperp(P, v, C):
    A = P - C
    return float(np.linalg.norm(A - np.outer(A @ v, v), axis=1).max())


def refine_C(P, v, C0, iters=200):
    """对固定 v, 用坐标下降精修 C⊥"""
    C = C0.copy()
    step = 0.5
    cur = maxperp(P, v, C)
    for _ in range(iters):
        improved = False
        for k in range(3):
            for s in (step, -step):
                Cn = C.copy()
                Cn[k] += s
                rn = maxperp(P, v, Cn)
                if rn < cur:
                    C, cur, improved = Cn, rn, True
        if not improved:
            step *= 0.5
            if step < 1e-9:
                break
    return C, cur


def main():
    P = load_points()
    print("=" * 96)
    print("AH1  C 沿 v 的分量是【规范自由度】, 垂直分量才是真自由度")
    print("=" * 96)
    v3 = np.array([0.160096347460, 0.0, 0.987101392730])
    print("  %-30s %20s" % ("C 的变化", "max dist"))
    for c in [0.0, -1.0, 5.0, 100.0]:
        print("  %-30s %20.12f" % ("C = %+.2f * v3 (沿轴)" % c, maxperp(P, v3, c * v3)))
    e1 = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    e1 = e1 / np.linalg.norm(e1)
    for t in [0.0, 0.1, -0.1, 0.3, -0.3]:
        print("  %-30s %20.12f" % ("C = %+.2f * e1 (垂直轴)" % t, maxperp(P, v3, t * e1)))
    print()
    print("  => 沿轴平移: 完全无变化。垂直平移: 有变化。")
    print("     P3 的准确表述应是【在垂直于 v3 的方向上找 C】, 不是沿轴平移。")
    print("     你原来的 C = (centroid·v3)·v3 是纯沿轴分量 => 所以上一轮只动了 0.37%。")

    print()
    print("=" * 96)
    print("AH2  4 自由度最优 (v 的 2 角 + C⊥ 的 3 维, 粗扫+精修)")
    print("=" * 96)
    best = None
    for th in np.arange(0, 180, 5.0):
        for ph in np.arange(0, 360, 10.0):
            t, p_ = math.radians(th), math.radians(ph)
            v = np.array([math.sin(t) * math.cos(p_), math.sin(t) * math.sin(p_), math.cos(t)])
            A = P - np.outer(P @ v, v)
            C0 = A.mean(axis=0)
            C, r = refine_C(P, v, C0, iters=60)
            if best is None or r < best[0]:
                best = (r, th, ph, C.copy(), v.copy())
    r0, th0, ph0, C0_, v0 = best
    print("  粗扫最优: max dist = %.12f  (θ=%.1f°, φ=%.1f°)" % (r0, th0, ph0))
    # 精修
    print("  精修:")
    best = (r0, th0, ph0, C0_, v0)
    for th in np.arange(th0 - 6, th0 + 6.01, 0.5):
        for ph in np.arange(ph0 - 12, ph0 + 12.01, 1.0):
            if not (0 <= th <= 180):
                continue
            t, p_ = math.radians(th), math.radians(ph)
            v = np.array([math.sin(t) * math.cos(p_), math.sin(t) * math.sin(p_), math.cos(t)])
            A = P - np.outer(P @ v, v)
            C, r = refine_C(P, v, A.mean(axis=0), iters=80)
            if r < best[0]:
                best = (r, th, ph, C.copy(), v.copy())
    r, th, ph, C, v = best
    print("  最终: max dist = %.12f" % r)
    print("        v = [%+.9f, %+.9f, %+.9f]  (θ=%.4f°, φ=%.4f°)" % (v[0], v[1], v[2], th, ph))
    print("        C = [%+.9f, %+.9f, %+.9f]" % tuple(C))
    print("        C⊥ = [%+.9f, %+.9f, %+.9f]  |C⊥| = %.9f"
          % (C[0] - (C @ v) * v[0], C[1] - (C @ v) * v[1], C[2] - (C @ v) * v[2],
             np.linalg.norm(C - (C @ v) * v)))
    print()
    ev, evec = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    v_pca = evec[:, np.argsort(ev)[::-1][0]]
    Cpca, rpca = refine_C(P, v_pca, (P - np.outer(P @ v_pca, v_pca)).mean(axis=0), iters=80)
    print("  对照 PCA 主轴 + 最优 C⊥: max dist = %.12f, v = [%+.6f, %+.6f, %+.6f]"
          % (rpca, v_pca[0], v_pca[1], v_pca[2]))

    print()
    print("=" * 96)
    print("AH3  y=0 约束下的最优, 与迭代收敛点对比")
    print("=" * 96)
    by0 = None
    for phd in np.arange(0, 180, 0.25):
        p_ = math.radians(phd)
        v2 = np.array([math.sin(p_), 0.0, math.cos(p_)])
        A = P - np.outer(P @ v2, v2)
        C2, rr = refine_C(P, v2, A.mean(axis=0), iters=100)
        if by0 is None or rr < by0[0]:
            by0 = (rr, phd, C2.copy(), v2.copy())
    ry, phy, Cy, vy = by0
    # 迭代收敛点
    vi = np.array([math.sin(math.radians(0.1322)), 0.0, math.cos(math.radians(0.1322))])
    Ai = P - np.outer(P @ vi, vi)
    Ci, ri = refine_C(P, vi, Ai.mean(axis=0), iters=100)
    print("  %-42s %18s" % ("方案", "max dist"))
    print("  %-42s %18.12f" % ("迭代收敛 φ=0.1322° + 最优 C⊥", ri))
    print("  %-42s %18.12f  (φ=%.2f°)" % ("y=0 约束下的最优", ry, phy))
    print("  %-42s %18.12f" % ("无约束 4 自由度最优", r))
    print()
    print("  迭代点相对 y=0 最优的差距 = %.4f%%" % (100 * (ri - ry) / ry))
    print("  迭代点相对全局最优的差距   = %.4f%%" % (100 * (ri - r) / r))
    print("  => v3 侧几乎无油水; 真正能压的是 C⊥ 和 d2。")
    print()
    print("  迭代收敛点的 C⊥ = [%+.9f, %+.9f, %+.9f], |C⊥| = %.6f"
          % (Ci[0], Ci[1], Ci[2], np.linalg.norm(Ci)))

    print()
    print("=" * 96)
    print("AH4  soft 化各组件 (用真 rho = 到直线距离)")
    print("=" * 96)
    rho = np.linalg.norm((P - Ci) - np.outer((P - Ci) @ vi, vi), axis=1)
    print("  %-34s %18s %18s" % ("量", "hard", "soft(beta=60)"))
    print("  %-34s %18.12f %18.12f" % ("rp = max / soft_max", rho.max(), soft_max(rho, 60)))
    print("  %-34s %18.6f %18.6f" % ("rp / rho_max", 1.0, soft_max(rho, 60) / rho.max()))
    print("  %-34s %18.12f %18.12f" % ("median rho", float(np.median(rho)), float(np.median(rho))))
    print("  %-34s %18.12f %18.12f" % ("std(log rho)", float(np.std(np.log(rho))), float(np.std(np.log(rho)))))
    Rs = (rho / soft_max(rho, 60)) ** (1 / SIN_A)
    print()
    print("  Rs 跨度 = (1/sin d2) * log10(rho_max/rho_min) = %.6f * %.6f = %.4f dex"
          % (1 / SIN_A, math.log10(rho.max() / rho.min()), math.log10(Rs.max() / Rs.min())))
    print("  => 与 rp 无关。改 d2 才能改跨度 (P2 方向正确)。")

    print()
    print("=" * 96)
    print("AH5  四个 NN 组件的对照表")
    print("=" * 96)
    rows = [
        ("hard max 求 rp", "soft_max(rho,beta)  恒 >= max, 可微",
         "nn_dn_sx.py:110 / :317", "覆盖由构造保证"),
        ("C 沿轴平移 (你原方案)", "gauge 自由度 -> 无影响, 删掉",
         "nn_dn_sx.py:103 cylinder_radius", "只留 C⊥"),
        ("C⊥ 求最小", "soft-chebyshev: min_C soft_max_i |perp_i - C|",
         "待实现 (原仓库无)", "P3 的真自由度"),
        ("v3 硬构造 (th2 单向)", "so(3) 指数映射 Axis + 隐式层",
         "nn_dn_sx.py:79 Axis / :152 AxisFromTh2", "y=0 约束保留"),
        ("d2 硬编码 45-180/(piN)", "可学习标量 log_D2, 进入 1/sin(d2)",
         "nn_dn_sx.py:263 (硬编码, 应改)", "P2 的权重"),
    ]
    print("  %-24s %-42s %-34s %s" % ("现状", "NN 组件", "位置", "备注"))
    for a, b, c, d in rows:
        print("  %-24s %-42s %-34s %s" % (a, b, c, d))
    print()
    print("  关键公式 (可微, 全部一次前向):")
    print("    rp    = soft_max_i( |(I - vv^T)(p_i - C)|, beta )")
    print("    L_min = (rp / s)^2                          <- nn_dn_sx.py:185")
    print("    L_dis = std(log(rho/rp)) / sin(d2)          <- nn_dn_sx.py:186-187")
    print("    L_cone= Sum a(rho - rho_k)^2 / Sum a        <- nn_dn_sx.py:188-191")
    print("    dL/dp_i = [自动微分]  <- 替代原来走不通的'硬 max 只有 argmax 有梯度'")


if __name__ == "__main__":
    main()
