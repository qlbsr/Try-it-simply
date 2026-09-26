# -*- coding: utf-8 -*-
"""椭圆积分在这套几何里到底该出现在哪一步。

事实：任意锥（顶点 + 任意平面闭合母线）都是可展的。
    取母线在【单位球】上的像 gamma(φ) = X(t,φ)/|X(t,φ)|，并令 s = gamma 的弧长，
    则锥面度量 = dt² + t² ds²  =>  局部就是平面极坐标 (t, s)，
    "总展开角" L = ∮ ds（一圈的弧长），锥点总角 = L。
    共形坐标： R = t^(2π/L)，Φ = (2π/L)·s
    圆底锥: gamma 是小圆 => L = 2π·sin a => R = t^(1/sin a), Φ = 方位角
    椭圆底锥: gamma 是球面圆锥曲线 => L 是椭圆积分 => 指数 2π/L 是一个【常数】，不是逐点修正

本脚本：(1) 验证 L 在圆底情形等于 2π sin a；
        (2) 给出椭圆底情形的 L 与指数；
        (3) 在椭圆锥上直接测各向异性：正确指数 => 1，用圆底指数 => 偏离多少。
"""
import math
import numpy as np

D2 = 44.7135272767
A_C = math.sin(math.radians(D2))     # 圆底锥：半顶角 d2
H_C = math.cos(math.radians(D2))


def spherical_arc(A, B, h, n=40000):
    phi = np.linspace(0.0, 2 * math.pi, n + 1)
    G = np.stack([A * np.cos(phi), np.full_like(phi, h), B * np.sin(phi)], axis=1)
    G /= np.linalg.norm(G, axis=1, keepdims=True)
    d = np.linalg.norm(np.diff(G, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])
    return phi, s, float(s[-1])


def cone_point(t, phi, A, B, h):
    return np.array([t * A * math.cos(phi), t * h, t * B * math.sin(phi)])


def stretch(fun, t, phi, A, B, h):
    """6 个方向的 |dF|/|dP|，max/min（=1 才共形）"""
    arc = 1e-6
    dt = arc
    dphi = arc / max(1e-12, float(np.linalg.norm(
        np.array([-A * math.sin(phi), 0.0, B * math.cos(phi)]))))
    P0, F0 = cone_point(t, phi, A, B, h), fun(t, phi)
    rs = []
    for dtt, dpp in ((dt, 0), (-dt, 0), (0, dphi), (0, -dphi), (dt, dphi), (dt, -dphi)):
        P1 = cone_point(t + dtt, phi + dpp, A, B, h)
        F1 = fun(t + dtt, phi + dpp)
        dP = float(np.linalg.norm(P1 - P0))
        dF = float(np.linalg.norm(F1 - F0))
        if dP > 1e-15:
            rs.append(dF / dP)
    return max(rs) / min(rs)


def main():
    print("--- 1) 圆底锥：L 必须等于 2π·sin a ---")
    phi, s, L = spherical_arc(A_C, A_C, H_C)
    print("a = d2 = %.6f°, sin a = %.9f" % (D2, A_C))
    print("L(数值) = %.9f   2π·sin a = %.9f   rel diff %.3e" %
          (L, 2 * math.pi * A_C, abs(L - 2 * math.pi * A_C) / (2 * math.pi * A_C)))
    print("=> 指数 2π/L = %.9f   而 1/sin a = %.9f" % (2 * math.pi / L, 1 / A_C))
    print("   共形坐标: R = t^(1/sin a), Φ = 方位角（这里 s/(2π sin a) 就是方位角 φ）")

    print("\n--- 2) 椭圆底锥：横截面半轴比 b/a = sqrt(1-k²) ---")
    s_of_phi = {}
    print("%8s %14s %14s %14s %14s" % ("k", "L", "指数 2π/L", "1/sin d2", "指数比"))
    rows = []
    for k in (0.0, 0.3, 0.6, 0.9, 0.9777):
        A = A_C
        B = A_C * math.sqrt(max(0.0, 1 - k * k))
        ph, ss, Lk = spherical_arc(A, B, H_C)
        expo = 2 * math.pi / Lk
        s_of_phi[k] = (ph, ss, Lk, A, B)
        rows.append((k, Lk, expo))
        print("%8.4f %14.6f %14.6f %14.6f %14.6f" % (k, Lk, expo, 1 / A_C, expo * A_C))

    print("\n--- 3) 在椭圆锥上直接测各向异性（=1 才共形）---")
    print("    注意用 t 是错误的：本征坐标是【到顶点的斜距 tau = |X| = t·|Gamma(phi)|】，不是参数 t")
    for k in (0.0, 0.6, 0.9777):
        ph, ss, Lk, A, B = s_of_phi[k]
        expo = 2 * math.pi / Lk

        def s_interp(p):
            return float(np.interp(p % (2 * math.pi), ph, ss))

        def tau_of(t, p):
            return t * math.sqrt((A * math.cos(p)) ** 2 + H_C ** 2 + (B * math.sin(p)) ** 2)

        def good(t, p):
            tau = tau_of(t, p)
            return np.array([tau ** expo * math.cos(expo * s_interp(p)),
                             tau ** expo * math.sin(expo * s_interp(p))])

        def naive(t, p):
            tau = tau_of(t, p)
            return np.array([tau ** (1 / A_C) * math.cos(p), tau ** (1 / A_C) * math.sin(p)])

        def wrongvar(t, p):      # 用参数 t 而不是斜距 tau（常见错误）
            return np.array([t ** expo * math.cos(expo * s_interp(p)),
                             t ** expo * math.sin(expo * s_interp(p))])

        pts = [(t, p) for t in (0.4, 1.0, 1.6) for p in (0.5, 2.1, 4.4)]
        vg = float(np.median([stretch(good, t, p, A, B, H_C) for t, p in pts]))
        vn = float(np.median([stretch(naive, t, p, A, B, H_C) for t, p in pts]))
        vw = float(np.median([stretch(wrongvar, t, p, A, B, H_C) for t, p in pts]))
        print("  k = %.4f: 正确 (R=tau^(2π/L), Φ=(2π/L)s) -> %.6f | 圆底指数 1/sin d2 -> %.6f | 误用参数 t -> %.6f"
              % (k, vg, vn, vw))

    print("\n结论：椭圆积分在【椭圆底锥】里以【一个常数指数 2π/L】的身份出现；")
    print("      圆底双锥里 L = 2π sin d2，指数恰为 1/sin d2，椭圆积分不参与；")
    print("      任何【逐点】的 F(t,k)/(4K(k)) 都不是锥的角度坐标。")


if __name__ == "__main__":
    main()
