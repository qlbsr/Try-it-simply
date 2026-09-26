# -*- coding: utf-8 -*-
"""核对 sjy.cs 新标签通道 t / u(t) / argTau 是否自洽（Python 复刻 + 数值对照）。

复刻改后的 C#:
  dd2 返回 (C_ell, a, b, cx, cy, tPar, uArc, argTau)
  MapDoubleConeToLeaf: rp<->v3 定点迭代 -> rho = (|p|/rp)^(1/sin d2), phi = 绕 v3 的方位角
"""
import json
import math
import numpy as np
from scipy import special

D2 = 44.7135272767            # jh(1): e=N=200, d1=asin(e/(1+e^2)), d2=45-d1
ALPHA = math.radians(D2)
THETA2 = math.radians(17.975500)   # |Phase(pi/2 + 0.5096402 i)|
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


def th2(theta, Y):
    """C# th2: c1=(atan(Y/sin t), Y, (Y/sin t) cos t), c2 = (-atan, Y, -(Y/sin t) cos t)"""
    s, c = math.sin(theta), math.cos(theta)
    Yc = Y / s
    a = math.atan(Yc)
    return np.array([a, Y, Yc * c]), np.array([-a, Y, -Yc * c])


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def dd2(A, B, C):
    """Steiner 内切椭圆 + 新标签; 返回 (C_ell, a, b, cx, cy, t, u, argTau)"""
    n = np.cross(B - A, C - A); n /= np.linalg.norm(n)
    e1 = (C - A) / np.linalg.norm(C - A)
    e2 = np.cross(n, e1); e2 /= np.linalg.norm(e2)
    A2 = np.array([0.0, 0.0])
    B2 = np.array([np.dot(B - A, e1), np.dot(B - A, e2)])
    C2 = np.array([np.dot(C - A, e1), np.dot(C - A, e2)])
    cen = (A2 + B2 + C2) / 3.0
    d = np.array([A2 - cen, B2 - cen, C2 - cen])
    sxx = float(np.sum(d[:, 0] ** 2)); syy = float(np.sum(d[:, 1] ** 2))
    sxy = float(np.sum(d[:, 0] * d[:, 1]))
    tr, det = sxx + syy, sxx * syy - sxy * sxy
    disc = math.sqrt(max(0.0, tr * tr - 4 * det))
    a = math.sqrt(max(0.0, (tr + disc) / 4.0)); b = math.sqrt(max(0.0, (tr - disc) / 4.0))
    m = max(0.0, 1.0 - b * b / (a * a)) if a > 0 else 0.0     # m = k^2 for scipy
    C_ell = 4.0 * a * special.ellipe(m)
    x1, x2 = C2[0] - cen[0], C2[1] - cen[1]
    aD, bD = max(a, 1e-12), b
    t = math.atan2(x2 / max(bD, 1e-12), x1 / aD)
    c3 = 4.0 * aD * special.ellipe(m)
    sT = aD * (special.ellipe(m) - special.ellipeinc(math.pi / 2 - t, m))
    sT = ((sT % c3) + c3) % c3
    u = sT / c3
    argTau = math.atan2(bD * math.cos(t), -aD * math.sin(t))
    return C_ell, a, b, cen[0], cen[1], t, u, argTau, math.sqrt(m), c3, x1, x2


def arc_quad(a, b, t, n=40000):
    ts = np.linspace(0.0, t, n + 1)
    f = np.sqrt(a * a * np.sin(ts) ** 2 + b * b * np.cos(ts) ** 2)
    _trap = getattr(np, "trapezoid", None)
    if _trap is None:
        _trap = np.trapz
    return float(_trap(f, ts))


def main():
    P = load_points()
    # ---------- rp <-> v3 定点迭代 ----------
    rp = float(np.mean(np.linalg.norm(P, axis=1)))
    seq = []
    for _ in range(64):
        H = math.pi * rp * math.sin(ALPHA)
        c1, c2 = th2(THETA2, H)
        v3 = c1 - c2; v3 = v3 / np.linalg.norm(v3)
        perp = P - np.outer(P @ v3, v3)
        mx = float(np.max(np.linalg.norm(perp, axis=1)))
        seq.append(rp)
        if abs(mx - rp) <= 1e-6 * rp:
            rp = mx; break
        rp = mx
    print("rp 迭代:", " -> ".join("%.6f" % x for x in seq), "=> rp = %.6f" % rp)
    print("v3 = (%.6f, %.6f, %.6f)" % tuple(v3))

    h = rp * math.cos(ALPHA)
    H = math.pi * rp * math.sin(ALPHA)
    ts, us, args, r_ell, ec, c3s, a_s, worst_arc, worst_tan = [], [], [], [], [], [], [], 0.0, 0.0
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        C_ell, a, b, cx, cy, t, u, argTau, ek, c3, x1, x2 = dd2(np.zeros(3), C, v_)
        ts.append(t); us.append(u); args.append(argTau); ec.append(ek)
        c3s.append(c3); a_s.append(a)
        r_ell.append(math.hypot(x1 / a, x2 / b))
        # 交叉验证 1: 弧长闭式 vs 数值积分
        worst_arc = max(worst_arc, abs(arc_quad(a, b, t) - u * c3) / c3)
        # 交叉验证 2: argTau vs 参数曲线的数值切向
        dt = 1e-7
        p1 = np.array([a * math.cos(t - dt), b * math.sin(t - dt)])
        p2_ = np.array([a * math.cos(t + dt), b * math.sin(t + dt)])
        tg = math.atan2(*(p2_ - p1)[::-1])
        worst_tan = max(worst_tan, abs((tg - argTau + math.pi) % (2 * math.pi) - math.pi))

    ts = np.array(ts); us = np.array(us); args = np.array(args)
    r_ell = np.array(r_ell); ec = np.array(ec); c3s = np.array(c3s); a_s = np.array(a_s)
    dphi = np.abs((args - ts + np.pi) % (2 * np.pi) - np.pi)
    print("\n--- 标签自洽性 (N = %d) ---" % len(P))
    print("u(t) 范围 [%.6f, %.6f]，全部在 [0,1): %s" % (us.min(), us.max(), bool((us >= 0).all() and (us < 1).all())))
    print("t 范围 [%.4f, %.4f] rad" % (ts.min(), ts.max()))
    print("弧长闭式 vs 数值积分 最大相对差: %.3e   <- 定义自洽" % worst_arc)
    print("argTau vs 数值切向 最大偏角: %.3e rad  <- 定义自洽" % worst_tan)
    print("点的心半径 r_ell: 中位 %.4f, 5%% %.4f, 95%% %.4f  (=1 才在椭圆上)" %
          (np.median(r_ell), np.percentile(r_ell, 5), np.percentile(r_ell, 95)))
    print("argTau - t 偏角: 中位 %.4f°, max %.4f°   <- 切向相对径向的扭转, 非共形量" %
          (math.degrees(np.median(dphi)), math.degrees(dphi.max())))
    print("偏心率 e 中位 %.4f; c3/(2*pi*a) 中位 %.4f (圆 = 1)" %
          (np.median(ec), np.median(c3s / (2 * np.pi * a_s))))
    rho = (np.linalg.norm(P, axis=1) / rp) ** (1.0 / math.sin(ALPHA))
    print("rho = (|p|/rp)^(1/sin d2) ∈ [%.6f, %.6f] = %.2f 个数量级" %
          (rho.min(), rho.max(), math.log10(rho.max() / rho.min())))


if __name__ == "__main__":
    main()
