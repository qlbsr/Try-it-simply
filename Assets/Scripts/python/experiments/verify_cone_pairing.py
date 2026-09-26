# -*- coding: utf-8 -*-
"""回答"t 与 sin(d2) 的对应关系"这个问题。

规则（锥面：母线长 s、方位角 theta、半顶角 a，度量 ds^2 + s^2 sin^2 a dtheta^2）：
    取  R = (s/s0)^k ,  Phi = A(theta)
    共形 <=> E/G = 1/(s^2 sin^2 a)  <=>  (k/s)^2 / A'(theta)^2 = 1/(s^2 sin^2 a)
          <=>  A'(theta) = ± k * sin(a)
    即   A = ± k*sin(a)*theta + const
        k = 1      ->  Phi = ± theta*sin(a)   （锥面展开/等距，sector 角）
        k = 1/sin a ->  Phi = ± theta          （幂映射，方位角本身）
    两者都是共形；**配错就都不是**。

第一部分：在精确锥面上数值验证这条配对规则（各向异性 = 1 才共形）。
第二部分：在真实点云的 t 上检验 t = az*sin(d2) + const 是否成立。
"""
import math
import numpy as np
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2

SINA = math.sin(ALPHA)
K = 1.0 / SINA
RP = 1.326751


def cone(s, t, a=ALPHA):
    return np.array([s * math.sin(a) * math.cos(t), s * math.cos(a), s * math.sin(a) * math.sin(t)])


def polar(R, phi):
    return np.stack([R * np.cos(phi), R * np.sin(phi)], axis=-1)


def stretch(fun, s, t):
    """同一点处 6 个方向的 |dF|/|dP|，返回 max/min（共形应 = 1）"""
    arc = 1e-5
    ds = arc
    dt = arc / (s * SINA)          # 让两个方向的弧长步长相同
    P0 = cone(s, t)
    F0 = fun(s, t)
    rs = []
    for dss, dtt in ((ds, 0), (-ds, 0), (0, dt), (0, -dt), (ds, dt), (ds, -dt)):
        P1 = cone(s + dss, t + dtt)
        F1 = fun(s + dss, t + dtt)
        dP = float(np.linalg.norm(P1 - P0))
        dF = float(np.linalg.norm(F1 - F0))
        if dP > 0:
            rs.append(dF / dP)
    return max(rs) / min(rs)


def part1():
    print("--- 第一部分：精确锥面上的配对规则（k = 1/sin d2 = %.6f）---" % K)
    A1 = lambda s, t: polar((s / RP) ** K, t)                  # k=1/sin a, 方位角
    A2 = lambda s, t: polar((s / RP) ** K, t * SINA)           # k=1/sin a, sector 角
    A3 = lambda s, t: polar((s / RP) ** K, t / SINA)           # k=1/sin a, 方位角/sin a
    A4 = lambda s, t: polar(s / RP, t * SINA)                  # k=1, sector 角（展开）
    A5 = lambda s, t: polar(s / RP, t)                         # k=1, 方位角
    A6 = lambda s, t: polar((s / RP) ** 0.7, 0.7 * SINA * t)   # 通用规则 k=0.7
    A7 = lambda s, t: polar((s / RP) ** 0.7, t)                # 通用规则配错
    tests = [
        ("R=(s/rp)^k, Phi=theta        ", A1),
        ("R=(s/rp)^k, Phi=theta*sin a  ", A2),
        ("R=(s/rp)^k, Phi=theta/sin a  ", A3),
        ("R=s/rp,     Phi=theta*sin a  ", A4),
        ("R=s/rp,     Phi=theta        ", A5),
        ("R=(s/rp)^0.7, Phi=0.7 sina*th", A6),
        ("R=(s/rp)^0.7, Phi=theta      ", A7),
    ]
    ss = np.linspace(0.25, 1.5, 9)
    ts = np.linspace(0.3, 2.0 * math.pi - 0.3, 13)
    for nm, f in tests:
        vals = [stretch(f, s, t) for s in ss for t in ts]
        print("%s  各向异性 中位 %.6f  max %.6f" % (nm, float(np.median(vals)), float(np.max(vals))))
    print("判据：中位 = 1.000000 才共形；配错的两族都显著 > 1")


def part2():
    print("\n--- 第二部分：真实点云的 t 是否满足 t = az*sin(d2) + const ---")
    P = load_points()
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)

    az, tt, c2 = [], [], []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        tt.append(dd2(np.zeros(3), C, v_)[5])
        c2.append(float(np.linalg.norm(v_)))
        prp = p - float(np.dot(p, v3)) * v3
        az.append(math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1))))
    az = np.mod(np.array(az), 2 * math.pi)
    tt = np.array(tt); c2 = np.array(c2)

    o = np.argsort(az)
    azu = np.unwrap(az[o])                      # 按方位角展开
    tu = tt[o]
    A = np.vstack([azu, np.ones_like(azu)]).T
    coef, *_ = np.linalg.lstsq(A, tu, rcond=None)
    pred = A @ coef
    r2 = 1.0 - np.sum((tu - pred) ** 2) / np.sum((tu - tu.mean()) ** 2)
    from verify_angle_choice import ang_span
    span_t = float(np.ptp(tt))
    span_az = ang_span(az)
    print("跨度 |t| = %.5f°   |az| = %.5f°（最大间隙法）   跨度比 = %.5f" %
          (math.degrees(span_t), math.degrees(span_az), span_t / span_az))
    print("若 t 是 sector 角，斜率必须是 sin(d2) = %.5f；跨度比只给出 %.5f，差 %.2f 倍" %
          (SINA, span_t / span_az, SINA / (span_t / span_az)))
    print("最小二乘斜率 = %.5f，截距 = %.5f rad，R^2 = %.5f" % (coef[0], coef[1], r2))
    print("残差 RMS = %.3f°（若关系成立应接近 0）" % math.degrees(np.sqrt(np.mean((tu - pred) ** 2))))

    # 直接用点云上的实测：把 t 换成 t/sin d2 会不会更好
    print("\n各向异性（真实点云，k=1/sin d2 固定）：")
    from verify_angle_choice import anisotropy
    cands = [
        ("Phi = t           ", polar((c2 / RP) ** K, tt)),
        ("Phi = t/sin d2    ", polar((c2 / RP) ** K, tt / SINA)),
        ("Phi = t*sin d2    ", polar((c2 / RP) ** K, tt * SINA)),
        ("Phi = az（正确）   ", polar((c2 / RP) ** K, az)),
    ]
    for nm, F in cands:
        print("  %s  各向异性 %.3f" % (nm, anisotropy(F, P)))


if __name__ == "__main__":
    part1()
    part2()
