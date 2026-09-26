# -*- coding: utf-8 -*-
"""检验 Φ = t / sin θ2 这个式子。

配对律（已验证）：R = (s/rp)^k 配 Φ = ±k·sin(a)·θ，θ = 绕轴方位角，a = 锥的半顶角。
    k = 1/sin a  ->  Φ = ±θ        （角度上不出现任何 sin 因子）
    k = 1        ->  Φ = ±θ·sin a   （展开图/sector）
    Φ = c·θ 时，各向异性读数 = max(c, k·sin a)/min(...)（k·sin a = 1 时就是 max(c,1/c)）

关键：文件里有【两个不同的锥】，指数和角度因子必须取自同一个。
  锥A（叶面几何用的）：h = rp*cos(d2), R = rp*sin(d2)  => 半顶角 = d2 = 44.713527°
  锥B（th2/u2/Vss1 描述的双锥）：由 c1、c2 张成 => 半顶角由 c1 与 v3 的夹角给出
"""
import math
import numpy as np
from scipy import special
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2
from verify_angle_choice import anisotropy, ang_span

SIN_D2 = math.sin(ALPHA)
SIN_T2 = math.sin(THETA2)
K_EXP = 1.0 / SIN_D2
RP = 1.326751


def cone(s, t, a=ALPHA):
    return np.array([s * math.sin(a) * math.cos(t), s * math.cos(a), s * math.sin(a) * math.sin(t)])


def stretch(fun, s, t):
    arc = 1e-5
    ds, dt = arc, arc / (s * SIN_D2)
    P0, F0 = cone(s, t), fun(s, t)
    rs = []
    for dss, dtt in ((ds, 0), (-ds, 0), (0, dt), (0, -dt), (ds, dt), (ds, -dt)):
        P1 = cone(s + dss, t + dtt)
        F1 = fun(s + dss, t + dtt)
        dP = float(np.linalg.norm(P1 - P0))
        dF = float(np.linalg.norm(F1 - F0))
        if dP > 0:
            rs.append(dF / dP)
    return max(rs) / min(rs)


def part0():
    h = RP * math.cos(ALPHA)
    R = RP * math.sin(ALPHA)
    H = math.pi * R
    print("--- 第 0 部分：文件里的两个锥 ---")
    print("锥A（叶面几何）: h = rp*cos(d2) = %.6f, R = rp*sin(d2) = %.6f" % (h, R))
    print("   R/h = %.9f, tan(d2) = %.9f  -> 半顶角 = d2 = %.6f°，sin = %.9f" %
          (R / h, math.tan(ALPHA), math.degrees(ALPHA), SIN_D2))
    c1, c2 = th2(THETA2, H)
    v3 = c1 - c2
    v3 /= np.linalg.norm(v3)
    ang = math.degrees(math.acos(float(np.dot(c1, v3)) / float(np.linalg.norm(c1))))
    print("锥B（th2 双锥）: 母线 c1 与轴 v3 的夹角 = %.6f°" % ang)
    print("   -> 锥B 的半顶角 %.4f°，sin = %.6f（与锥A 的 %.6f 差 %.2f 倍）" %
          (ang, math.sin(math.radians(ang)), SIN_D2, SIN_D2 / math.sin(math.radians(ang))))
    print("   theta2（%.6f°）连锥B 的半顶角都不是（差 %.2f°），只是 th2 里 X = H/sin(theta2) 的参数" %
          (math.degrees(THETA2), abs(math.degrees(THETA2) - ang)))
    print("   ratio sin d2 / sin theta2 = %.6f" % (SIN_D2 / SIN_T2))


def part1():
    print("\n--- 第 1 部分：精确锥面上 R=(s/rp)^k, Φ=c·θ（k=%.6f，要求 c=1）---" % K_EXP)
    cs = [("c = 1（正确）", 1.0),
          ("c = sin d2 / sin θ2", SIN_D2 / SIN_T2),
          ("c = 1 / sin θ2（旧指数）", 1.0 / SIN_T2),
          ("c = sin θ2", SIN_T2),
          ("c = sin d2", SIN_D2),
          ("c = 1 / sin d2", K_EXP)]
    ss = np.linspace(0.25, 1.5, 7)
    ts = np.linspace(0.3, 2.0 * math.pi - 0.3, 9)
    for nm, c in cs:
        f = lambda s, t, c=c: np.stack([(s / RP) ** K_EXP * np.cos(c * t),
                                        (s / RP) ** K_EXP * np.sin(c * t)], axis=-1)
        v = [stretch(f, s, t) for s in ss for t in ts]
        print("  %-22s 各向异性中位 %.6f   （偏离 = max(|c|,1/|c|) = %.6f）" %
              (nm, float(np.median(v)), max(abs(c), 1.0 / abs(c))))


def build_cloud():
    P = load_points()
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)
    az, tt, c2, kk = [], [], [], []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        f = dd2(np.zeros(3), C, v_)
        tt.append(f[5]); kk.append(f[8]); c2.append(float(np.linalg.norm(v_)))
        prp = p - float(np.dot(p, v3)) * v3
        az.append(math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1))))
    return P, np.mod(np.array(az), 2 * math.pi), np.array(tt), np.array(c2), np.array(kk)


def part2():
    P, az, tt, c2, kk = build_cloud()
    print("\n--- 第 2 部分：真实点云 ---")
    print("环截面偏心度 k: 中位 %.4f，5%% %.4f，95%% %.4f；k<0.1（近圆，F(t,k)=t）的点占 %.1f%%" %
          (np.median(kk), np.percentile(kk, 5), np.percentile(kk, 95), 100.0 * np.mean(kk < 0.1)))
    m = kk ** 2
    F = np.array([special.ellipkinc(t, mi) for t, mi in zip(tt, m)])
    Kk = np.array([special.ellipk(mi) for mi in m])
    phiF = 2 * math.pi * (F / (4.0 * Kk))
    print("跨度: t = %.4f°   F 归一化 Φ_F = %.4f°   方位角 = %.4f°（Φ 要与之同量级才可能 = ±θ+const）" %
          (math.degrees(np.ptp(tt)), math.degrees(np.ptp(phiF)), math.degrees(ang_span(az))))
    print("（F 归一化用的是逐点 k，不是统一的单调变换，所以秩相关会变，这里只看跨度）")

    print("\n真实点云各向异性（R=(c2/rp)^k 固定）。注意：点云不在锥面上，这个指标可以被角度缩放人为压小")
    cands = [
        ("Φ = az（正确）", az),
        ("Φ = az·sin d2/sin θ2", az * SIN_D2 / SIN_T2),
        ("Φ = az/sin θ2", az / SIN_T2),
        ("Φ = Φ_F", phiF),
        ("Φ = Φ_F/sin θ2", phiF / SIN_T2),
        ("Φ = t（原始）", tt),
    ]
    for nm, phi in cands:
        Fm = np.stack([(c2 / RP) ** K_EXP * np.cos(phi), (c2 / RP) ** K_EXP * np.sin(phi)], axis=-1)
        print("  %-22s %.3f" % (nm, anisotropy(Fm, P)))


if __name__ == "__main__":
    part0()
    part1()
    part2()
