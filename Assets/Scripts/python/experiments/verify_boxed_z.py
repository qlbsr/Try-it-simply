# -*- coding: utf-8 -*-
"""把 boxed 式 z = (c2/rp)·e^{i·t/sin(d2)} 和"严格形式" Φ=2πF/(4K·sinθ2) 分别测一遍。

配对律：R = (s/rp)^k 配 Φ = ±k·sin(a)·θ  =>  Φ = c·θ 时偏离 = max(|c|,|k sin a|)/min(...)
    k=1/sin a, c=1        -> 1        （幂映射）
    k=1,       c=sin a    -> 1        （展开图）
    k=1,       c=1/sin a  -> 2.020333 （boxed 式）
    k=1/sin a, c=1/sin t2 -> 3.240333
"""
import math
import numpy as np
from scipy import special
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2
from verify_angle_choice import ang_span

SIN_D2 = math.sin(ALPHA)
SIN_T2 = math.sin(THETA2)
RP = 1.326751


def cone(s, t, a=ALPHA):
    return np.array([s * math.sin(a) * math.cos(t), s * math.cos(a), s * math.sin(a) * math.sin(t)])


def aniso(k, c, s=0.8, t=1.1):
    fun = lambda ss, tt: np.stack([(ss / RP) ** k * np.cos(c * tt), (ss / RP) ** k * np.sin(c * tt)], axis=-1)
    arc = 1e-5
    ds, dt = arc, arc / (s * SIN_D2)
    P0, F0 = cone(s, t), fun(s, t)
    rs = []
    for dss, dtt in ((ds, 0), (-ds, 0), (0, dt), (0, -dt), (ds, dt), (ds, -dt)):
        P1 = cone(s + dss, t + dtt)
        F1 = fun(s + dss, t + dtt)
        rs.append(float(np.linalg.norm(F1 - F0)) / float(np.linalg.norm(P1 - P0)))
    return max(rs) / min(rs)


def main():
    print("--- 精确锥面（半顶角 d2，sin = %.9f）上的偏离 ---" % SIN_D2)
    cases = [
        ("z=(c2/rp)^(1/sin d2)·e^{iθ}     幂映射", 1 / SIN_D2, 1.0),
        ("z=(c2/rp)·e^{i·θ·sin d2}        展开图", 1.0, SIN_D2),
        ("z=(c2/rp)·e^{i·θ/sin d2}        boxed", 1.0, 1 / SIN_D2),
        ("z=(c2/rp)^(1/sin d2)·e^{iθ/sin d2}", 1 / SIN_D2, 1 / SIN_D2),
        ("z=(c2/rp)^(1/sin d2)·e^{iθ/sin t2}", 1 / SIN_D2, 1 / SIN_T2),
        ("z=(c2/rp)·e^{iθ/sin t2}", 1.0, 1 / SIN_T2),
        ("z=(c2/rp)^(1/sin d2)·e^{iθ·sin t2}", 1 / SIN_D2, SIN_T2),
    ]
    for nm, k, c in cases:
        need = k * SIN_D2
        print("  %-38s 偏离 %.6f   (需要 c=%.6f, 实际 %.6f)" %
              (nm, aniso(k, c), need, c))

    print("\n--- 真实点云：三个候选角度的跨度 vs 方位角 ---")
    P = load_points()
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)
    az, tt, argt, kk = [], [], [], []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        f = dd2(np.zeros(3), C, v_)
        tt.append(f[5]); argt.append(f[7]); kk.append(f[8])
        prp = p - float(np.dot(p, v3)) * v3
        az.append(math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1))))
    az = np.mod(np.array(az), 2 * math.pi)
    tt = np.array(tt); argt = np.mod(np.array(argt), 2 * math.pi); kk = np.array(kk)
    m = kk ** 2
    F = np.array([special.ellipkinc(t, mi) for t, mi in zip(tt, m)])
    Kk = np.array([special.ellipk(mi) for mi in m])
    phiF = np.mod(2 * math.pi * (F / (4.0 * Kk)), 2 * math.pi)
    print("  方位角 az           跨度 %8.4f°" % math.degrees(ang_span(az)))
    for nm, a in (("椭圆参数 t", tt), ("切向 arg τ", argt), ("F 归一化 Φ_F", phiF)):
        print("  %-18s 跨度 %8.4f°   （与方位角差 %.2f 倍）" %
              (nm, math.degrees(ang_span(a)), math.degrees(ang_span(az)) / max(1e-12, math.degrees(ang_span(a)))))


if __name__ == "__main__":
    main()
