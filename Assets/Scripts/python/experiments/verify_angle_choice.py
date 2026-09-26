# -*- coding: utf-8 -*-
"""对照三种"角度通道"与两种"径向基"的组合：
   M1 = (rho = c2/rp,          Phi = 2*pi*c2/c3)      <- 你上一版
   M2 = (rho = (c2/rp)^k,      Phi = t)               <- 你刚发现的"t 才是变化的"
   M3 = (rho = (|p|/rp)^k,     Phi = 绕 v3 的方位角)   <- 现在 sjy.cs 里的
   M4 = (rho = (c2/rp)^k,      Phi = 方位角)           （隔离径向基）
   M5 = (rho = (|p|/rp)^k,     Phi = t)                （隔离角度通道）
   k = 1/sin(d2) = 1.421338（圆锥展开的缩放因子）

判据：角度跨度 / 单射性 / 局部各向异性；外加共形性的显式判据
   锥面（半顶角 a，度量 ds^2 + s^2 sin^2 a dtheta^2）上共形 <=>
       rho = C*s^(1/sin a)  且  Phi = ±theta + const（方位角本身，不能乘常数）
   （平面对照：平面上 rho = C*r^A, Phi = A*theta + b —— 两者度量不同，判据也不同）
"""
import math
import numpy as np
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2

RP = 1.326751
K = 1.0 / math.sin(ALPHA)


def build(P):
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)

    out = {k: [] for k in ("c2", "c3", "t", "az", "pm", "y")}
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        v_ = rot_between(v3, u2) @ (p * y)
        C = np.array([0.0, y * H, 0.0])
        c3 = dd2(np.zeros(3), C, v_)[0]
        t = dd2(np.zeros(3), C, v_)[5]
        prp = p - float(np.dot(p, v3)) * v3
        out["c2"].append(float(np.linalg.norm(v_)))
        out["c3"].append(c3)
        out["t"].append(t)
        out["az"].append(math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1))))
        out["pm"].append(float(np.linalg.norm(p)))
        out["y"].append(y)
    return {k: np.array(v) for k, v in out.items()}


def ang_span(a):
    """角度的实际跨度（不跨 ±pi 的简单情形按 ptp，跨了就用 2pi - 最大间隙）"""
    s = np.sort(np.mod(a, 2 * math.pi))
    gaps = np.diff(np.concatenate([s, [s[0] + 2 * math.pi]]))
    return float(2 * math.pi - gaps.max())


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


def cells(F, rel=1e-3):
    e = extent(F)
    idx = np.floor((F - F.min(axis=0)) / (rel * e + 1e-30)).astype(int)
    return len(set(map(tuple, idx.tolist())))


def anisotropy(F, P, k=20):
    dP = np.linalg.norm(P[:, None, :] - P[None, :, :], axis=2)
    dF = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(dP, np.inf)
    out = []
    for i in range(len(P)):
        o = np.argsort(dP[i])[:k]
        r = dF[i, o] / dP[i, o]
        if r.min() > 0:
            out.append(np.percentile(r, 95) / np.percentile(r, 5))
    return float(np.median(out))


def polar(rho, phi):
    return np.stack([rho * np.cos(phi), rho * np.sin(phi)], axis=1)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    P = load_points()
    D = build(P)
    c2, c3, t, az, pm, y = (D[k] for k in ("c2", "c3", "t", "az", "pm", "y"))
    print("N = %d,  k = 1/sin(d2) = %.6f" % (len(P), K))
    print("y = h1/h 范围 [%.4f, %.4f]（逐高度放大倍数，跨 %.1f 倍）" %
          (y.min(), y.max(), y.max() / y.min()))
    print("|p| 范围 [%.4f, %.4f]   c2 = y|p| 范围 [%.4f, %.4f]" %
          (pm.min(), pm.max(), c2.min(), c2.max()))

    print("\n--- 三个候选角度通道 ---")
    for nm, a in (("方位角 az", az), ("t (dd2 椭圆参数)", t), ("2*pi*c2/c3", 2 * math.pi * c2 / c3)):
        print("%-18s 跨度 %7.2f°  范围[%.2f°, %.2f°]" %
              (nm, math.degrees(ang_span(a)),
               math.degrees(np.mod(a, 2 * math.pi).min()), math.degrees(np.mod(a, 2 * math.pi).max())))
    print("Spearman(az, t) = %.4f   Spearman(az, 2*pi*c2/c3) = %.4f   (=±1 才说明是方位角的单值函数)" %
          (spearman(az, t), spearman(az, 2 * math.pi * c2 / c3)))

    print("\n--- 共形性的显式判据（锥面）：要用角度通道 A 就必须 A = ±az + const ---")
    for nm, a in (("t", t), ("2*pi*c2/c3", 2 * math.pi * c2 / c3)):
        print("  %-14s 需要 = ±az + b（斜率 ±1，不是 %.6f）：Spearman(az, .) = %.4f" %
              (nm, K, spearman(az, a)))
    print("  方位角本身: Spearman(az, az) = 1.0000（斜率 1，恒等）")

    print("\n--- 5 个组合的实测 ---")
    cands = [
        ("M1 c2/c3, 1次", polar(c2 / RP, 2 * math.pi * c2 / c3)),
        ("M2 (c2)^k, t", polar((c2 / RP) ** K, t)),
        ("M3 (|p|)^k, az", polar((pm / RP) ** K, az)),
        ("M4 (c2)^k, az", polar((c2 / RP) ** K, az)),
        ("M5 (|p|)^k, t", polar((pm / RP) ** K, t)),
    ]
    print("%-16s %10s %12s %10s %10s %10s" % ("组合", "尺度", "最小距/尺度", "碰撞对", "网格/200", "各向异性"))
    for nm, F in cands:
        print("%-16s %10.4f %12.3e %10d %10d %10.3f" %
              (nm, extent(F), min_pair(F) / extent(F), collide(F), cells(F), anisotropy(F, P)))


if __name__ == "__main__":
    main()
