# -*- coding: utf-8 -*-
"""按你给的那版 MapDoubleConeToLeaf 逐行复刻并检验"能不能回复坐标"。

你的那版要点：
    Rs = (c2/rp)^(1/sin d2)                    （指数用 d2 ✓）
    k  = ComputeK(c2, y*H, theta2)             （我按"局部椭圆偏心度"复刻）
    t  = SolveT(c2, c3, k)                     （我按"弧长等于 c2 的那个椭圆参数"复刻）
    uvs = (Rs*cos t, Rs*sin t)                 （角度用 t）

复刻要检验的三件事：
  (1) 像是否可分（单射性）；
  (2) 是否共形（各向异性 = 1）；
  (3) 能不能反解回原坐标 —— 直接测：最近邻像距对应的两个源点，在 3D 里差多远。
对照：同样 Rs，但角度换成绕轴方位角。
"""
import math
import numpy as np
from scipy import special
from verify_label_channel import th2, rot_between, dd2, load_points, ALPHA, THETA2

PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points2.json"
RP = 1.0                      # （c2/rp 只影响整体尺度，不影响结论）
KEXP = 1.0 / math.sin(ALPHA)


def build():
    P = load_points(PTS)
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)

    rows = []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        q = rot_between(v3, u2)
        v_ = q @ (np.asarray(p) * y)
        C = np.array([0.0, y * H, 0.0])
        C_ell, a, b, cx, cy, t_par, u_arc, argTau, em, c3, x1, x2 = dd2(np.zeros(3), C, v_)
        c2 = float(np.linalg.norm(v_))
        prp = np.asarray(p) - float(np.dot(p, v3)) * v3
        az = math.atan2(float(np.dot(prp, ax2)), float(np.dot(prp, ax1)))
        rows.append(dict(p=np.asarray(p), c2=c2, c3=c3, a=a, b=b, em=em, t_par=t_par,
                         u_arc=u_arc, az=az, y=y, mag=float(np.linalg.norm(p))))
    return P, rows


def solve_t_arclen(c2, a, em, c3):
    """SolveT 的一种读法：找 t 使得 弧长 s(t) = c2（c2 > c3 时饱和到 t=2π）"""
    m = em * em
    E = special.ellipe(m)
    if c2 >= c3:
        return 2 * math.pi, True
    target = c2                      # s(t) = a*(E - Einc(pi/2 - t, m))
    lo, hi = 0.0, 2 * math.pi
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        s = a * (E - special.ellipeinc(math.pi / 2 - mid, m))
        if s < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), False


def polar(R, phi):
    return np.stack([R * np.cos(phi), R * np.sin(phi)], axis=1)


def extent(F):
    return float(max(np.ptp(F[:, 0]), np.ptp(F[:, 1])))


def stats(F):
    d = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    e = extent(F)
    idx = np.floor((F - F.min(axis=0)) / (1e-3 * e + 1e-30)).astype(int)
    return (e, float(d.min()) / e, int((d < 1e-3 * e).sum() // 2), len(set(map(tuple, idx.tolist()))))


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


def main():
    P, rows = build()
    R = np.array([(r["c2"] / RP) ** KEXP for r in rows])
    tA, sat = [], 0
    for r in rows:
        t, s = solve_t_arclen(r["c2"], r["a"], r["em"], r["c3"])
        tA.append(t); sat += int(s)
    tA = np.array(tA)
    tF = np.array([2 * math.pi * (special.ellipkinc(r["t_par"], r["em"] ** 2) /
                                  (4 * special.ellipk(r["em"] ** 2))) for r in rows])
    az = np.array([r["az"] for r in rows])

    print("N = %d；SolveT(弧长读法) 饱和（c2 >= c3，解不存在）的点数 = %d" % (len(rows), sat))
    print("c2/c3 范围 [%.4f, %.4f]（SolveT 是拿 c2 与弧长比，量纲/范围要对得上）" %
          (min(r["c2"] / r["c3"] for r in rows), max(r["c2"] / r["c3"] for r in rows)))
    print("t(弧长) 范围 [%.4f, %.4f] rad；Φ_F 范围 [%.4f, %.4f] rad；方位角 跨度 %.2f°" %
          (tA.min(), tA.max(), tF.min(), tF.max(), math.degrees(np.ptp(az))))

    print("\n%-34s %10s %12s %10s %10s %10s" % ("映射", "尺度", "最小距/尺度", "碰撞对", "网格/200", "各向异性"))
    cands = [
        ("你那版: Rs, Φ=t(弧长SolveT)", polar(R, tA)),
        ("Rs, Φ=Φ_F(第一类椭圆积分)", polar(R, tF)),
        ("Rs, Φ=t_par(椭圆参数)", polar(R, np.array([r["t_par"] for r in rows]))),
        ("Rs, Φ=方位角(配对律要求)", polar(R, az)),
    ]
    for nm, F in cands:
        e, mp, col, cells = stats(F)
        print("%-34s %10.4f %12.3e %10d %10d %10.3f" %
              (nm, e, mp, col, cells, anisotropy(F, P)))

    # 3) 反解：最近像距的那一对，源点在 3D 里差多远
    for nm, phi in (("Φ=t(弧长)", tA), ("Φ=方位角", az)):
        F = polar(R, phi)
        d = np.linalg.norm(F[:, None, :] - F[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        i, j = np.unravel_index(np.argmin(d), d.shape)
        d3 = float(np.linalg.norm(P[i] - P[j]))
        print("  %-10s 最近像距 %.3e（尺度 %.3f）来自源点 i=%d,j=%d：3D 距离 %.4f，"
              "|p| %.4f/%.4f，y %.4f/%.4f => 反解时这两点会撞在一起" %
              (nm, d[i, j], extent(F), i, j, d3, rows[i]["mag"], rows[j]["mag"], rows[i]["y"], rows[j]["y"]))


if __name__ == "__main__":
    main()
