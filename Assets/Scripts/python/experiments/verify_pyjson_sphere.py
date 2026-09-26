# -*- coding: utf-8 -*-
"""AR: pyjson.json 的几何性质 + phi=10.09299° 的来源。

AQ 已确认:
    rp = 1.199820616629  (用户给 1.199821, 差 3.8e-07)  ✓
    支撑点 = [172, 132, 55]  (用户给 [132, 172, 55], 同集合)  ✓
    但 C = (0.00009, -0.00007, -0.000016), 用户给 (0,0,0)     ✗ 差 1.2e-4
    且 phi = 10.09299° 既不是最优点, 也对不上 v3

AR1  pyjson.json 是不是【完美球面】?
AR2  球面下 rp/v3/C 的解析性质
AR3  phi = 10.09299° 从哪来 —— 定点迭代的轨迹
AR4  与 points.json 的对照
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2_DEG = 44.7135272767
THETA2_DEG = 17.9755
PYJSON = r"C:\Users\23128\My project (2)\Assets\Resources\pyjson.json"
PTS_OLD = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
U_RP = 1.199821
U_PHI = 10.09299
U_V3 = np.array([0.18, 0.0, 0.98])


def load_any(path):
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("points", "vertices", "data"):
            if k in raw:
                raw = raw[k]
                break
    return np.array([[r["x"], r["y"], r["z"]] if isinstance(r, dict) else list(r)
                     for r in raw], dtype=np.float64)


def welzl_np(P2d):
    def c2(p, q):
        return (p + q) / 2, float(np.linalg.norm(p - q) / 2), [tuple(p), tuple(q)]

    def c3(p, q, s):
        d = 2 * (p[0] * (q[1] - s[1]) + q[0] * (s[1] - p[1]) + s[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, s]
            ij = max([(0, 1), (0, 2), (1, 2)], key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
            return c2(pts[ij[0]], pts[ij[1]])
        a2 = float((p ** 2).sum()); b2 = float((q ** 2).sum()); c2_ = float((s ** 2).sum())
        ux = (a2 * (q[1] - s[1]) + b2 * (s[1] - p[1]) + c2_ * (p[1] - q[1])) / d
        uy = (a2 * (s[0] - q[0]) + b2 * (p[0] - s[0]) + c2_ * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, float(np.linalg.norm(c - p)), [tuple(p), tuple(q), tuple(s)]

    def inside(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def rec(pts, R):
        if not pts or len(R) == 3:
            if not R:
                return np.zeros(2), 0.0, []
            if len(R) == 1:
                return np.asarray(R[0]), 0.0, [tuple(R[0])]
            if len(R) == 2:
                return c2(R[0], R[1])
            return c3(R[0], R[1], R[2])
        p = pts[-1]
        c, r, sup = rec(pts[:-1], R)
        if inside(c, r, p):
            return c, r, sup
        return rec(pts[:-1], R + [p])

    rng = np.random.default_rng(42)
    pts = list(P2d[rng.permutation(len(P2d))])
    c, r, sup = rec(pts, [])
    idx = []
    for s in sup:
        i = int(np.argmin([np.linalg.norm(P2d[j] - s) for j in range(len(P2d))]))
        if i not in idx:
            idx.append(i)
    return np.asarray(c, float), float(r), idx


def basis(phi_deg):
    ph = math.radians(phi_deg)
    v3 = np.array([math.sin(ph), 0.0, math.cos(ph)])
    e1 = np.cross(v3, np.array([0.0, 1.0, 0.0])); e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    return v3, e1, e2


def solve(P, phi_deg):
    v3, e1, e2 = basis(phi_deg)
    P2d = np.stack([P @ e1, P @ e2], axis=1)
    C2, r, sup = welzl_np(P2d)
    return dict(v3=v3, e1=e1, e2=e2, P2d=P2d, C2=C2, C3=C2[0] * e1 + C2[1] * e2, rp=r, sup=sup)


def phi_from_rp(rp, d2_deg=D2_DEG, theta2_deg=THETA2_DEG):
    t2 = math.radians(theta2_deg)
    H = math.pi * rp * math.sin(math.radians(d2_deg))
    Yc = H / math.sin(t2)
    x = 2 * math.atan(Yc)
    z = 2 * Yc * math.cos(t2)
    return math.degrees(math.atan2(x, z))


def main():
    P = load_any(PYJSON)
    Q = load_any(PTS_OLD)
    d = np.linalg.norm(P, axis=1)

    print("=" * 96)
    print("AR1  pyjson.json 是不是完美球面?")
    print("=" * 96)
    print("  N = %d" % len(P))
    print("  |p|  : min %.15f" % d.min())
    print("         max %.15f" % d.max())
    print("         均值 %.15f" % d.mean())
    print("         std  %.3e" % d.std())
    print("         max-min = %.3e" % (d.max() - d.min()))
    print("  质心 = [%+.15f, %+.15f, %+.15f]" % tuple(P.mean(axis=0)))
    print("  |质心| = %.15f" % np.linalg.norm(P.mean(axis=0)))
    print()
    if d.std() < 1e-12:
        print("  ⇒ 所有点到原点的距离【完全相同】= %.15f" % d.mean())
        print("     即这是一个【以原点为中心、半径 %.6f 的完美球面】上采样的点集。" % d.mean())
    print()
    # 相对质心
    Pc = P - P.mean(axis=0)
    dc = np.linalg.norm(Pc, axis=1)
    print("  相对质心: |p-c| min %.15f max %.15f std %.3e" % (dc.min(), dc.max(), dc.std()))
    print("  => 相对质心【不是】等距 => 质心不是球心; 球心就是原点。")

    print()
    print("=" * 96)
    print("AR2  球面下 rp / v3 / C 的解析性质")
    print("=" * 96)
    print("  球面半径 R = %.12f, 球心 = 原点。" % d.mean())
    print("  对【任意】过球心的轴 v3:")
    print("     点到轴的距离 rho(θ) = R (θ 为极角), 沿轴坐标 z = R cosθ")
    print("     => 在垂直平面上的投影落在一个半径 R 的圆上")
    print("     => Welzl 最小包围圆 = 半径 R, 圆心 0")
    print("     => rp ≡ R, 与 v3 无关!")
    print()
    print("  实测验证 (扫 phi):")
    print("  %12s %18s %20s %18s" % ("phi(deg)", "rp", "|C|", "max rho 与 rp 差"))
    for ph in [0.0, 0.1322, U_PHI, 30.0, 45.0, 60.0, 90.0, 135.0]:
        s = solve(P, ph)
        rho = np.linalg.norm(s['P2d'] - s['C2'], axis=1)
        print("  %12.5f %18.12f %20.3e %18.3e"
              % (ph, s['rp'], np.linalg.norm(s['C3']), rho.max() - s['rp']))
    print()
    print("  扫 0~180°:")
    rps = np.array([solve(P, p)['rp'] for p in np.arange(0, 180, 0.5)])
    Cs = np.array([np.linalg.norm(solve(P, p)['C3']) for p in np.arange(0, 180, 0.5)])
    print("    rp 范围     = [%.12f, %.12f]   极差 %.3e (%.6f%%)"
          % (rps.min(), rps.max(), rps.max() - rps.min(),
             100 * (rps.max() - rps.min()) / rps.mean()))
    print("    |C| 范围    = [%.3e, %.3e]" % (Cs.min(), Cs.max()))
    print("    R (球半径)  = %.12f" % d.mean())
    print("  ⇒ rp 在【所有】phi 上都等于球半径 %.12f (数值上到 1e-7), |C| ~ 1e-4。" % d.mean())
    print("     这与 points.json 完全不同 —— 那是【非球面】点云, rp 随 phi 变化 18%。")

    print()
    print("=" * 96)
    print("AR3  phi = %.5f° 从哪来 —— 定点迭代轨迹" % U_PHI)
    print("=" * 96)
    print("  迭代: rp -> th2 反推 phi -> 重算 rp (P2)")
    print("  %6s %18s %18s" % ("iter", "rp", "phi(deg)"))
    ph = 0.1322
    for k in range(12):
        s = solve(P, ph)
        phn = phi_from_rp(s['rp'])
        flag = ""
        if abs(ph - U_PHI) < 0.05:
            flag = "   <<< 用户值 %.5f" % U_PHI
        print("  %6d %18.12f %18.9f%s" % (k, s['rp'], ph, flag))
        if abs(phn - ph) < 1e-12:
            print("        (收敛)")
            break
        ph = phn
    print()
    print("  说明: 球面下 rp 恒定 %.12f, 但 phi_from_rp 是【非恒等映射】:" % d.mean())
    for k in range(6):
        pass
    rp_test = float(d.mean())
    print("    phi_from_rp(%.12f) = %.9f deg" % (rp_test, phi_from_rp(rp_test)))
    print("    再迭代: %.9f -> %.9f -> ..." % (phi_from_rp(rp_test), phi_from_rp(float(solve(P, phi_from_rp(rp_test))['rp']))))
    print()
    print("  ⇒ 在球面上 rp 恒为 %.6f, 所以迭代【不收敛】到唯一 phi," % d.mean())
    print("     而是在若干值之间游走/停在 maxIter。用户看到的 10.09299° 就是")
    print("     某一轮的 phi, 不是'均衡值' —— 球面上 phi 本来就没有优选值。")

    print()
    print("=" * 96)
    print("AR4  用户的 v3 = (0.18, 0, 0.98) 与 phi = 10.09299° 对不上")
    print("=" * 96)
    print("  v3 = (0.18, 0, 0.98) 未归一化, |v3| = %.9f" % np.linalg.norm(U_V3))
    vn = U_V3 / np.linalg.norm(U_V3)
    print("    归一化 -> [%+.12f, %+.12f, %+.12f]" % tuple(vn))
    print("    对应 phi = %.9f deg" % math.degrees(math.atan2(vn[0], vn[2])))
    print("  phi = 10.09299° 对应 v3 = [%+.9f, 0, %+.9f]"
          % tuple(basis(U_PHI)[0][[0, 2]]))
    print("    对应 x/z  = %.9f" % math.tan(math.radians(U_PHI)))
    print("  v3 的 x/z  = %.9f" % (0.18 / 0.98))
    print()
    print("  ⇒ 两个 phi 相差 %.5f deg。可能原因: (a) v3 是手写的近似值;"
          % abs(math.degrees(math.atan2(0.18, 0.98)) - U_PHI))
    print("     (b) 与 phi=10.09299° 用的不是同一轮; (c) 归一化方式不同。")

    print()
    print("=" * 96)
    print("AR5  与 points.json 的对照 (为什么那边结果完全不同)")
    print("=" * 96)
    print("  %-14s %10s %14s %14s %16s %16s"
          % ("数据集", "N", "|p| 中位", "|p| std", "rp 范围", "rp(phi) 极差"))
    for tag, PP in [("pyjson.json", P), ("points.json", Q)]:
        rr = np.array([solve(PP, p)['rp'] for p in np.arange(0, 180, 2.0)])
        print("  %-14s %10d %14.9f %14.3e %16s %15.4f%%"
              % (tag, len(PP), np.median(np.linalg.norm(PP, axis=1)),
                 np.linalg.norm(PP, axis=1).std(),
                 "[%.6f,%.6f]" % (rr.min(), rr.max()),
                 100 * (rr.max() - rr.min()) / rr.mean()))
    print()
    print("  ⇒ pyjson.json 是完美球面 => rp 恒等于球半径, v3/phi 不可辨识,")
    print("     C ~ 0, 支撑点随机 (球面上任何 3 个点都可定出同一个圆)。")
    print("     所以那份结果【不能用来验证 v3 的收敛性】——目标函数在此退化为常数。")


if __name__ == "__main__":
    main()
