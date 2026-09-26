# -*- coding: utf-8 -*-
"""AQ: 在 pyjson.json 上重算 —— 复现用户给的 (v3, C, rp, phi, 支撑点)。

用户给的:
    v3 = (0.18, 0.00, 0.98)
    C  = (0.00, 0.00, 0.00)
    rp = 1.199821
    phi = 10.09299 deg
    支撑点 = [132, 172, 55]

注意: pyjson.json 的元素是 dict {"x":..,"y":..,"z":..}, 不是三元数组。
      直接用 np.array(json.load(...)) 会 TypeError —— 这就是我上一轮提醒的加载器问题。
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2_DEG = 44.7135272767
SIN_A = math.sin(math.radians(D2_DEG))
PYJSON = r"C:\Users\23128\My project (2)\Assets\Resources\pyjson.json"
PTS_OLD = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"

# 用户的基准
U_V3 = np.array([0.18, 0.00, 0.98])
U_C = np.array([0.00, 0.00, 0.00])
U_RP = 1.199821
U_PHI = 10.09299
U_SUP = [132, 172, 55]


def load_any(path):
    """同时支持 [ [x,y,z], ... ] 与 [ {x,y,z}, ... ] 两种格式"""
    raw = json.load(open(path, encoding="utf-8"))
    if isinstance(raw, dict):
        for k in ("points", "vertices", "data"):
            if k in raw:
                raw = raw[k]
                break
    out = []
    for r in raw:
        if isinstance(r, dict):
            out.append([r["x"], r["y"], r["z"]])
        else:
            out.append(list(r))
    return np.array(out, dtype=np.float64)


def welzl_np(P2d):
    def c2(p, q):
        c = (p + q) / 2
        return c, float(np.linalg.norm(p - q) / 2), [tuple(p), tuple(q)]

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
    ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v3, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    return v3, e1, e2


def solve(P, phi_deg, d2_deg=D2_DEG):
    v3, e1, e2 = basis(phi_deg)
    P2d = np.stack([P @ e1, P @ e2], axis=1)
    C2, r, sup = welzl_np(P2d)
    C3 = C2[0] * e1 + C2[1] * e2
    return dict(v3=v3, e1=e1, e2=e2, P2d=P2d, C2=C2, C3=C3, rp=r, sup=sup)


def main():
    P = load_any(PYJSON)
    print("=" * 96)
    print("AQ0  数据核对")
    print("=" * 96)
    print("  pyjson.json: N = %d, 元素是 dict -> 需要特殊解析" % len(P))
    print("  |p| min %.9f 中位 %.9f max %.9f"
          % (np.linalg.norm(P, axis=1).min(), np.median(np.linalg.norm(P, axis=1)),
             np.linalg.norm(P, axis=1).max()))
    print("  质心 = [%+.12f, %+.12f, %+.12f]" % tuple(P.mean(axis=0)))
    print("  与 points.json 是否同一份数据: ", end="")
    try:
        Q = load_any(PTS_OLD)
        same = (Q.shape == P.shape) and np.allclose(Q, P)
        print(same)
        if not same:
            print("    points.json 质心 = [%+.12f, %+.12f, %+.12f]" % tuple(Q.mean(axis=0)))
            print("    |p| 中位 %.9f vs %.9f"
                  % (np.median(np.linalg.norm(Q, axis=1)), np.median(np.linalg.norm(P, axis=1))))
    except Exception as e:
        print("读取失败", e)

    print()
    print("=" * 96)
    print("AQ1  用户给的 phi = %.5f° 处的解" % U_PHI)
    print("=" * 96)
    s = solve(P, U_PHI)
    print("  v3          = [%+.12f, %+.12f, %+.12f]" % tuple(s['v3']))
    print("  用户给的 v3 = [%+.12f, %+.12f, %+.12f]  (未归一化: %.9f)"
          % (U_V3[0], U_V3[1], U_V3[2], np.linalg.norm(U_V3)))
    print("  归一化后    = [%+.12f, %+.12f, %+.12f]" % tuple(U_V3 / np.linalg.norm(U_V3)))
    print()
    print("  C2 (2D)     = (%+.12f, %+.12f)" % tuple(s['C2']))
    print("  C  (3D)     = [%+.12f, %+.12f, %+.12f]" % tuple(s['C3']))
    print("  用户给的 C  = [%+.12f, %+.12f, %+.12f]" % tuple(U_C))
    print("  |C| 我的 = %.9f   用户 = %.9f" % (np.linalg.norm(s['C3']), np.linalg.norm(U_C)))
    print()
    print("  rp          = %.12f" % s['rp'])
    print("  用户给的 rp = %.12f   差 %.3e" % (U_RP, abs(s['rp'] - U_RP)))
    print("  支撑点      = %s" % s['sup'])
    print("  用户给的    = %s" % U_SUP)

    print()
    print("=" * 96)
    print("AQ2  在 pyjson 上扫 phi, 找 rp 最小点 (P5 的最优 phi*)")
    print("=" * 96)
    best = None
    for ph in np.arange(0, 180, 0.25):
        s2 = solve(P, ph)
        if best is None or s2['rp'] < best[0]:
            best = (s2['rp'], ph, s2['sup'], s2['C3'])
    print("  min rp = %.12f  在 phi = %.4f deg" % (best[0], best[1]))
    print("  支撑点 = %s" % best[2])
    print("  C(3D)  = [%+.12f, %+.12f, %+.12f]" % tuple(best[3]))
    print()
    print("  用户给的: rp = %.6f 在 phi = %.5f deg" % (U_RP, U_PHI))
    print("  差: drp = %.6f, dphi = %.4f deg" % (abs(U_RP - best[0]), abs(U_PHI - best[1])))

    print()
    print("=" * 96)
    print("AQ3  哪个 phi 给出 rp = %.6f ?" % U_RP)
    print("=" * 96)
    rs = np.array([solve(P, ph)['rp'] for ph in np.arange(0, 180, 0.25)])
    phs = np.arange(0, 180, 0.25)
    print("  rp(phi) 范围   = [%.9f, %.9f]" % (rs.min(), rs.max()))
    print("  rp(10.09299°)  = %.9f" % solve(P, U_PHI)['rp'])
    print("  rp(0.1322°)    = %.9f" % solve(P, 0.1322)['rp'])
    hits = phs[np.abs(rs - U_RP) < 1e-4]
    print("  与 %.6f 相差 <1e-4 的 phi: %s" % (U_RP, hits[:12].tolist()))
    print("  与 %.6f 相差 <1e-3 的 phi 个数: %d" % (U_RP, int(np.sum(np.abs(rs - U_RP) < 1e-3))))

    print()
    print("=" * 96)
    print("AQ4  v3 的 x/z = %.5f -> phi = %.5f deg" % (0.18 / 0.98, math.degrees(math.atan2(0.18, 0.98))))
    print("=" * 96)
    print("  用户给的 v3 = (0.18, 0.00, 0.98), 未归一化, |v3| = %.9f" % np.linalg.norm(U_V3))
    print("  归一化 -> phi = %.5f deg" % math.degrees(math.atan2(0.18, 0.98)))
    print("  而用户写的 phi = %.5f deg  => tan(phi) = %.9f, x/z = %.9f"
          % (U_PHI, math.tan(math.radians(U_PHI)), math.tan(math.radians(U_PHI))))
    print("  两者差 %.5f deg" % abs(math.degrees(math.atan2(0.18, 0.98)) - U_PHI))

    print()
    print("=" * 96)
    print("AQ5  C = (0,0,0) 意味着什么")
    print("=" * 96)
    s = solve(P, U_PHI)
    rho0 = np.linalg.norm(s['P2d'], axis=1)
    print("  若 C⊥ = 0 (即 C = 原点), 则 rp = max rho = max|P2d|")
    print("    实测 max|P2d| = %.12f" % rho0.max())
    print("    而 Welzl 的 rp = %.12f, C⊥ = (%+.9f, %+.9f)"
          % (s['rp'], s['C2'][0], s['C2'][1]))
    print("    => C⊥ 非零时 rp 比 C⊥=0 小 %.4f%%"
          % (100 * (rho0.max() - s['rp']) / rho0.max()))
    print()
    print("  所以用户给的 C = (0,0,0) 与 rp = 1.199821 的【组合】在 Welzl 下不成立 ——")
    print("  除非那个 rp 是用 C⊥=0 算的 (即 max|P2d|), 但那样 rp 应 = %.6f" % rho0.max())
    print()
    print("  验证: 用 C⊥ = 0 时 rp = max|P2d| = %.12f" % rho0.max())
    for ph in [0.1322, U_PHI, 45.0, 90.0]:
        s3 = solve(P, ph)
        print("    phi=%9.5f  C⊥=0 的 rp = %12.9f   Welzl 的 rp = %12.9f   收益 %.4f%%"
              % (ph, np.linalg.norm(s3['P2d'], axis=1).max(), s3['rp'],
                 100 * (np.linalg.norm(s3['P2d'], axis=1).max() - s3['rp'])
                 / np.linalg.norm(s3['P2d'], axis=1).max()))


if __name__ == "__main__":
    main()
