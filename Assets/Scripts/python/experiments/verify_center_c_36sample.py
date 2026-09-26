# -*- coding: utf-8 -*-
"""AE: 圆心 C 引入 sxxx 后的 36 点采样 —— 验证三条预期。

预期 (用户):
   ① rp 量级落到 O(1), 不再是 ~99
   ② v3 方向仍为 (0,0,1)  (饱和区, d2 定死)
   ③ φ* 仍 ≈ 0.132°, 迭代仍 ≤4 步, G'(φ*) << 1

实现: C = (centroid · v3) · v3   [方案 1]
      sxxx 里 Ap = (point - C) - vcs,  v1/v2 = C + pro ± dir*a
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
COS_A = math.cos(math.radians(D2))
THETA2 = math.radians(17.975500)
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
JJ = int(360 / D2)
S_IDX = [i for i in range(JJ) if (i * D2) != 0 and (i * D2) != 90]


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
    s, c = math.sin(theta), math.cos(theta)
    Yc = Y / s
    a = math.atan(Yc)
    return np.array([a, Y, Yc * c]), np.array([-a, Y, -Yc * c])


def dn_points(P, s_list, v3):
    """dn 的当前写法 (逐坐标乘 v3.x / v3.z)"""
    out = []
    for sv in s_list:
        q = np.empty_like(P)
        q[:, 0] = P[:, 0] * sv * v3[0]
        q[:, 1] = P[:, 1] * sv
        q[:, 2] = P[:, 2] * sv * v3[2]
        out.append(q)
    return out


def sector_dirs(v3, jj=JJ):
    cs = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    if np.dot(cs, cs) < 1e-6:
        cs = np.cross(v3, np.array([0.0, 0.0, 1.0]))
    cs = cs / np.linalg.norm(cs)
    e2 = np.cross(v3, cs)
    return np.array([math.cos(math.radians(i * D2)) * cs + math.sin(math.radians(i * D2)) * e2
                     for i in range(jj)])


def estimate_center(pts, v3, mode=1):
    """mode 1: 质心在 v3 上的投影;  mode 2: 所有点轴向坐标的平均"""
    allp = np.vstack(pts)
    if mode == 1:
        cen = allp.mean(axis=0)
        c = float(cen @ v3)
    else:
        c = float((allp @ v3).mean())
    return c * v3


def rp_of_phi(P, phi_deg, C_mode=0, smooth=False):
    """完整链路。C_mode: 0=不加C(原点)  1=方案1  2=方案2"""
    ph = math.radians(phi_deg)
    v3 = np.array([math.sin(ph), 0.0, math.cos(ph)])
    s_list = [math.tan(math.radians(i * D2)) for i in S_IDX]
    pts = dn_points(P, s_list, v3)
    us = sector_dirs(v3)

    if C_mode == 0:
        C = np.zeros(3)
    else:
        C = estimate_center(pts, v3, mode=C_mode)

    prmax = np.zeros(JJ)
    for k, i in enumerate(S_IDX):
        u = us[i]
        A = (pts[k] - C) - u
        pr = (A @ u)[:, None] * u
        prmax[i] = float(np.linalg.norm(A - pr, axis=1).max())
    if smooth:
        ps = prmax.copy()
        for i in range(JJ):
            ps[i] = (prmax[(i - 1) % JJ] + prmax[i] + prmax[(i + 1) % JJ]) / 3.0
        prmax = ps
    return float(prmax.max()), prmax, C


def v3_from_rp(rp):
    c1, c2 = th2(THETA2, math.pi * rp * SIN_A)
    d = c1 - c2
    return d / np.linalg.norm(d)


def phi_of(v3):
    return math.degrees(math.atan2(v3[0], v3[2]))


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def main():
    P = load_points()
    phis = np.arange(0, 360, 10.0)

    print("=" * 96)
    print("AE0  先看 C 本身有多大 (它是 rp 虚高的来源吗)")
    print("=" * 96)
    for ph in [0.0, 90.0, 180.0]:
        v3 = np.array([math.sin(math.radians(ph)), 0.0, math.cos(math.radians(ph))])
        s_list = [math.tan(math.radians(i * D2)) for i in S_IDX]
        pts = dn_points(P, s_list, v3)
        allp = np.vstack(pts)
        cen = allp.mean(axis=0)
        c1 = float(cen @ v3)
        c2 = float((allp @ v3).mean())
        print("  φ=%6.1f : 质心 = [%12.6f, %12.6f, %12.6f]" % (ph, cen[0], cen[1], cen[2]))
        print("          质心·v3 = %.9f   (方案1 的 c)" % c1)
        print("          轴向坐标均值 = %.9f   (方案2 的 c)" % c2)
        print("          point1s 的 |p| 中位 = %.6f, max = %.6f"
              % (np.median(np.linalg.norm(allp, axis=1)), np.linalg.norm(allp, axis=1).max()))
    print()
    print("  => dn 把点乘了 tan(i·d2) (i=2 时 99.9988), 所以 point1s 整体在 ~100 量级,")
    print("     质心自然也在 ~100 量级。C 把点云整体搬回原点附近 => rp 应回到 O(1)。")

    # ─────────────────────────────────────────────────────────
    for mode, tag in [(0, "C = 0 (原实现)"), (1, "C = 质心·v3 (方案1)"), (2, "C = 轴向均值 (方案2)")]:
        print()
        print("=" * 96)
        print("AE1  rp(φ) 36 点采样 —— %s" % tag)
        print("=" * 96)
        rps = []
        for ph in phis:
            r, _, _ = rp_of_phi(P, ph, C_mode=mode)
            rps.append(r)
        rps = np.array(rps)
        med = np.median(rps)
        print("  %8s %18s %14s" % ("φ(deg)", "rp(φ)", "rp/rp_med"))
        for ph, r in zip(phis, rps):
            print("  %8.1f %18.9f %14.6f" % (ph, r, r / med))
        print()
        print("  统计: min %.9f  中位 %.9f  max %.9f   max/min = %.6f"
              % (rps.min(), med, rps.max(), rps.max() / rps.min()))
        print("        std/mean = %.6f" % (rps.std() / rps.mean()))
        d = np.diff(rps)
        print("  相邻差: min %+.6f max %+.6f   符号变化 %d 次"
              % (d.min(), d.max(), int(np.sum(np.diff(np.sign(d)) != 0))))
        print("  周期 180° 成立? %s"
              % np.allclose(rps[:18], rps[18:], rtol=1e-9, atol=1e-12))
        print("  单调? %s   平台? 最小|差| = %.3e   局部极大 %d 个, 极小 %d 个"
              % ("是" if np.all(d > 0) or np.all(d < 0) else "否", np.abs(d).min(),
                 int(np.sum((d[:-1] > 0) & (d[1:] < 0))), int(np.sum((d[:-1] < 0) & (d[1:] > 0)))))

        # G(φ)
        phi_next = np.array([phi_of(v3_from_rp(r)) for r in rps]) % 360.0
        f = np.array([angdiff(pn, ph) for ph, pn in zip(phis, phi_next)])
        roots = []
        for i in range(len(phis) - 1):
            if f[i] * f[i + 1] < 0:
                t = f[i] / (f[i] - f[i + 1])
                roots.append(phis[i] + t * 10.0)
        print()
        print("  G(φ) 分析: φ_next 范围 [%.6f, %.6f] deg"
              % (phi_next.min(), phi_next.max()))
        print("  Δ=φ_next-φ 范围 [%.4f, %.4f] deg" % (f.min(), f.max()))
        print("  含不动点的区间: %s" % ["%.0f~%.0f" % (phis[i], phis[i + 1])
                                        for i in range(len(phis) - 1) if f[i] * f[i + 1] < 0])
        print("  估计不动点 φ* = %s" % ["%.4f" % r for r in roots])

        def G(ph):
            r, _, _ = rp_of_phi(P, ph, C_mode=mode)
            return phi_of(v3_from_rp(r))
        for r0 in roots:
            h = 0.5
            gp = (angdiff(G(r0 + h), r0) - angdiff(G(r0 - h), r0)) / (2 * h)
            print("    φ*=%.4f : G' = %+.6f  |G'| = %.6f  => %s"
                  % (r0, gp, abs(gp), "收缩" if abs(gp) < 1 else "发散"))

        # 迭代轨迹
        print()
        print("  迭代轨迹 (damping=1.0):")
        for phi0 in [0.0, 90.0, 180.0, 270.0]:
            ph = phi0
            tr = []
            for _ in range(30):
                r, _, _ = rp_of_phi(P, ph, C_mode=mode)
                pn = phi_of(v3_from_rp(r))
                tr.append((ph, r))
                ph = pn % 360.0
                if abs(angdiff(ph, tr[-1][0])) < 0.01:
                    break
            print("    起点 %6.1f: %s  -> φ=%.4f  (rp=%.6f)  %d 步"
                  % (phi0, " -> ".join("%.3f" % t[0] for t in tr[:6]), ph, tr[-1][1], len(tr)))

    # ─────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("AE2  三条预期的核验")
    print("=" * 96)
    rp0, _, _ = rp_of_phi(P, 0.1322, C_mode=0)
    rp1, _, C1 = rp_of_phi(P, 0.1322, C_mode=1)
    rp2, _, C2 = rp_of_phi(P, 0.1322, C_mode=2)
    print("  在 φ = 0.1322° (= 上一轮的 φ*) 处:")
    print("    C = 0         -> rp = %.9f" % rp0)
    print("    方案1         -> rp = %.9f   (C = [%+.6f, %+.6f, %+.6f])" % (rp1, *C1))
    print("    方案2         -> rp = %.9f   (C = [%+.6f, %+.6f, %+.6f])" % (rp2, *C2))
    print()
    print("  ① rp 量级:      %s  (期望 O(1))" % ("满足" if rp1 < 10 else "不满足"))
    v3n = v3_from_rp(rp1)
    print("  ② v3 方向:      φ_next = %.6f deg  %s"
          % (phi_of(v3n), "(期望 ≈0.132°)"))
    print("  ③ 迭代:         见上表")
    print()
    print("  变化倍数: rp(原点) / rp(方案1) = %.6f" % (rp0 / rp1))


if __name__ == "__main__":
    main()
