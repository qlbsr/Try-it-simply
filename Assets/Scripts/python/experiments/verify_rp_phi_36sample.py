# -*- coding: utf-8 -*-
"""AD: 36 点采样 rp(phi) —— 判断一维定点迭代 φ_{n+1}=G(φ_n) 是否收缩。

链条 (按已达成的共识):
   v3_n -> dn(v3_n) -> point1s -> sxxx(v3_n) -> rp_n -> th2 反推 -> v3_{n+1}

本脚本对 36 个 φ 均匀采样, 给出:
   AD1  rp(φ) 曲线 + 形状诊断 (单调/折点/平台/多极值)
   AD2  G(φ) = φ(v3(rp(φ))) 曲线与导数, 判收缩
   AD3  实际迭代轨迹 (带/不带阻尼)
   AD4  滑动平均对 prmax 的影响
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


# ---------- dn(v3): 按用户当前写法 (逐坐标乘 v3.x / v3.z) ----------
def dn_points(P, s_list, v3):
    """point1s[i][k] = (P[k].x * s_i * v3.x,  P[k].y * s_i,  P[k].z * s_i * v3.z)"""
    out = []
    for sv in s_list:
        q = np.empty_like(P)
        q[:, 0] = P[:, 0] * sv * v3[0]
        q[:, 1] = P[:, 1] * sv
        q[:, 2] = P[:, 2] * sv * v3[2]
        out.append(q)
    return out


def sector_dirs(v3, jj=JJ):
    """vcsArray[i] = AngleAxis(i*d2, v3) * cs,  cs = normalize(cross(v3, up))"""
    cs = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    if np.dot(cs, cs) < 1e-6:
        cs = np.cross(v3, np.array([0.0, 0.0, 1.0]))
    cs = cs / np.linalg.norm(cs)
    e2 = np.cross(v3, cs)
    out = []
    for i in range(jj):
        t = math.radians(i * D2)
        out.append(math.cos(t) * cs + math.sin(t) * e2)
    return np.array(out)


def rp_of_phi(P, phi_deg, smooth=False, use_comp=True):
    """完整链路: v3(phi) -> dn -> sxxx -> rp"""
    ph = math.radians(phi_deg)
    v3 = np.array([math.sin(ph), 0.0, math.cos(ph)])
    s_list = [math.tan(math.radians(i * D2)) for i in range(JJ)
              if (i * D2) != 0 and (i * D2) != 90]
    pts = dn_points(P, s_list, v3) if use_comp else [P * sv for sv in s_list]
    us = sector_dirs(v3)

    prmax = np.zeros(JJ)
    s_idx = [i for i in range(JJ) if (i * D2) != 0 and (i * D2) != 90]
    for k, i in enumerate(s_idx):
        u = us[i]
        A = pts[k] - u
        pr = (A @ u)[:, None] * u
        prmax[i] = float(np.linalg.norm(A - pr, axis=1).max())
    if smooth:
        ps = prmax.copy()
        for i in range(JJ):
            ps[i] = (prmax[(i - 1) % JJ] + prmax[i] + prmax[(i + 1) % JJ]) / 3.0
        prmax = ps
    return float(prmax.max()), prmax


def v3_from_rp(rp):
    """th2 反推: H = pi*rp*sin d2, v3 = normalize(c1-c2)"""
    c1, c2 = th2(THETA2, math.pi * rp * SIN_A)
    d = c1 - c2
    return d / np.linalg.norm(d)


def phi_of(v3):
    return math.degrees(math.atan2(v3[0], v3[2]))


def angdiff(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


def main():
    P = load_points()
    print("=" * 96)
    print("AD1  36 点采样 rp(phi)")
    print("=" * 96)
    phis = np.arange(0, 360, 10.0)
    rps = []
    prmax_all = []
    for ph in phis:
        r, pm = rp_of_phi(P, ph)
        rps.append(r)
        prmax_all.append(pm)
    rps = np.array(rps)
    print("  %8s %16s %14s" % ("φ(deg)", "rp(φ)", "rp/rp_med"))
    med = np.median(rps)
    for ph, r in zip(phis, rps):
        print("  %8.1f %16.9f %14.6f" % (ph, r, r / med))
    print()
    print("  统计: min %.9f  中位 %.9f  max %.9f   max/min = %.6f"
          % (rps.min(), med, rps.max(), rps.max() / rps.min()))
    print("        std/mean = %.6f" % (rps.std() / rps.mean()))
    d = np.diff(rps)
    print("  相邻差: min %+.6f  max %+.6f   (符号变化次数 = %d)"
          % (d.min(), d.max(), int(np.sum(np.diff(np.sign(d)) != 0))))
    print()
    print("  形状诊断:")
    print("    · 单调? %s" % ("是" if np.all(d > 0) or np.all(d < 0) else "否"))
    print("    · 有平台(相邻差近 0)? 最小 |差| = %.3e" % np.abs(d).min())
    print("    · 极值点个数: %d 个局部极大, %d 个局部极小"
          % (int(np.sum((d[:-1] > 0) & (d[1:] < 0))), int(np.sum((d[:-1] < 0) & (d[1:] > 0)))))
    print()
    print("  曲线宽窄: rp 的极差 = %.6f, 相对幅度 = %.4f%%"
          % (rps.max() - rps.min(), 100 * (rps.max() - rps.min()) / med))

    print()
    print("=" * 96)
    print("AD2  G(φ) = φ(v3(rp(φ))) 与收缩性")
    print("=" * 96)
    phi_next = np.array([phi_of(v3_from_rp(r)) for r in rps]) % 360.0
    print("  %8s %16s %14s %14s" % ("φ(deg)", "rp(φ)", "φ_next(deg)", "Δ=φ_next-φ"))
    for ph, r, pn in zip(phis, rps, phi_next):
        print("  %8.1f %16.9f %14.6f %14.6f" % (ph, r, pn, angdiff(pn, ph)))
    print()
    print("  不动点: 解 angdiff(G(φ), φ) = 0")
    f = np.array([angdiff(pn, ph) for ph, pn in zip(phis, phi_next)])
    roots = []
    for i in range(len(phis) - 1):
        if f[i] * f[i + 1] < 0:
            t = f[i] / (f[i] - f[i + 1])
            roots.append(phis[i] + t * 10.0)
    print("  变号区间 (含不动点): %s" % ["%.1f~%.1f" % (phis[i], phis[i + 1])
                                        for i in range(len(phis) - 1) if f[i] * f[i + 1] < 0])
    print("  线性插值估计不动点 φ* = %s" % ["%.4f" % r for r in roots])
    print()
    if roots:
        # 数值导数
        def G(ph):
            r, _ = rp_of_phi(P, ph)
            return phi_of(v3_from_rp(r))
        print("  在候选不动点处的导数 G'(φ*) (中心差分):")
        for r0 in roots:
            h = 0.5
            gp = (angdiff(G(r0 + h), r0) - angdiff(G(r0 - h), r0)) / (2 * h)
            print("    φ* = %.4f :  G' = %+.6f   |G'| = %.6f  => %s"
                  % (r0, gp, abs(gp), "收缩, 直接迭代收敛" if abs(gp) < 1 else "发散/震荡"))
    print()
    print("  全局: |Δφ| 的最大值 = %.4f deg  => 一步最多移动这么多" % np.abs(f).max())

    print()
    print("=" * 96)
    print("AD3  实际迭代轨迹")
    print("=" * 96)
    def run(phi0, damping, maxit=60, tolV=0.1, tolR=1e-4, smooth=False):
        ph = phi0
        rp_prev = None
        trace = []
        for n in range(maxit):
            r, _ = rp_of_phi(P, ph, smooth=smooth)
            if not math.isfinite(r) or r < 1e-8:
                break
            pn = phi_of(v3_from_rp(r))
            step = angdiff(pn, ph)
            ph_new = (ph + damping * step) % 360.0
            trace.append((n, ph, r, pn, step))
            okV = abs(angdiff(ph_new, ph)) < tolV
            okR = rp_prev is not None and abs(r - rp_prev) < tolR * max(rp_prev, 1e-6)
            ph = ph_new
            if okV and okR:
                break
            rp_prev = r
        return trace, ph

    for tag, damping, smooth in [("damping=1.0 (裸迭代)", 1.0, False),
                                 ("damping=0.5", 0.5, False),
                                 ("damping=0.3", 0.3, False),
                                 ("damping=0.5 + prmax 滑动平均", 0.5, True)]:
        print("  --- %s ---" % tag)
        for phi0 in [0.0, 90.0, 180.0, 270.0]:
            tr, phf = run(phi0, damping, smooth=smooth)
            tail = " -> ".join("%.3f" % t[1] for t in tr[:8])
            conv = len(tr) < 60
            print("    起点 %6.1f: %s%s   %d 步 -> φ=%.4f  %s"
                  % (phi0, tail, " ..." if len(tr) > 8 else "", len(tr), phf,
                     "收敛" if conv else "未收敛(达上限)"))
        print()

    print()
    print("=" * 96)
    print("AD4  滑动平均对 prmax 的影响 (取 φ = 100° 为例)")
    print("=" * 96)
    _, pm_raw = rp_of_phi(P, 100.0, smooth=False)
    _, pm_sm = rp_of_phi(P, 100.0, smooth=True)
    print("  %4s %18s %18s %14s" % ("i", "prmax 原始", "prmax 3点平均", "变化"))
    for i in range(JJ):
        if (i * D2) == 0 or (i * D2) == 90:
            continue
        print("  %4d %18.9f %18.9f %+14.6f" % (i, pm_raw[i], pm_sm[i], pm_sm[i] - pm_raw[i]))
    print()
    print("  max(prmax): 原始 %.9f  平滑后 %.9f  差 %+.6f"
          % (pm_raw.max(), pm_sm.max(), pm_sm.max() - pm_raw.max()))
    print("  注意: 平滑会把 max 拉【低】(平均必然 < max 除非全相等), 所以会破坏覆盖。")


if __name__ == "__main__":
    main()
