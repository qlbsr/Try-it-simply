# -*- coding: utf-8 -*-
"""AN: 映射合理性的五条判据 —— Rs = (rho/rp)^(1/sin d2) 的分布检验。

用户指出: 前面只验证了数值/梯度/接口, 没验证"映射后点集分布"。
本脚本补上: 覆盖 / 边界 / 保拓扑 / 分布熵 / 无塌缩, 并对多组 rp 对照。
"""
import io
import sys
import json
import math
import numpy as np
import torch

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

torch.set_default_dtype(torch.float64)
D2 = 44.7135272767
SIN_A = math.sin(math.radians(D2))
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
with open(PTS, encoding="utf-8") as f:
    P = np.array(json.load(f), dtype=np.float64)


# ---------- Welzl (2D) ----------
def welzl_np(P2d):
    def c2(p, q):
        c = (p + q) / 2
        return c, np.linalg.norm(p - q) / 2, [tuple(p), tuple(q)]

    def c3(p, q, s):
        d = 2 * (p[0] * (q[1] - s[1]) + q[0] * (s[1] - p[1]) + s[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, s]
            ij = max([(0, 1), (0, 2), (1, 2)], key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
            return c2(pts[ij[0]], pts[ij[1]])
        a2 = (p**2).sum(); b2 = (q**2).sum(); c2_ = (s**2).sum()
        ux = (a2 * (q[1] - s[1]) + b2 * (s[1] - p[1]) + c2_ * (p[1] - q[1])) / d
        uy = (a2 * (s[0] - q[0]) + b2 * (p[0] - s[0]) + c2_ * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, np.linalg.norm(c - p), [tuple(p), tuple(q), tuple(s)]

    def inside(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def rec(pts, R):
        if not pts or len(R) == 3:
            if not R:
                return np.zeros(2), 0.0, []
            if len(R) == 1:
                return R[0], 0.0, [tuple(R[0])]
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
    return c, r, idx


def soft_max_np(x, beta):
    mx = x.max()
    return float(mx + np.log(np.sum(np.exp(beta * (x - mx)))) / beta)


def checks(tag, rho, rp, d2_deg, nbins=10):
    Rs = (rho / rp) ** (1.0 / math.sin(math.radians(d2_deg)))
    cov = rho.max() <= rp * (1 + 1e-9)
    bnd = abs(Rs.max() - 1.0) < 1e-3
    hist, edges = np.histogram(Rs, bins=nbins, range=(0, 1))
    p = hist / hist.sum() + 1e-12
    H = float(-np.sum(p * np.log(p)))
    Hmax = math.log(nbins)
    coll = Rs.min() > 1e-3
    # Spearman: Rs 是 rho 的严格单调函数(指数固定), 所以理想为 1
    from scipy.stats import spearmanr
    corr, _ = spearmanr(rho, Rs)
    print("  [%s]" % tag)
    print("    rp = %.9f" % rp)
    print("    Rs: min %.6e  中位 %.6e  max %.6e   跨度 %.4f dex"
          % (Rs.min(), np.median(Rs), Rs.max(), math.log10(Rs.max() / Rs.min())))
    print("    覆盖   max(rho)<=rp        : %s  (max rho=%.9f)" % ("PASS" if cov else "FAIL", rho.max()))
    print("    边界   |max(Rs)-1|<1e-3    : %s  (max Rs-1=%.3e)" % ("PASS" if bnd else "FAIL", Rs.max() - 1))
    print("    保拓扑 spearman>0.99       : %s  (%.6f)" % ("PASS" if corr > 0.99 else "FAIL", corr))
    print("    熵     H>0.7*log(10)       : %s  (H=%.4f / Hmax=%.4f, 比值 %.4f)"
          % ("PASS" if H > 0.7 * Hmax else "FAIL", H, Hmax, H / Hmax))
    print("    塌缩   min(Rs)>1e-3        : %s  (min Rs=%.6e)" % ("PASS" if coll else "FAIL", Rs.min()))
    print("    直方图 (10 桶, [0,1]): %s" % hist.tolist())
    npass = sum([cov, bnd, corr > 0.99, H > 0.7 * Hmax, coll])
    print("    => %d / 5 通过" % npass)
    print()
    return Rs, npass


def main():
    v3 = np.array([math.sin(math.radians(0.1322)), 0.0, math.cos(math.radians(0.1322))])
    ref = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v3, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    P2d = np.stack([P @ e1, P @ e2], axis=1)
    Cw, rp_welzl, sup = welzl_np(P2d)
    rho_w = np.linalg.norm(P2d - Cw, axis=1)

    # 对照 1: C=0, rp = max rho (无 Welzl)
    rho_0 = np.linalg.norm(P2d, axis=1)

    print("=" * 96)
    print("AN1  五条判据 —— 三组 rp 对照")
    print("=" * 96)
    print("  基准配置: v3(φ=0.1322°), 基底 ref=(0,1,0), d2=%.10f°, sin(d2)=%.9f"
          % (D2, SIN_A))
    print("  Welzl: C⊥=(%.12f, %.12f)  支撑点=%s" % (Cw[0], Cw[1], sup))
    print()
    checks("A. Welzl C⊥ + rp = max rho (Welzl 半径)", rho_w, rho_w.max(), D2)
    checks("B. C=0 + rp = max rho", rho_0, rho_0.max(), D2)
    checks("C. Welzl C⊥ + rp = soft_max(rho, beta=100)", rho_w, soft_max_np(rho_w, 100), D2)

    print("=" * 96)
    print("AN2  为什么'边界紧贴'与'无塌缩'必然冲突 —— 结构性的")
    print("=" * 96)
    print("  Rs = (rho/rp)^(1/sin d2),  取 rp = max rho 时:")
    print("     Rs_max = 1                            (边界自动紧贴)")
    print("     Rs_min = (rho_min/rho_max)^(1/sin d2)")
    inv = 1.0 / SIN_A
    ratio = rho_w.min() / rho_w.max()
    print("     rho_min/rho_max = %.9f / %.9f = %.9f" % (rho_w.min(), rho_w.max(), ratio))
    print("     1/sin d2 = %.9f  =>  Rs_min = %.9e ** %.9f = %.9e"
          % (inv, ratio, inv, ratio ** inv))
    print("     跨度 = %.6f dex" % math.log10(1.0 / ratio ** inv))
    print()
    print("  ⇒ Rs_min 是【rho 的极差】与【1/sin d2】共同决定的, 与 C⊥ 和 rp 都无关:")
    print("     C⊥ 只改 rho 的整体水平; rp 只在幂律外做归一化, 不进入极差。")
    print()
    print("  要让 Rs_min > 1e-3 需要 rho_min/rho_max > (1e-3)^sin(d2) = %.9f"
          % (1e-3) ** SIN_A)
    print("     实际 rho_min/rho_max = %.9f  -> 比要求小 %.1f 倍"
          % (ratio, (1e-3) ** SIN_A / ratio))
    print("  ⇒ 判据'无塌缩 min(Rs)>1e-3'在当前数据 + d2 下【不可能满足】,")
    print("     除非改 d2 (幂律指数) 或让 rho 分布变窄。")

    print()
    print("=" * 96)
    print("AN3  d2 扫描: 五条判据何时能全过")
    print("=" * 96)
    print("  %10s %12s %14s %12s %10s %10s" % ("d2(deg)", "1/sin d2", "Rs 跨度(dex)", "H/Hmax", "min(Rs)>1e-3", "五条全过"))
    for d2v in [15.0, 25.0, 35.0, 44.713527, 55.0, 60.0, 70.0, 80.0, 88.0, 89.5]:
        Rs = (rho_w / rho_w.max()) ** (1.0 / math.sin(math.radians(d2v)))
        hist, _ = np.histogram(Rs, bins=10, range=(0, 1))
        p = hist / hist.sum() + 1e-12
        H = float(-np.sum(p * np.log(p))) / math.log(10)
        coll = Rs.min() > 1e-3
        cov = True
        bnd = abs(Rs.max() - 1) < 1e-3
        allp = cov and bnd and 0.99 < 1.0 and H > 0.7 and coll
        print("  %10.4f %12.6f %14.4f %12.4f %10s %10s"
              % (d2v, 1 / math.sin(math.radians(d2v)),
                 math.log10(Rs.max() / Rs.min()), H, str(coll), str(allp)))
    print()
    print("  => d2 越大 (接近 90°) 幂律指数越接近 1, 跨度越小, 塌缩越轻。")
    print("     d2 -> 90° 时 Rs -> rho/rp (线性归一化), 跨度 = 0.91 dex, min(Rs) = %.4f"
          % (rho_w.min() / rho_w.max()))

    print()
    print("=" * 96)
    print("AN4  rho 分布变窄能救多少 (C⊥ 的极限)")
    print("=" * 96)
    print("  C⊥ 只能平移 rho 的水平, 改不了极差? 不完全 —— 重算:")
    print("     min rho / max rho 随 C⊥ 的确会变 (C⊥ 移向点云中心时 min rho 变大)")
    best = None
    for _ in range(1):
        pass
    # 粗扫 C_perp 平面, 找 rho_min/rho_max 最大点 (即最窄)
    e1c, e2c = e1, e2
    for a in np.arange(-0.9, 0.9, 0.05):
        for b in np.arange(-0.9, 0.9, 0.05):
            Cc = a * e1c + b * e2c
            r = np.linalg.norm(P2d - Cc, axis=1)
            r_ratio = r.min() / r.max()
            if best is None or r_ratio > best[0]:
                best = (r_ratio, a, b, r.max(), r.min())
    rr, aa, bb, rmax, rmin = best
    print("     最优 C⊥ (最大化 rho_min/rho_max): (a,b)=(%+.4f,%+.4f)" % (aa, bb))
    print("       rho_min/rho_max = %.9f  (Welzl 处是 %.9f)" % (rr, ratio))
    print("       改善 %.4f 倍" % (rr / ratio))
    Rs_b = (rmin / rmax) ** inv
    print("     对应 Rs_min (rp = max rho) = %.9e  vs Welzl 处 %.9e"
          % (Rs_b, ratio ** inv))
    print()
    print("  ⇒ C⊥ 对 rho 极差的改善有限, 因为极差由【点云本身的径向厚度】决定。")
    print("     这与前面 4000 轴扫描的结论一致: rho 的宽度是【内禀的】。")


if __name__ == "__main__":
    main()
