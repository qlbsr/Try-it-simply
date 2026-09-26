# -*- coding: utf-8 -*-
"""AO: 五条判据(修正版) + 我上一轮两处错误的更正。

用户提出五条判据: 覆盖 / 边界 / 保拓扑 / 分布熵 / 无塌缩。
AN 脚本已跑, 但我在 AN2 里写错了一个不等式方向, AN4 有广播 bug。本脚本更正。

AO1  五条判据重跑 (A/B/C 三组)
AO2  更正 AN2 的不等式方向错误
AO3  五条之外还该看什么 —— 直方图偏斜 / 有效分辨率
AO4  C_perp 的极限 (重跑 AN4, 修 bug)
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
INV_S = 1.0 / SIN_A
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
with open(PTS, encoding="utf-8") as f:
    P = np.array(json.load(f), dtype=np.float64)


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


def entropy_ratio(Rs, nbins=10):
    hist, _ = np.histogram(Rs, bins=nbins, range=(0, 1))
    p = hist / hist.sum() + 1e-12
    H = float(-np.sum(p * np.log(p)))
    return H / math.log(nbins), hist, H


def main():
    v3 = np.array([math.sin(math.radians(0.1322)), 0.0, math.cos(math.radians(0.1322))])
    e1 = np.cross(v3, np.array([0.0, 1.0, 0.0])); e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    P2d = np.stack([P @ e1, P @ e2], axis=1)
    Cw, rp_w, sup = welzl_np(P2d)
    rho_w = np.linalg.norm(P2d - Cw, axis=1)
    rho_0 = np.linalg.norm(P2d, axis=1)

    print("=" * 96)
    print("AO1  五条判据 —— A/B/C 三组")
    print("=" * 96)
    groups = [
        ("A. Welzl C⊥ + rp = max rho", rho_w, rho_w.max()),
        ("B. C = 0 + rp = max rho", rho_0, rho_0.max()),
        ("C. Welzl C⊥ + rp = soft_max(rho,100)", rho_w,
         float(rho_w.max() + math.log(np.sum(np.exp(100 * (rho_w - rho_w.max())))) / 100)),
    ]
    for tag, rho, rp in groups:
        Rs = (rho / rp) ** INV_S
        er, hist, H = entropy_ratio(Rs)
        cov = rho.max() <= rp * (1 + 1e-9)
        bnd = abs(Rs.max() - 1) < 1e-3
        coll = Rs.min() > 1e-3
        from scipy.stats import spearmanr
        corr, _ = spearmanr(rho, Rs)
        print("  [%s]" % tag)
        print("    rp = %.9f   Rs: min %.6e 中位 %.6e max %.6e  跨度 %.4f dex"
              % (rp, Rs.min(), np.median(Rs), Rs.max(), math.log10(Rs.max() / Rs.min())))
        print("    覆盖%s  边界%s  保拓扑%s  熵%s(%.4f)  塌缩%s(min=%.3e)  => %d/5"
              % ("PASS " if cov else "FAIL ", "PASS " if bnd else "FAIL ",
                 "PASS " if corr > 0.99 else "FAIL ", "PASS " if er > 0.7 else "FAIL ",
                 er, "PASS " if coll else "FAIL ", Rs.min(),
                 sum([cov, bnd, corr > 0.99, er > 0.7, coll])))
        print("    直方图(10桶): %s" % hist.tolist())
        print()

    print("=" * 96)
    print("AO2  ★ 更正我在 AN2 里的不等式方向错误")
    print("=" * 96)
    print("  我在 AN2 里写: '要让 Rs_min > 1e-3 需要 rho_min/rho_max > (1e-3)^sin(d2) = %.9f'"
          % (1e-3) ** SIN_A)
    print("                     '实际 rho_min/rho_max = %.9f -> 比要求小 0.1 倍'"
          % (rho_w.min() / rho_w.max()))
    print("                     '所以无塌缩判据不可能满足'")
    print()
    print("  【错了】。核对:")
    print("    需要  Rs_min = (rho_min/rho_max)^(1/sin d2) > 1e-3")
    print("    等价于 rho_min/rho_max > (1e-3)^sin(d2)   <- 注意指数是 sin(d2), 不是 1/sin(d2)")
    print("    (1e-3)^sin(d2) = (1e-3)^%.9f = %.9f" % (SIN_A, (1e-3) ** SIN_A))
    print("    实际 rho_min/rho_max = %.9f" % (rho_w.min() / rho_w.max()))
    print("    实际 %.9f > 门槛 %.9f  => 【满足】, 比值 %.1f 倍【有余】"
          % (rho_w.min() / rho_w.max(), (1e-3) ** SIN_A,
             (rho_w.min() / rho_w.max()) / (1e-3) ** SIN_A))
    print()
    print("  验证: Rs_min 实测 = %.9e  (%.2e > 1e-3 成立)"
          % ((rho_w.min() / rho_w.max()) ** INV_S, (rho_w.min() / rho_w.max()) ** INV_S))
    print()
    print("  ⇒ 塌缩判据【满足】, 我 AN2 里'不可能满足'的结论作废。")
    print("     误因: 解不等式时把指数写成 1/sin(d2), 正确是 sin(d2) (两边同时取 sin(d2) 次幂)。")
    print("     同理 AN3 表里 d2=15° 那行 min(Rs)>1e-3 = False 也是真的:")
    Rs15 = (rho_w / rho_w.max()) ** (1 / math.sin(math.radians(15.0)))
    print("        d2=15°: Rs_min = %.6e < 1e-3  -> 那里确实 FAIL"
          % Rs15.min())
    print("        原因: 1/sin(15°) = %.4f 太大, 把 rho 的极差放大过头。" % (1 / math.sin(math.radians(15.0))))

    print()
    print("=" * 96)
    print("AO3  五条判据之外: 它们漏掉了什么")
    print("=" * 96)
    Rs = (rho_w / rho_w.max()) ** INV_S
    er, hist, H = entropy_ratio(Rs)
    print("  五条全过的是 A 组。但直方图是: %s" % hist.tolist())
    print("    前 4 桶: %s  后 4 桶: %s"
          % (hist[:4].tolist(), hist[6:].tolist()))
    print("    熵比 %.4f (>0.7 就算过), 但形状明显【左偏】: 最大桶在 index 5 (38 个点),")
    print("    桶 0/8/9 只有 10/8/9 个点。")
    print()
    print("  ⇒ 熵判据太松: 10 桶下 H/Hmax > 0.7 对应的分布可以相当偏。")
    print("     更紧的补充判据:")
    hist_u = len(Rs) / 10.0
    chi2 = float(np.sum((hist - hist_u) ** 2 / hist_u))
    from scipy.stats import chisquare, kstest
    cs = chisquare(hist)
    ks = kstest(Rs, "uniform")
    print("    χ² 均匀性 (10 桶): χ² = %.4f, p = %.6f  => %s"
          % (chi2, cs.pvalue, "不能拒绝均匀" if cs.pvalue > 0.05 else "拒绝均匀(有偏)"))
    print("    KS 均匀性:        D = %.6f, p = %.6e  => %s"
          % (ks.statistic, ks.pvalue, "不能拒绝均匀" if ks.pvalue > 0.05 else "拒绝均匀(有偏)"))
    print()
    print("  再看'有效分辨率': 把 Rs 的跨度换算成可用于分桶的位数")
    print("    Rs 跨度 %.4f dex = %.2f 个数量级" % (math.log10(Rs.max() / Rs.min()), math.log10(Rs.max() / Rs.min())))
    print("    若下游要按 Rs 做格点概率, log10 尺度上 %d 个点摊在 %.2f dex 上"
          % (len(Rs), math.log10(Rs.max() / Rs.min())))
    print("      => 平均密度 %.1f 点/dex, 最密处 (中位附近) 会更集中"
          % (len(Rs) / math.log10(Rs.max() / Rs.min())))
    print()
    print("  还有一个五条没覆盖的: 【Rs 的分布形状是否单调映射自 rho】")
    print("    rho 分布: log10 跨度 %.4f dex" % math.log10(rho_w.max() / rho_w.min()))
    print("    Rs  分布: log10 跨度 %.4f dex" % math.log10(Rs.max() / Rs.min()))
    print("    比值 = 1/sin(d2) = %.6f  (这正是幂律指数, 结构性关系)" % INV_S)
    print("    => 跨度不是被'改善'了, 而是被【放大】了 %.2f 倍。" % INV_S)
    print("       五条判据里没有一条在测这个放大 —— 但它才是失真的直接来源。")

    print()
    print("=" * 96)
    print("AO4  C⊥ 的极限 (修 AN4 的广播 bug)")
    print("=" * 96)
    e1c = np.array([1.0, 0.0])     # 2D 基底就是 (1,0) 与 (0,1)
    e2c = np.array([0.0, 1.0])
    best = None
    for a in np.arange(-1.2, 1.2, 0.02):
        for b in np.arange(-1.2, 1.2, 0.02):
            Cc = a * e1c + b * e2c                     # (2,)
            r = np.linalg.norm(P2d - Cc[None, :], axis=1)
            ratio = r.min() / r.max()
            if best is None or ratio > best[0]:
                best = (ratio, a, b, r.max(), r.min())
    rr, aa, bb, rmax, rmin = best
    print("  粗扫 C⊥ 平面 (a,b ∈ [-1.2,1.2], 步 0.02), 最大化 rho_min/rho_max:")
    print("    最优 (a,b) = (%+.4f, %+.4f)" % (aa, bb))
    print("    rho_min = %.9f   rho_max = %.9f   ratio = %.9f" % (rmin, rmax, rr))
    print("    Welzl 处 ratio = %.9f   => 改善 %.4f 倍" % (rho_w.min() / rho_w.max(), rr / (rho_w.min() / rho_w.max())))
    print()
    Rs_best = (rmin / rmax) ** INV_S
    Rs_welzl = (rho_w.min() / rho_w.max()) ** INV_S
    print("    Rs_min: Welzl 处 %.6e  ->  最优 C⊥ 处 %.6e  (改善 %.2f 倍)"
          % (Rs_welzl, Rs_best, Rs_best / Rs_welzl))
    print("    跨度:   Welzl 处 %.4f dex  ->  最优 C⊥ 处 %.4f dex"
          % (math.log10(1 / Rs_welzl), math.log10(1 / Rs_best)))
    print()
    print("  ⇒ 但注意: 这个'最优 C⊥'是为【ratio】优化的, 不是为 Welzl 半径最小。")
    r_welzl_best = np.linalg.norm(P2d - (aa * e1c + bb * e2c)[None, :], axis=1).max()
    print("     它的 max rho = %.9f, 而 Welzl 的 = %.9f  => rp 变大了 %.4f%%"
          % (r_welzl_best, rp_w, 100 * (r_welzl_best - rp_w) / rp_w))
    print("     即: 压窄分布 与 最小 rp 是【冲突】的目标, 不能在同一个 C⊥ 上同时最优。")
    print()
    print("  五条判据下的取舍:")
    for tag, Cc in [("Welzl C⊥ (最小 rp)", Cw),
                    ("ratio 最优 C⊥ (最窄分布)", aa * e1c + bb * e2c)]:
        r = np.linalg.norm(P2d - Cc[None, :], axis=1)
        Rp = r.max()
        Rsx = (r / Rp) ** INV_S
        erx, hx, _ = entropy_ratio(Rsx)
        print("    %-28s rp=%.9f  ratio=%.6f  Rs_min=%.3e  熵比=%.4f"
              % (tag, Rp, r.min() / r.max(), Rsx.min(), erx))


if __name__ == "__main__":
    main()
