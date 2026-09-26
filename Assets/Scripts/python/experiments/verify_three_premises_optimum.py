# -*- coding: utf-8 -*-
"""AF: 三个前提各自的最优解 —— 先算出来, 再找 NN 对应组件。

用户三前提:
   P1 保留 rp<->v3 迭代关系            (找最优双锥尺度)
   P2 d2 是可给定、以后要反向迭代的权重   (半顶角权重)
   P3 圆心 C 使 rp 最小, 同时 v3 收敛合理

本脚本:
  AF1  P3 的最优 C: 均值投影 vs 切比雪夫中心 (minimax), 差多少
  AF2  P1 的客观函数: min rp 是退化的, 必须配覆盖约束
  AF3  覆盖 vs 不失真的定量权衡: rp 取 max / 几何均值 / 中位 各给什么
  AF4  三个前提的联合最优 (rp*, v3*, C*) 数值解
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


def rho_of(P, v3, c):
    """给定轴 v3 与轴上圆心 C = c*v3, 返回每个点到该轴的半径"""
    C = c * v3
    A = P - C
    par = (A @ v3)[:, None] * v3
    return np.linalg.norm(A - par, axis=1)


def main():
    P = load_points()
    print("=" * 96)
    print("AF1  P3 的最优圆心 C: 均值投影 vs 切比雪夫(最小化 max rho)")
    print("=" * 96)
    print("  问题: 给定轴 v3, 求 c 使 max_i rho_i(c) 最小 —— 这是【一维切比雪夫中心】问题")
    print("        (把点沿轴平移 c, 让最远的点最近)")
    print("  三个候选:")
    print("    · 均值投影   c = mean(p·v3)          <- 最小二乘中心, 不是 minimax")
    print("    · 切比雪夫   c = argmin_c max_i rho_i <- minimax 中心 (P3 要的)")
    print("    · 中位数投影 c = median(p·v3)")
    print()
    v3_star = np.array([0.160096347460, 0.0, 0.987101392730])
    print("  %-24s %14s %16s %16s" % ("轴", "c", "max rho", "相对最优"))
    for tag, v3 in [("自洽轴 v3*", v3_star),
                    ("φ=0.1322° 轴", np.array([math.sin(math.radians(0.1322)), 0.0,
                                               math.cos(math.radians(0.1322))])),
                    ("PCA 轴(投影到xz)", None)]:
        if v3 is None:
            ev, evec = np.linalg.eigh(np.cov((P - P.mean(0)).T))
            v = evec[:, np.argsort(ev)[::-1][0]]
            v3 = np.array([v[0], 0.0, v[2]])
            v3 = v3 / np.linalg.norm(v3)
        proj = P @ v3
        c_mean, c_med = float(proj.mean()), float(np.median(proj))
        lo, hi = float(proj.min()) - 2.0, float(proj.max()) + 2.0
        for _ in range(200):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if rho_of(P, v3, m1).max() < rho_of(P, v3, m2).max():
                hi = m2
            else:
                lo = m1
        c_cheb = 0.5 * (lo + hi)
        base = rho_of(P, v3, c_cheb).max()
        for nm, c in [("均值投影", c_mean), ("切比雪夫(minimax)", c_cheb), ("中位投影", c_med)]:
            rm = rho_of(P, v3, c).max()
            print("  %-24s %14.9f %16.9f %15.4f%%" % (tag + " / " + nm, c, rm, 100 * rm / base))
        print()

    print("=" * 96)
    print("AF2  P1: min rp 是退化的 —— 必须配覆盖约束")
    print("=" * 96)
    print("  如果只写  min rp  (rp 是半径), 那么 C 可以跑到无穷远:")
    v3 = v3_star
    print("  %12s %18s" % ("c", "max rho"))
    for c in [0.0, -1.0, -10.0, -1e2, -1e3, -1e4]:
        print("  %12.1f %18.9f" % (c, rho_of(P, v3, c).max()))
    print()
    print("  c -> -inf 时 rho 的【增量】趋 0 (点云尺度 / |c| -> 0), 但 rp 本身不趋 0,")
    print("  它趋近 |c|。所以 min rp 会被 |c| 驱动到 0 附近 —— 单独看是退化的。")
    print()
    print("  正确写法 (与 nn_dn_sx.py 的 L_min 一致):")
    print("     min  rp  s.t.  rp >= max_i rho_i      <- 覆盖约束")
    print("     解: rp = max_i rho_i  (紧约束), 所以【最小化 rp = 最小化 max rho】")
    print("     而 min_C max_i rho_i 正是 AF1 的切比雪夫中心。")
    print()
    print("  => P1 与 P3 是同一个优化的两面:")
    print("       P3 = 对 C 求 min, P1 = 对 v3 求 min, 目标都是 max_i rho_i")
    print("     合起来:   min_{v3, C}  max_i |p_i - (p_i·v3)v3 - C|,   C ∥ v3")

    print()
    print("=" * 96)
    print("AF3  P2 + 覆盖 vs 不失真的定量权衡 (rp 取 max / 几何均值 / 中位)")
    print("=" * 96)
    print("  rp 在 MapDoubleConeToLeaf 里是【归一化半径】: Rs = (rho/rp)^(1/sin d2)")
    print("  所以 rp 的取值决定 Rs 的水平:")
    print()
    c_cheb = None
    proj = P @ v3_star
    lo, hi = float(proj.min()) - 2.0, float(proj.max()) + 2.0
    for _ in range(200):
        m1 = lo + (hi - lo) / 3
        m2 = hi - (hi - lo) / 3
        if rho_of(P, v3_star, m1).max() < rho_of(P, v3_star, m2).max():
            hi = m2
        else:
            lo = m1
    c_cheb = 0.5 * (lo + hi)
    rho = rho_of(P, v3_star, c_cheb)
    print("  用切比雪夫圆心 c = %.9f, rho 分布: min %.6f 中位 %.6f max %.6f"
          % (c_cheb, rho.min(), np.median(rho), rho.max()))
    print()
    print("  %-34s %14s %14s %14s %10s" % ("rp 取法", "rp", "Rs 中位", "Rs 跨度(dex)", "覆盖?"))
    cands = [("rp = max rho (覆盖, 最紧)", rho.max()),
             ("rp = soft_max(rho, beta=60)", float(np.log(np.exp(60 * rho).sum()) / 60)),
             ("rp = exp(mean(log rho)) 几何均值", float(np.exp(np.mean(np.log(rho))))),
             ("rp = median rho", float(np.median(rho)))]
    for tag, rpv in cands:
        Rs = (np.maximum(rho, 1e-30) / rpv) ** (1.0 / SIN_A)
        print("  %-34s %14.6f %14.6f %14.4f %10s"
              % (tag, rpv, np.median(Rs), math.log10(Rs.max() / Rs.min()),
                 "是" if rpv >= rho.max() - 1e-12 else "否"))
    print()
    print("  => 覆盖要求 rp >= max rho = %.6f; 但那时 Rs 中位只有 %.4f"
          % (rho.max(), float(np.median((rho / rho.max()) ** (1 / SIN_A)))))
    print("     'Rs 中位 = 1' 要求 rp = 几何均值 = %.6f  < max rho —— 覆盖被破"
          % float(np.exp(np.mean(np.log(rho)))))
    print("     这就是 P1 里 rp 与 d2 的固有矛盾: d2 越小, 1/sin(d2) 越大, 跨度越夸张")
    print()
    print("  d2 的影响 (取 rp = max rho, 看跨度):")
    print("  %12s %14s %16s %16s" % ("d2(deg)", "1/sin d2", "Rs 跨度(dex)", "若 rp=几何均值"))
    for d2v in [15.0, 25.0, 35.0, 44.713527, 60.0, 75.0]:
        sa = math.sin(math.radians(d2v))
        Rs1 = (rho / rho.max()) ** (1 / sa)
        geo = float(np.exp(np.mean(np.log(rho))))
        Rs2 = (rho / geo) ** (1 / sa)
        print("  %12.4f %14.6f %16.4f %16.4f"
              % (d2v, 1 / sa, math.log10(Rs1.max() / Rs1.min()), math.log10(Rs2.max() / Rs2.min())))

    print()
    print("=" * 96)
    print("AF4  三前提的联合最优 (数值解)")
    print("=" * 96)
    print("  目标:  min_{φ, c}  max_i rho_i(φ, c)      (rp 的最小实现, 即切比雪夫)")
    print("  %10s %16s %16s %16s" % ("φ(deg)", "c*", "rp* = max rho", "中位 rho"))
    best = None
    for phd in np.arange(0, 180, 0.5):
        ph = math.radians(phd)
        v3 = np.array([math.sin(ph), 0.0, math.cos(ph)])
        proj = P @ v3
        lo, hi = float(proj.min()) - 2, float(proj.max()) + 2
        for _ in range(120):
            m1 = lo + (hi - lo) / 3
            m2 = hi - (hi - lo) / 3
            if rho_of(P, v3, m1).max() < rho_of(P, v3, m2).max():
                hi = m2
            else:
                lo = m1
        c = 0.5 * (lo + hi)
        rm = rho_of(P, v3, c)
        r = rm.max()
        if best is None or r < best[0]:
            best = (r, phd, c, float(np.median(rm)), c)
    r, phd, c, med, _ = best
    print("  %10.1f %16.9f %16.9f %16.9f" % (phd, c, r, med))
    print()
    print("  联合最优: v3 的方位角 φ* = %.1f deg, 圆心 c* = %.9f, rp* = %.9f" % (phd, c, r))
    v3b = np.array([math.sin(math.radians(phd)), 0.0, math.cos(math.radians(phd))])
    print("            v3* = [%+.9f, 0, %+.9f]" % (v3b[0], v3b[2]))
    rho_b = rho_of(P, v3b, c)
    Rs = (rho_b / r) ** (1 / SIN_A)
    print("            rho 中位 %.6f, Rs 中位 %.4f (理想值 1) -> 差 %.1f%%"
          % (np.median(rho_b), np.median(Rs), 100 * abs(np.median(Rs) - 1)))
    print()
    print("  对比前面各方案:")
    print("    %-40s %14s" % ("方案", "rp"))
    for tag, val in [("现状 dn+sxxx (C=0)", 99.898101),
                     ("现状 + 圆心 C (均值投影)", 100.271534),
                     ("绕轴柱面半径 max rho (C=0)", 1.326751),
                     ("切比雪夫 (C*, 固定自洽轴)", rho_of(P, v3_star, c_cheb).max()),
                     ("联合最优 (φ*, c*)", r)]:
        print("    %-40s %14.9f" % (tag, val))


if __name__ == "__main__":
    main()
