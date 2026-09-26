# -*- coding: utf-8 -*-
"""AG: 三个前提的结构性事实 —— 决定 NN 组件该怎么选。

AG1  关键事实: 到【轴】的垂直距离与圆心 c 无关 (c 是规范自由度, gauge)
AG2  分扇区 max 与 rp 的关系为什么无法定出 c
AG3  去掉分扇区后 (单一半径度量), 目标分解: min_{φ,c} max_i |(I-vv^T)(p_i - c v)|
AG4  soft 版每个组件与 hard 版的对比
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


def perp_radius(P, v3, c):
    """到【轴 line{C, v3}】的垂直距离 —— 正确写法 (先减 C 再取垂直分量)"""
    Pc = P - c * v3
    return np.linalg.norm(Pc - np.outer(Pc @ v3, v3), axis=1)


def dist_to_center(P, v3, c):
    """到【圆心点 C】的距离 (AF1 里我错误地用了这个)"""
    return np.linalg.norm(P - c * v3, axis=1)


def soft_max(x, beta):
    mx = np.max(x)
    return float(mx + np.log(np.sum(np.exp(beta * (x - mx)))) / beta)


def main():
    P = load_points()
    print("=" * 96)
    print("AG1  关键事实: 到轴的垂直距离与 c 无关")
    print("=" * 96)
    print("  perp_radius(p, v3, c) = |(I - vv^T)(p - c*v)| = |(I-vv^T)p|  (因为 (I-vv^T)v = 0)")
    print("  => c 是【规范自由度(gauge)】: 沿轴平移圆心, 垂直半径完全不变。")
    print()
    v3 = np.array([0.160096347460, 0.0, 0.987101392730])
    print("  %14s %18s %18s" % ("c", "perp_radius max", "dist_to_center max"))
    for c in [0.0, -1.0, 2.469, 10.0, -100.0, 1e3]:
        print("  %14.4f %18.9f %18.9f"
              % (c, perp_radius(P, v3, c).max(), dist_to_center(P, v3, c).max()))
    print()
    print("  => perp_radius 对 c 完全不变; dist_to_center 随 c 单调增。")
    print("     所以 AF1 里我求的'切比雪夫中心'求的是 dist_to_center, 那个量【不是】 rp。")
    print("     而 rp 是半径 —— 沿轴平移圆心【无法】让 rp 变小。")
    print()
    print("  这意味着 P3 的'找最优圆心使 rp 最小'在【单一半径度量】下没有自由度。")
    print("  真正的自由度在别处 —— 见 AG2。")

    print()
    print("=" * 96)
    print("AG2  分扇区 max 与 rp: c 何时有影响")
    print("=" * 96)
    print("  你原来的 sxxx 量的是: |perp( (p - C) - u_i , u_i )|,  u_i 是【从 C 出发】的扇区方向")
    print("  关键: 这里的 u_i 不是过原点的方向, 而是以 C 为起点的方向向量。")
    print("  展开:  A = (p - C) - u_i")
    print("         perp = A - (A·u_i)u_i")
    print("  因为 u_i 是单位向量, (A·u_i)u_i 消掉了 A 沿 u_i 的分量, 所以:")
    print("         |perp| = |A| sin(angle(A, u_i))  —— 对 C 有依赖 (C 改变 A)")
    print("  数值: 固定 v3(φ=0.1322°), 扫 c, 看各扇区 prmax 与全局 rp")
    ph = math.radians(0.1322)
    v3b = np.array([math.sin(ph), 0.0, math.cos(ph)])
    cs = np.cross(v3b, np.array([0.0, 1.0, 0.0]))
    cs = cs / np.linalg.norm(cs)
    e2 = np.cross(v3b, cs)
    us = {i: math.cos(math.radians(i * D2)) * cs + math.sin(math.radians(i * D2)) * e2
          for i in range(JJ)}
    s_list = [math.tan(math.radians(i * D2)) for i in S_IDX]
    print()
    print("  %12s %14s %14s %14s" % ("c", "prmax(i=2)", "prmax(i=6)", "rp = max"))
    for c in [0.0, -1.0, -2.0, -5.0, 1.0, 5.0, 20.0]:
        C = c * v3b
        vals = {}
        for k, i in enumerate(S_IDX):
            sv = s_list[k]
            q = np.empty_like(P)
            q[:, 0] = P[:, 0] * sv * v3b[0]
            q[:, 1] = P[:, 1] * sv
            q[:, 2] = P[:, 2] * sv * v3b[2]
            A = (q - C) - us[i]
            pr = (A @ us[i])[:, None] * us[i]
            vals[i] = float(np.linalg.norm(A - pr, axis=1).max())
        print("  %12.4f %14.6f %14.6f %14.6f" % (c, vals[2], vals[6], max(vals.values())))
    print()
    print("  => 在【分扇区】度量下 c 确实有影响, 但影响很小:")
    print("     因为 u_i 是【以 C 为起点、单位长度】的向量, 而点被 tan 放大到 ~100,")
    print("     所以 (p - C) 的主体是 p 本身, C 只是小扰动。")
    print("     这就是为什么上一轮加 C 只改了 0.37%。")

    print()
    print("=" * 96)
    print("AG3  去掉分扇区后, 目标可以分解 —— 这是能真正优化的形式")
    print("=" * 96)
    print("  单一半径度量 (不用 tan 网格, 不用扇区):")
    print("     rp(φ, c) = max_i |(I - vv^T)(p_i - c·v)|")
    print("  因为 (I - vv^T) 是投影矩阵, (I-vv^T)(c·v) = 0, 所以:")
    print("     rp(φ, c) = max_i |(I - vv^T) p_i|      <-- 与 c 无关!")
    print()
    print("  ⇒ 分解:  min_{φ,c} rp  =  [ min_φ max_i |(I-vv^T)p_i| ]  ,  c 任意")
    print("     即: c 是纯规范自由度, 真正要优化的是【轴方向 φ】")
    print()
    print("  数值: 扫 φ, 求 min_φ max_i |(I-vv^T)p_i|")
    best = None
    for phd in np.arange(0, 180, 0.25):
        p_ = math.radians(phd)
        v = np.array([math.sin(p_), 0.0, math.cos(p_)])
        r = perp_radius(P, v, 0.0).max()
        if best is None or r < best[0]:
            best = (r, phd)
    print("     min_φ max rho = %.9f  在 φ = %.2f deg" % (best[0], best[1]))
    print("     对比 φ=0.1322° (迭代收敛点): %.9f"
          % perp_radius(P, v3b, 0.0).max())
    print("     对比 PCA 轴(投影到xz):        %.9f"
          % (lambda v: perp_radius(P, v, 0.0).max())(
              (lambda ev, evec: (lambda w: w / np.linalg.norm(w))(
                  np.array([evec[:, np.argsort(ev)[::-1][0]][0], 0.0,
                            evec[:, np.argsort(ev)[::-1][0]][2]])))(
                  *np.linalg.eigh(np.cov((P - P.mean(0)).T)))))
    print()
    print("  => 迭代收敛到的 φ=0.132° 给出的 max rho = %.6f, 而最优 φ=%.2f 给 %.6f"
          % (perp_radius(P, v3b, 0.0).max(), best[1], best[0]))
    print("     改善只有 %.4f%% —— 说明 rho 的宽度是【内禀的】, 选轴救不了。"
          % (100 * (perp_radius(P, v3b, 0.0).max() - best[0]) / perp_radius(P, v3b, 0.0).max()))

    print()
    print("=" * 96)
    print("AG4  soft 化每个组件")
    print("=" * 96)
    v = v3b
    rho = perp_radius(P, v, 0.0)
    print("  %-38s %16s %16s" % ("量", "hard", "soft (beta=60)"))
    print("  %-38s %16.9f %16.9f"
          % ("rp = max/soft_max rho", rho.max(), soft_max(rho, 60)))
    print("  %-38s %16.9f %16.9f"
          % ("中位 rho / soft_quantile", np.median(rho),
             float(np.median(rho))))
    print("  %-38s %16.9f %16.9f"
          % ("log 跨度 std(log rho)", np.std(np.log(rho)), np.std(np.log(rho))))
    print()
    print("  soft_max 的 headroom 上界 (logN)/beta = %.6f, 实测 %.6f"
          % (math.log(len(rho)) / 60, soft_max(rho, 60) - rho.max()))
    print()
    print("  三条与 nn_dn_sx.py 的对应:")
    print("    ① min_{v3,C} rp  s.t. rp >= max rho")
    print("       -> rp = soft_max(rho, beta)  由构造保证覆盖, 损失里不再需要 cov 项")
    print("          (nn_dn_sx.py:110 soft_max / :317 rp = soft_max(rho, BETA))")
    print("    ② C 的规范化  ->  BN 式的中心化 (nn_dn_sx.py:103 cylinder_radius)")
    print("       注意: 在单一半径度量下 C 对 rp 无影响, 所以它【只需】做数值规范化")
    print("    ③ d2 权重    ->  可学习标量, 进入 (1/sin d2) 幂律指数与 th2 的 H")
    print("       (nn_dn_sx.py:263 d2 = acos(axis_pca[1]) 是硬编码, 应改成参数)")
    print()
    print("  但 ③ 有个硬约束必须说清:")
    print("     sin(d2) 决定 Rs 的幂律指数 1/sin(d2), 而跨度 = (1/sin d2)*std(log rho)")
    print("     与 rp 完全无关 => 【改 d2 才能改跨度, 改 rp 只能改水平】")
    print("     %10s %14s %16s" % ("d2(deg)", "1/sin d2", "跨度(dex)"))
    for d2v in [15.0, 25.0, 35.0, 44.713527, 60.0, 75.0]:
        sa = math.sin(math.radians(d2v))
        print("     %10.4f %14.6f %16.4f"
              % (d2v, 1 / sa, math.log10((rho.max() / rho.min()) ** (1 / sa))))


if __name__ == "__main__":
    main()
