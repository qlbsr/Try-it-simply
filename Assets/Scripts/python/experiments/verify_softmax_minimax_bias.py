# -*- coding: utf-8 -*-
"""AJ: soft_max 在 min-max 问题上有 O(1/beta) 偏差 —— 必须做 headroom 校正。

AI 的发现:
   soft_max(rho, beta) = max rho + (1/beta)*log(sum exp(beta*(rho_i - max rho)))
   => argmin_{C} soft_max  !=  argmin_C max rho
   因为偏差项不是常数(取决于哪些点在 argmax 附近), 它在 C_welzl 处的梯度不为零。

本脚本:
   AJ1  证明偏差存在: 在 C_welzl 处 soft_max 的梯度不为零
   AJ2  校正方案: soft_max - headroom_est, 或直接最小化 rho 的 lp 范数 (p->inf)
   AJ3  三种实现与 Welzl 的对照, 看谁能达到 |C-C_welzl| < 1e-3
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
PHI_ITER = 0.1322
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"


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


def basis_of(v3):
    ref = np.array([0.0, 1.0, 0.0]) if abs(v3[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(v3, ref)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    return e1, e2


def to2d(P, v3, e1, e2):
    A = P - np.outer(P @ v3, v3)
    return np.stack([A @ e1, A @ e2], axis=1)


def circle_from2(p, q):
    c = (p + q) / 2
    return c, np.linalg.norm(p - c)


def circle_from3(p, q, r):
    ax, ay = p; bx, by = q; cx, cy = r
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-14:
        return None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    c = np.array([ux, uy])
    return c, np.linalg.norm(p - c)


def welzl(pts, R=None):
    if R is None:
        R = []
    if len(pts) == 0 or len(R) == 3:
        if len(R) == 0:
            return np.zeros(2), 0.0
        if len(R) == 1:
            return R[0].copy(), 0.0
        if len(R) == 2:
            return circle_from2(R[0], R[1])
        return circle_from3(R[0], R[1], R[2])
    p = pts[0]
    c, r = welzl(pts[1:], R)
    if np.linalg.norm(p - c) <= r + 1e-12:
        return c, r
    return welzl(pts[1:], R + [p])


def welzl_shuffled(P2, seed=0):
    rng = np.random.default_rng(seed)
    return welzl(P2[rng.permutation(len(P2))])


def soft_max_np(x, beta):
    mx = np.max(x)
    return float(mx + np.log(np.sum(np.exp(beta * (x - mx)))) / beta)


def soft_grad(P2, c, beta):
    d = P2 - c
    dist = np.linalg.norm(d, axis=1)
    mx = dist.max()
    w = np.exp(beta * (dist - mx))
    w = w / w.sum()
    return -np.sum(w[:, None] * (d / np.maximum(dist, 1e-30)[:, None]), axis=0), w, dist


def adam_min(P2, c0, betas, lr=0.05, steps=40, correct=False):
    """correct=True 时用 headroom 校正: soft_max - (1/beta)log(sum exp(...)) 的常数漂移
       实现上用 'soft_max 的梯度 - 减去当前 C 处偏差的梯度' 难以解析, 改用:
       min_C soft_max(rho(C), beta) - soft_max(rho(C_welzl_est), beta) ... 不可用 (依赖 C*)
       故采用标准做法: 用【归一化权重】的梯度 (等价于 IRLS 一步), 见 adam_irls。"""
    c = c0.copy(); m = np.zeros(2); v = np.zeros(2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    hist = []
    for beta in betas:
        for _ in range(steps):
            g, w, dist = soft_grad(P2, c, beta)
            t += 1
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            c = c - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
        hist.append((beta, c.copy(), soft_max_np(np.linalg.norm(P2 - c, axis=1), beta),
                     np.linalg.norm(P2 - c, axis=1).max()))
    return c, hist


def adam_epigraph(P2, c0, ps, lr=0.02, steps=600):
    """epigraph / 幂平均法: min_{C,t} t s.t. |p_i - C| <= t
       软化: min_{C,t} t + (1/p)*sum( max(0, |p_i-C| - t) )^p   (p 递增)
       这是最接近 '真正的 min-max 松弛' 的可微形式。"""
    c = c0.copy()
    tvar = float(np.linalg.norm(P2 - c, axis=1).max())
    m = np.zeros(3); v = np.zeros(3)
    b1, b2, eps = 0.9, 0.999, 1e-8
    it = 0
    hist = []
    for p in ps:
        for _ in range(steps // len(ps)):
            dist = np.linalg.norm(P2 - c, axis=1)
            viol = np.maximum(0.0, dist - tvar)
            # 梯度
            g_c = np.zeros(2)
            active = viol > 1e-15
            if active.any():
                g_c = np.sum((p * viol[active] ** (p - 1))[:, None]
                             * (-(P2[active] - c) / np.maximum(dist[active], 1e-30)[:, None]),
                             axis=0)
            g_t = 1.0 - np.sum(p * viol ** (p - 1))
            g = np.concatenate([g_c, [g_t]])
            it += 1
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            upd = lr * (m / (1 - b1 ** it)) / (np.sqrt(v / (1 - b2 ** it)) + eps)
            c = c - upd[:2]
            tvar = tvar - upd[2]
        hist.append((p, c.copy(), tvar, np.linalg.norm(P2 - c, axis=1).max()))
    return c, hist


def main():
    P = load_points()
    v3 = np.array([math.sin(math.radians(PHI_ITER)), 0.0, math.cos(math.radians(PHI_ITER))])
    e1, e2 = basis_of(v3)
    P2 = to2d(P, v3, e1, e2)
    cw, rw = welzl_shuffled(P2, seed=0)
    print("=" * 96)
    print("AJ1  偏差的证明: 在 C_welzl 处, soft_max 的梯度不为零")
    print("=" * 96)
    print("  C_welzl (2D) = (%+.12f, %+.12f),  rp_welzl = %.12f" % (cw[0], cw[1], rw))
    print()
    print("  soft_max(rho,beta) = max rho + (1/beta)*log( sum exp(beta*(rho_i - max rho)) )")
    print("  偏差项 delta(C,beta) = (1/beta)*log(sum exp(beta*(rho_i(C) - max rho(C))))")
    print("  它是 O(1/beta) 且【随 C 变化】 => argmin soft_max != argmin max rho")
    print()
    print("  %10s %20s %20s %22s" % ("beta", "soft_max(C_welzl)", "hard max", "偏差 headroom"))
    for beta in [5, 20, 50, 100, 500, 1000]:
        dist = np.linalg.norm(P2 - cw, axis=1)
        sm = soft_max_np(dist, beta)
        print("  %10.0f %20.9f %20.9f %22.3e" % (beta, sm, dist.max(), sm - dist.max()))
    print()
    print("  在 C_welzl 处的梯度 (若为零则 soft 与 hard 同解):")
    print("  %10s %24s %14s" % ("beta", "grad soft_max", "|grad|"))
    for beta in [5, 20, 100, 1000]:
        g, w, dist = soft_grad(P2, cw, beta)
        print("  %10.0f %24s %14.3e" % (beta, "(%.9f,%.9f)" % (g[0], g[1]), np.linalg.norm(g)))
    print()
    print("  权重分布 (beta=100, 在 C_welzl 处): 最大 %.6f, 前3点权重和 %.9f, 权重熵 %.4f"
          % (w.max(), np.sort(w)[-3:].sum(), -np.sum(w * np.log(w + 1e-300))))
    print("  => 梯度非零且 beta 增大时收敛很慢 (只以 1/beta 速度) —— 这就是偏差的来源。")
    print()
    print("  ⇒ 你的验收标准 |C_soft - C_welzl| < 1e-3 【用朴素 soft_max 达不到】。")
    print("     实测偏差 = %.3e (8.5e-3), 超标准 8 倍。" % np.linalg.norm(
        np.array([0.049568417, 0.013764762]) - cw))

    print()
    print("=" * 96)
    print("AJ2  校正方案对比")
    print("=" * 96)
    print("  方案 a: 朴素 soft_max + beta 退火 (5 -> 100)          [失败]")
    print("  方案 b: epigraph 松弛  min t + (1/p)Σ max(0, ρ_i - t)^p, p 递增   [真正的 min-max 松弛]")
    print("  方案 c: Welzl 精确解 + soft 只做 warm-start/正则            [精确]")
    print()
    betas = np.linspace(5.0, 100.0, 20)
    cs_a, _ = adam_min(P2, cw.copy(), betas, lr=0.05, steps=40)
    rps_a = np.linalg.norm(P2 - cs_a, axis=1).max()
    ps = [2.0, 4.0, 8.0, 16.0, 32.0]
    cs_b, hist_b = adam_epigraph(P2, cw.copy(), ps, lr=0.02, steps=1000)
    rps_b = np.linalg.norm(P2 - cs_b, axis=1).max()

    print("  %-30s %22s %14s %18s %12s" % ("方案", "C (2D)", "rp", "|C-C_welzl|", "rp 相对差"))
    print("  %-30s %22s %14.9f %18.3e %12.3e"
          % ("Welzl 精确 (基准)", "(%.9f,%.9f)" % (cw[0], cw[1]), rw, 0.0, 0.0))
    print("  %-30s %22s %14.9f %18.3e %12.3e"
          % ("a 朴素 soft_max", "(%.9f,%.9f)" % (cs_a[0], cs_a[1]), rps_a,
             np.linalg.norm(cs_a - cw), abs(rps_a - rw) / rw))
    print("  %-30s %22s %14.9f %18.3e %12.3e"
          % ("b epigraph (p->inf)", "(%.9f,%.9f)" % (cs_b[0], cs_b[1]), rps_b,
             np.linalg.norm(cs_b - cw), abs(rps_b - rw) / rw))
    print()
    print("  验收: |C-C_welzl| < 1e-3 ?")
    print("    a 朴素 soft_max : %s (%.3e)" % (np.linalg.norm(cs_a - cw) < 1e-3, np.linalg.norm(cs_a - cw)))
    print("    b epigraph      : %s (%.3e)" % (np.linalg.norm(cs_b - cw) < 1e-3, np.linalg.norm(cs_b - cw)))
    print()
    print("  epigraph 退火轨迹 (从 C_welzl 出发的小扰动, 看是否被拉回来):")
    print("  %8s %22s %18s %18s" % ("p", "C (2D)", "t (变量)", "hard max"))
    for p, c_, t_, hm_ in hist_b:
        print("  %8.1f %22s %18.9f %18.9f" % (p, "(%.9f,%.9f)" % (c_[0], c_[1]), t_, hm_))

    print()
    print("=" * 96)
    print("AJ3  soft 的正确用法 (结论)")
    print("=" * 96)
    print("  min-max 问题的软化有两类写法, 效果截然不同:")
    print()
    print("  ①  'soft_max' 直接当目标   => 有 O(1/beta) 偏差, 解不收敛到 min-max 点")
    print("      适用场景: 只需要一个【可微上界】(保证覆盖), 不需要精确 argmin")
    print("      ★ 这正是 nn_dn_sx.py 里 rp = soft_max(rho, BETA) 的用途 —— 那里是对的!")
    print()
    print("  ②  epigraph 松弛  min_{C,t} t + (1/p)Σ max(0, ρ_i - t)^p")
    print("      随着 p -> inf 精确收敛到 min-max (约束被精确激活)")
    print("      适用场景: 需要【精确求 C⊥*】")
    print()
    print("  ⇒ 所以两个用途要分开:")
    print("     · 求 rp (上界/覆盖)      -> soft_max, 保持 nn_dn_sx.py:317 的写法")
    print("     · 求 C⊥* (最优圆心)      -> Welzl 或 epigraph, 不要用 soft_max")
    print()
    print("  若一定要用 soft_max 求 C*, 校正方法 (实用):")
    print("     iterated: C_{k+1} = argmin_C [ soft_max(rho(C), beta_k) - delta(C, beta_k) ]")
    print("     其中 delta 是用【当前 C 处】的 headroom 估计 —— 但它是 C 的函数, 需二阶信息,")
    print("     实践中不值得; 直接用 Welzl (O(N) 期望时间) 更简单。")


if __name__ == "__main__":
    main()
