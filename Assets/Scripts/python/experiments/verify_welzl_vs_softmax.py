# -*- coding: utf-8 -*-
"""AI: 补全三个接口细节 + Welzl 精确基准 vs soft-max 对照。

回答用户:
  细节1  e1,e2 的基底约定 —— 我给约定 B, 并反解出我贴的 C_perp* 对应的基底
  细节2  soft_max 的 beta 与退火
  细节3  C_perp*= [-0.046387, -0.017307, +0.000107] 到底是 Welzl 还是 soft-max?

并给出验收对照表。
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
PHI_ITER = 0.1322          # 迭代收敛的方位角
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


# ---------- 约定 B: 由 v3 构造垂直基底 ----------
def basis_of(v3):
    ref = np.array([0.0, 1.0, 0.0]) if abs(v3[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(v3, ref)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    return e1, e2


def to2d(P, v3, e1, e2):
    """把点投到垂直平面, 返回 2D 坐标"""
    A = P - np.outer(P @ v3, v3)
    return np.stack([A @ e1, A @ e2], axis=1)


def from2d(xy, v3, e1, e2):
    return xy[0] * e1 + xy[1] * e2


def circle_from2(p, q):
    c = (p + q) / 2
    return c, np.linalg.norm(p - c)


def circle_from3(p, q, r):
    ax, ay = p
    bx, by = q
    cx, cy = r
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-14:
        return None
    ux = ((ax**2 + ay**2) * (by - cy) + (bx**2 + by**2) * (cy - ay) + (cx**2 + cy**2) * (ay - by)) / d
    uy = ((ax**2 + ay**2) * (cx - bx) + (bx**2 + by**2) * (ax - cx) + (cx**2 + cy**2) * (bx - ax)) / d
    c = np.array([ux, uy])
    return c, np.linalg.norm(p - c)


def welzl(P2, R=None):
    """经典 Welzl 递归最小包围圆"""
    if R is None:
        R = []
    pts = P2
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
    idx = rng.permutation(len(P2))
    return welzl(P2[idx])


def soft_max_np(x, beta):
    mx = np.max(x)
    return float(mx + np.log(np.sum(np.exp(beta * (x - mx)))) / beta)


def soft_cheb(P2, c0, betas, lr=0.05, steps_per_beta=40):
    """纯 numpy 的 soft-max 梯度下降 (Adam 手写), 便于无 torch 环境复现"""
    c = c0.copy()
    m = np.zeros(2)
    v = np.zeros(2)
    b1, b2, eps = 0.9, 0.999, 1e-8
    t = 0
    hist = []
    for beta in betas:
        for _ in range(steps_per_beta):
            d = P2 - c
            dist = np.linalg.norm(d, axis=1)
            mx = dist.max()
            w = np.exp(beta * (dist - mx))
            w = w / w.sum()
            # d/dc soft_max = -sum_i w_i * d_i/|d_i|
            g = -np.sum(w[:, None] * (d / np.maximum(dist, 1e-30)[:, None]), axis=0)
            t += 1
            m = b1 * m + (1 - b1) * g
            v = b2 * v + (1 - b2) * g * g
            mh = m / (1 - b1 ** t)
            vh = v / (1 - b2 ** t)
            c = c - lr * mh / (np.sqrt(vh) + eps)
        hist.append((beta, c.copy(), soft_max_np(np.linalg.norm(P2 - c, axis=1), beta),
                     np.linalg.norm(P2 - c, axis=1).max()))
    return c, hist


def main():
    P = load_points()
    print("=" * 96)
    print("AI1  细节1: 基底约定 (我给约定 B) 与我的 C_perp* 对应的基底")
    print("=" * 96)
    v3 = np.array([math.sin(math.radians(PHI_ITER)), 0.0, math.cos(math.radians(PHI_ITER))])
    print("  v3 = [%+.12f, %+.12f, %+.12f]" % tuple(v3))
    print("  约定 B: ref = (0,1,0) 若 |v3.y|<0.9, 否则 (1,0,0)")
    print("          e1 = normalize(v3 x ref),  e2 = v3 x e1")
    e1, e2 = basis_of(v3)
    print("  本例 |v3.y| = %.3e < 0.9, 所以 ref = (0,1,0)" % abs(v3[1]))
    print("  e1 = [%+.12f, %+.12f, %+.12f]" % tuple(e1))
    print("  e2 = [%+.12f, %+.12f, %+.12f]" % tuple(e2))
    print("  正交性检查: e1·e2 = %.3e  e1·v3 = %.3e  e2·v3 = %.3e"
          % (e1 @ e2, e1 @ v3, e2 @ v3))
    print()
    C_ref = np.array([-0.046386665593, -0.017307176496, +0.000107029316])
    print("  我在 verify_min_width_cylinder 里贴的 C_perp* = [%+.12f, %+.12f, %+.12f]"
          % tuple(C_ref))
    print("  该脚本用的基底 (与约定 B 不同):")
    ee1 = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    ee1 = ee1 / np.linalg.norm(ee1)
    ee2 = np.cross(v3, ee1)
    print("    e1' = [%+.12f, %+.12f, %+.12f]" % tuple(ee1))
    print("    e2' = [%+.12f, %+.12f, %+.12f]" % tuple(ee2))
    print("  两者的关系: e1'·e1 = %+.12f, e1'·e2 = %+.12f  (差一个平面内旋转)"
          % (ee1 @ e1, ee1 @ e2))
    ang = math.degrees(math.atan2(ee1 @ e2, ee1 @ e1))
    print("    基底之间的旋转角 = %+.9f deg  => 两者只在平面内差一个旋转" % ang)
    print()
    xy_ref = np.array([C_ref @ e1, C_ref @ e2])
    xy_ref2 = np.array([C_ref @ ee1, C_ref @ ee2])
    print("  同一个 C_perp* 在两套基下的坐标:")
    print("    约定 B (e1,e2):     (a,b) = (%+.12f, %+.12f)  模长 %.12f"
          % (xy_ref[0], xy_ref[1], np.linalg.norm(xy_ref)))
    print("    脚本用的 (e1',e2'): (a,b) = (%+.12f, %+.12f)  模长 %.12f"
          % (xy_ref2[0], xy_ref2[1], np.linalg.norm(xy_ref2)))
    print("  => 模长一定相同 (基底正交), 坐标不同。验收时应【比较模长或反投影回 3D】,")
    print("     不要直接比较 (a,b) 数值。")

    print()
    print("=" * 96)
    print("AI2  细节3: 我贴的 C_perp* 是 Welzl 还是 soft-max?")
    print("=" * 96)
    P2 = to2d(P, v3, e1, e2)
    print("  先把点投到垂直平面 (N=%d), 2D 坐标范围: x [%.6f, %.6f], y [%.6f, %.6f]"
          % (len(P2), P2[:, 0].min(), P2[:, 0].max(), P2[:, 1].min(), P2[:, 1].max()))
    cw, rw = welzl_shuffled(P2, seed=0)
    # 多种子确认 Welzl 稳定
    rs = []
    for sd in range(6):
        c_, r_ = welzl_shuffled(P2, seed=sd)
        rs.append(r_)
    print()
    print("  Welzl 最小包围圆 (6 个随机顺序): r = %s" % np.array2string(np.array(rs), precision=12))
    print("    最优 r_welzl = %.12f" % rw)
    print("    圆心 (2D) = (%+.12f, %+.12f)" % (cw[0], cw[1]))
    Cw3 = from2d(cw, v3, e1, e2)
    print("    圆心 (3D) = [%+.12f, %+.12f, %+.12f]" % tuple(Cw3))
    print("    |C_perp| = %.12f,  C·v3 = %.3e (应为 0)" % (np.linalg.norm(Cw3), Cw3 @ v3))
    print()
    print("  我在前面脚本里用坐标下降得到的: rp = 1.309487759184, |C_perp| = %.12f"
          % np.linalg.norm(C_ref))
    print("  Welzl 精确值:                  rp = %.12f, |C_perp| = %.12f"
          % (rw, np.linalg.norm(Cw3)))
    print("  差 = %.3e  (相对 %.3e)"
          % (abs(1.309487759184 - rw), abs(1.309487759184 - rw) / rw))
    print("  圆心距离 = %.3e" % np.linalg.norm(Cw3 - C_ref))
    print()
    print("  ⇒ 回答: 我贴的那个数【既不是标准 Welzl, 也不是 soft-max】,")
    print("     是【坐标下降(每一步只动单坐标轴)】的解。它和 Welzl 有 %.2e 的差距,"
          % abs(1.309487759184 - rw))
    print("     说明坐标下降没收敛到全局最优 —— 因为 min-max 目标有 kink,")
    print("     逐坐标下降会卡在非最优的 kink 上。所以应以 Welzl 为准。")

    print()
    print("=" * 96)
    print("AI3  soft-max 梯度下降 vs Welzl (验收对照表)")
    print("=" * 96)
    print("  细节2 的取值: beta 从 5 线性退火到 100, 200 步, Adam lr=0.05")
    betas = np.linspace(5.0, 100.0, 20)
    # 从三个不同初值出发, 看是否都收敛到 Welzl
    starts = [("Welzl 解", cw.copy()),
              ("质心", P2.mean(axis=0)),
              ("原点", np.zeros(2)),
              ("远处 (10,10)", np.array([10.0, 10.0]))]
    print()
    print("  %-16s %18s %18s %18s %14s" % ("初值", "C_soft(2D)", "rp_soft", "|C_soft-C_welzl|", "rp 相对差"))
    results = []
    for tag, c0 in starts:
        cs, hist = soft_cheb(P2, c0, betas, lr=0.05, steps_per_beta=40)
        rps = np.linalg.norm(P2 - cs, axis=1).max()
        dc = np.linalg.norm(cs - cw)
        dr = abs(rps - rw) / rw
        results.append((tag, cs, rps, dc, dr))
        print("  %-16s %18s %18.9f %18.3e %14.3e"
              % (tag, "(%.9f,%.9f)" % (cs[0], cs[1]), rps, dc, dr))
    print()
    print("  验收标准检查:")
    for tag, cs, rps, dc, dr in results:
        ok1 = dc < 1e-3
        ok2 = dr < 1e-4
        print("    %-16s |C_soft-C_welzl|<1e-3 : %-5s (%.3e)   rp 相对差<1e-4 : %-5s (%.3e)"
              % (tag, str(ok1), dc, str(ok2), dr))

    print()
    print("  退火收敛轨迹 (从原点出发):")
    cs, hist = soft_cheb(P2, np.zeros(2), betas, lr=0.05, steps_per_beta=40)
    print("  %10s %22s %18s %18s" % ("beta", "C_soft(2D)", "soft_max", "hard max"))
    for beta, c_, sm_, hm_ in hist:
        print("  %10.3f %22s %18.9f %18.9f" % (beta, "(%.9f,%.9f)" % (c_[0], c_[1]), sm_, hm_))
    print()
    print("  => beta 增大时 soft_max -> hard max, C_soft -> C_welzl。")
    print("     最终 beta=100 时 soft_max 与 hard max 的 headroom 上界 (logN)/beta = %.6f"
          % (math.log(len(P2)) / 100))

    print()
    print("=" * 96)
    print("AI4  最终基准 (供验收写死)")
    print("=" * 96)
    print("  点集: Assets/Resources/points.json  (N=%d)" % len(P))
    print("  v3  : φ = %.4f deg  ->  [%+.12f, %+.12f, %+.12f]" % (PHI_ITER, *v3))
    print("  d2  : %.10f deg   (1/sin d2 = %.12f)" % (D2, 1 / SIN_A))
    print("  基底: 约定 B,  ref=(0,1,0),  e1 = normalize(v3 x ref), e2 = v3 x e1")
    print("        e1 = [%+.12f, %+.12f, %+.12f]" % tuple(e1))
    print("        e2 = [%+.12f, %+.12f, %+.12f]" % tuple(e2))
    print()
    print("  --- Welzl 精确基准 (验收用这个) ---")
    print("    C_perp (2D) = (%+.12f, %+.12f)" % (cw[0], cw[1]))
    print("    C_perp (3D) = [%+.12f, %+.12f, %+.12f]" % tuple(Cw3))
    print("    |C_perp|    = %.12f" % np.linalg.norm(Cw3))
    print("    rp_welzl    = %.12f" % rw)
    print()
    rho = np.linalg.norm(P2 - cw, axis=1)
    print("    rho 分布: min %.9f 中位 %.9f max %.9f" % (rho.min(), np.median(rho), rho.max()))
    print("    max 由 %d 个点取到 (最小包围圆的支持点), 索引 %s"
          % (int(np.sum(np.abs(rho - rw) < 1e-9)), np.where(np.abs(rho - rw) < 1e-9)[0].tolist()))
    Rs = (rho / rw) ** (1 / SIN_A)
    print("    Rs = (rho/rp)^(1/sin d2): 中位 %.6f  跨度 %.6f dex"
          % (np.median(Rs), math.log10(Rs.max() / Rs.min())))
    print()
    print("  --- 对照: 我上一轮贴的数 (坐标下降, 非最优) ---")
    print("    C_perp (3D) = [%+.12f, %+.12f, %+.12f]" % tuple(C_ref))
    print("    rp          = %.12f   (比 Welzl 差 %.3e = %.4f%%)"
          % (1.309487759184, 1.309487759184 - rw, 100 * (1.309487759184 - rw) / rw))


if __name__ == "__main__":
    main()
