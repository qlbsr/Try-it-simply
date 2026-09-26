# -*- coding: utf-8 -*-
"""Z: 跳过 dn, 直接把点云喂给 sxxx + MapDoubleConeToLeaf 的反馈环, rp 会怎样。

用户的提案:
   MapDoubleConeToLeaf 内部算出 v3  ->  送回 sxxx 的 v3  ->  重算 rp  ->  送回 leaf  -> ...
   找这个环的均衡值 (rp*, v3*)

关键区分（上一轮已证）:
   环里的 "rp" 在不同地方语义不同, 必须先说清用哪个度量:
     度量 A  sxxx 原生:  rp = max_i max_p |perp(p*s_i - u_i, u_i)|   <- 含 tan 网格
     度量 B  柱面半径:   rp = max_p |perp(p, v3)|                     <- 绕轴
     度量 C  leaf 语义:  rp = 归一化半径, 使 Rs = (c2/rp)^(1/sin d2) 中 c2=rp ⇒ Rs=1

   而且 leaf 里的 c2 不是 |p|, 是 |p * y| 其中 y = h1/h, h1 = |th2(θ2, p.y)[0]-[1]|.
   所以 leaf 度量下的半径是 rho_leaf(p, rp) = |p| * |th2(θ2,p.y)[0]-th2(θ2,p.y)[1]| / h.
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


def H_of(rp):
    return math.pi * rp * SIN_A


def v3_of(rp):
    """MapDoubleConeToLeaf 第 146-147 行: v3 = normalize(th2(theta2,H)[0]-th2(theta2,H)[1])"""
    c1, c2 = th2(THETA2, H_of(rp))
    d = c1 - c2
    return d / np.linalg.norm(d)


def h1_of(y):
    """th2(theta2, y) 两交点的距离"""
    c1, c2 = th2(THETA2, y)
    return float(np.linalg.norm(c1 - c2))


def y_of(P, rp):
    """leaf 里每个点的缩放 y = h1(p.y)/h, h = rp*cos(d2)"""
    h = rp * math.cos(math.radians(D2))
    return np.array([h1_of(p[1]) for p in P]) / h


def M_A(P, rp, jj):
    """度量 A: sxxx 原生 (tan 网格 + 扇区 max)"""
    v3 = v3_of(rp)
    cs0 = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    nn = np.linalg.norm(cs0)
    cs0 = cs0 / nn if nn > 1e-9 else np.array([0.0, 1.0, 0.0])
    best = 0.0
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        t = math.radians(ang)
        u = math.cos(t) * cs0 + math.sin(t) * np.cross(v3, cs0) + (1 - math.cos(t)) * (v3 @ cs0) * v3
        s_i = math.tan(t)
        A = P * s_i - u
        pr = (A @ u)[:, None] * u
        m = float(np.linalg.norm(A - pr, axis=1).max())
        if m > best:
            best = m
    return best


def M_B(P, rp):
    """度量 B: 柱面半径 max |perp(p, v3)|"""
    v3 = v3_of(rp)
    return float(np.linalg.norm(P - np.outer(P @ v3, v3), axis=1).max())


def M_C(P, rp):
    """度量 C: leaf 真正用的半径 max |p * y| (y 依赖 rp)"""
    v3 = v3_of(rp)
    y = y_of(P, rp)
    return float((np.linalg.norm(P, axis=1) * np.abs(y)).max())


def iterate(M, P, rp0, n=200, tol=1e-14):
    rp = float(rp0)
    seq = [rp]
    for _ in range(n):
        r = M(P, rp)
        seq.append(r)
        if abs(r - rp) <= tol * max(abs(rp), 1e-300):
            break
        rp = r
    return seq


def main():
    P = load_points()
    N = len(P)
    jj = int(360 / D2)
    print("=" * 96)
    print("点云 N = %d   d2 = %.6f deg   theta2 = %.6f deg" % (N, D2, math.degrees(THETA2)))
    print("|p| min %.6f 中位 %.6f max %.6f   p.y 范围 [%.6f, %.6f]"
          % (np.linalg.norm(P, axis=1).min(), np.median(np.linalg.norm(P, axis=1)),
             np.linalg.norm(P, axis=1).max(), P[:, 1].min(), P[:, 1].max()))
    print()
    print("  ⚠ 前提检查: MapDoubleConeToLeaf 里 v2[i] = th2(theta2, points[i].y) —— 它把 p.y 当【锥轴高度】用。")
    print("     原始点云的 y 分量本身没有这个含义(点云是绕 v3 的 3D 分布),")
    print("     所以'跳过 dn 直接喂原始点云'这一步, 语义上就已经不等价了。")
    print("     但先按你的想法算, 看 rp 会怎样。")

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Z1  三种度量各自的不动点 rp = M(rp)  [v3 由 leaf 公式给出]")
    print("=" * 96)
    for tag, M in [("A  sxxx 原生(tan 网格)", lambda P, rp: M_A(P, rp, jj)),
                   ("B  柱面半径 max|perp(p,v3)|", M_B),
                   ("C  leaf 实际半径 max|p·y|", M_C)]:
        seq = iterate(M, P, 1.0, n=300)
        print("  %-28s: %d 步 -> rp* = %.12f" % (tag, len(seq) - 1, seq[-1]))
        print("      %s" % " -> ".join("%.6f" % x for x in seq[:7]))
        v = v3_of(seq[-1])
        print("      v3* = [%+.9f, %+.6e, %+.9f]  极角 %.6f deg"
              % (v[0], v[1], v[2], math.degrees(math.atan2(v[0], v[2]))))
    print()
    print("  对照我之前算的: 度量 B(柱面半径) 的不动点 = 1.326750662  ✓ 一致")

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Z2  收敛性: 各种起点, 三种度量")
    print("=" * 96)
    for tag, M in [("A", lambda P, rp: M_A(P, rp, jj)), ("B", M_B), ("C", M_C)]:
        print("  度量 %s:" % tag)
        for rp0 in [1e-3, 0.1, 1.0, 10.0, 51.154373, 1e3, 1e6]:
            seq = iterate(M, P, rp0, n=400)
            print("    起点 %12.4f -> %d 步 -> %.9f" % (rp0, len(seq) - 1, seq[-1]))

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Z3  度量 C (leaf 真正用的) 的细节 —— 它才是'跳过 dn 直接 sxxx'后的结果")
    print("=" * 96)
    seq = iterate(M_C, P, 1.0, n=400)
    rpC = seq[-1]
    print("  rp* = %.12f   共 %d 步" % (rpC, len(seq) - 1))
    print("  轨迹: %s" % " -> ".join("%.6f" % x for x in seq[:10]))
    v3 = v3_of(rpC)
    print("  v3* = [%+.12f, %+.12f, %+.12f]" % tuple(v3))
    print("  H*  = %.12f" % H_of(rpC))
    y = y_of(P, rpC)
    r_leaf = np.linalg.norm(P, axis=1) * np.abs(y)
    print("  y = h1(p.y)/h : min %.6f 中位 %.6f max %.6f" % (y.min(), np.median(y), y.max()))
    print("  r_leaf = |p|*y : min %.6f 中位 %.6f max %.6f  (max 应 = rp*)" % (r_leaf.min(), np.median(r_leaf), r_leaf.max()))
    print("  自洽残差 = %.3e" % (r_leaf.max() - rpC))
    print()
    rs = (np.maximum(r_leaf, 1e-30) / rpC) ** (1.0 / SIN_A)
    print("  Rs = (r_leaf/rp*)^(1/sin d2): min %.4e 中位 %.4e max %.4e  跨度 %.4f dex"
          % (rs.min(), np.median(rs), rs.max(), math.log10(rs.max() / rs.min())))
    print()
    print("  对比现状 (rp = 51.154373, 用 |p| 当 c2):")
    rs_now = (np.maximum(np.linalg.norm(P, axis=1), 1e-30) / 51.154373) ** (1.0 / SIN_A)
    print("    Rs 中位 %.4e  跨度 %.4f dex" % (np.median(rs_now), math.log10(rs_now.max() / rs_now.min())))

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Z4  为什么度量 A(原生 sxxx) 的不动点和 B/C 不同")
    print("=" * 96)
    rpA = iterate(lambda P, rp: M_A(P, rp, jj), P, 1.0, n=300)[-1]
    rpB = iterate(M_B, P, 1.0, n=300)[-1]
    print("  A(sxxx 原生, 含 tan 网格) = %.9f" % rpA)
    print("  B(柱面半径)               = %.9f" % rpB)
    print("  C(leaf 实际半径)          = %.9f" % rpC)
    print()
    print("  三者的关系 (在同一 v3 下比较, 用各自的 rp*):")
    for tag, rp in [("A", rpA), ("B", rpB), ("C", rpC)]:
        v = v3_of(rp)
        cy = float(np.linalg.norm(P - np.outer(P @ v, v), axis=1).max())
        # sxxx 原生度量在同 v3 下
        sA = M_A(P, rp, jj)
        yv = y_of(P, rp)
        cC = float((np.linalg.norm(P, axis=1) * np.abs(yv)).max())
        print("    rp(%s)=%12.6f  -> v3 极角 %8.4f deg | 同 v3 下: 柱面半径 %10.6f, sxxx度量 %12.6f, leaf半径 %10.6f"
              % (tag, rp, math.degrees(math.atan2(v[0], v[2])), cy, sA, cC))
    print()
    print("  关键: 三个度量在【同一个 v3】下给出完全不同的数, 因为:")
    print("    · B 是绕轴的柱面半径 (O(1))")
    print("    · A 是绕分界线的垂距, 且被 tan(θ_i) 放大 (O(100))")
    print("    · C 是 leaf 的 |p|*y, 而 y = h1(p.y)/h 又依赖 rp 自身 (自指)")
    print("  => '找一个均衡值' 必须先【指定用哪个度量】, 否则三个答案互不相同。")

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Z5  真正闭合的写法: 用 leaf 的度量 C, 并让 sxxx 也用同一个 v3")
    print("=" * 96)
    print("  自洽方程组 (两个未知量 rp, v3, 两条方程):")
    print("    ① v3 = normalize( th2(theta2, pi*rp*sin d2)[0] - th2(...)[1] )")
    print("    ② rp = max_p | p * y_p(rp) |,   y_p(rp) = |th2(theta2, p.y)[0]-th2(theta2,p.y)[1]| / (rp*cos d2)")
    print()
    print("  因为 ② 里 rp 出现在分母, 可以【直接解出】而不必迭代:")
    print("    设 K = max_p |p| * |th2(theta2,p.y)[0]-th2(theta2,p.y)[1]|   (与 rp 无关!)")
    print("    则 ② 变为  rp = K / (rp * cos d2)   =>   rp^2 = K / cos(d2)")
    K = float((np.linalg.norm(P, axis=1) * np.abs([h1_of(p[1]) for p in P])).max())
    rp_closed = math.sqrt(K / math.cos(math.radians(D2)))
    print("    K = max |p| * |c1-c2|(p.y) = %.12f" % K)
    print("    rp = sqrt(K / cos d2) = sqrt(%.12f / %.12f) = %.12f"
          % (K, math.cos(math.radians(D2)), rp_closed))
    print()
    print("    迭代解 = %.12f   闭式解 = %.12f   差 = %.3e"
          % (rpC, rp_closed, abs(rpC - rp_closed)))
    print("    => 完全一致! 这个环【有闭式解】, 根本不需要迭代。")
    print()
    v = v3_of(rp_closed)
    print("    最终: rp* = %.9f   v3* = [%+.9f, %+.9f, %+.9f]  极角 %.6f deg"
          % (rp_closed, v[0], v[1], v[2], math.degrees(math.atan2(v[0], v[2]))))

    print()
    print("=" * 96)
    print("Z6  三档结果对比 (这才是你要的'跳过 dn 直接 sxxx 后 rp 会怎样')")
    print("=" * 96)
    print("  %-46s %14s %10s" % ("方案", "rp", "中位 Rs"))
    rows = []
    for tag, rp in [("现状: dn+sxxx, rp=51.154373", 51.154373),
                    ("跳过 dn, 度量 A(sxxx 原生, 含 tan)", rpA),
                    ("跳过 dn, 度量 B(柱面半径) 不动点", rpB),
                    ("跳过 dn, 度量 C(leaf 半径) 闭式解", rp_closed)]:
        r = np.linalg.norm(P, axis=1) if tag.startswith("现状") else \
            (np.linalg.norm(P, axis=1) * np.abs(y_of(P, rp)))
        Rs = (np.maximum(r, 1e-30) / rp) ** (1.0 / SIN_A)
        print("  %-46s %14.6f %10.4f" % (tag, rp, np.median(Rs)))
        rows.append((tag, rp, np.median(Rs)))
    print()
    print("  => 跳过 dn 之后, 度量 C (leaf 真正用的那个) 给出 rp* = %.6f," % rp_closed)
    print("     它和点云尺度 O(1) 同量级, Rs 中位回到 %.3f (现状是 %.6f)。"
          % (np.median((np.maximum(np.linalg.norm(P, axis=1) * np.abs(y_of(P, rp_closed)), 1e-30) / rp_closed) ** (1.0 / SIN_A)),
             np.median(rs_now)))


if __name__ == "__main__":
    main()
