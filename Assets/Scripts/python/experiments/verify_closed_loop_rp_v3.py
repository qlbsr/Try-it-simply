# -*- coding: utf-8 -*-
"""AB: 真正闭合的环 —— 让 v3 真的进入 rp 的计算。

AA 的结论: 现在的 MapDoubleConeToLeaf 里 v3 是死代码, 所以 rp<->v3 的环是断的。
若按"本该如此"的方式闭合 (用旋转后的点算半径), 环才真正存在。本脚本解它。

闭合方式:
  ① v3 = normalize( th2(theta2, H)[0] - th2(theta2, H)[1] ),   H = pi*rp*sin(d2)
  ② 每个点的局部高度  y_p = dot(p, v3)        (绕 v3 分解, 这才是"锥轴高度")
  ③ 弦长           h1_p = |th2(theta2, y_p)[0] - th2(theta2, y_p)[1]|
  ④ 缩放           y_scale = h1_p / h,        h = rp*cos(d2)
  ⑤ 半径           c2_p = |p| * y_scale       (注: 旋转不改模长, 所以 |q*v_| = |v_|)
  ⑥ 回灌           rp <- max_p c2_p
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


def h1(Y):
    Y = np.atleast_1d(np.asarray(Y, dtype=float))
    s, c = math.sin(THETA2), math.cos(THETA2)
    Yc = Y / s
    return np.hypot(2.0 * np.arctan(Yc), 2.0 * Yc * c)


def v3_of(rp):
    c1, c2 = th2(THETA2, math.pi * rp * SIN_A)
    d = c1 - c2
    return d / np.linalg.norm(d)


def M_closed(P, rp):
    """真正闭合的映射: rp -> max_p |p| * h1(dot(p, v3(rp))) / (rp*cos d2)"""
    v3 = v3_of(rp)
    yloc = P @ v3
    return float((np.linalg.norm(P, axis=1) * h1(yloc) / (rp * COS_A)).max())


def iterate(M, P, rp0, n=500, tol=1e-15):
    rp = float(rp0)
    seq = [rp]
    for _ in range(n):
        r = M(P, rp)
        seq.append(r)
        if abs(r - rp) <= tol * max(abs(rp), 1e-300):
            break
        rp = r
    return seq


def bisect(M, P, lo, hi, n=300):
    f = lambda r: M(P, r) - r
    flo = f(lo)
    if flo * f(hi) > 0:
        return None
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


def main():
    P = load_points()
    absP = np.linalg.norm(P, axis=1)
    print("=" * 96)
    print("AB1  真正闭合的环的不动点")
    print("=" * 96)
    print("  映射 M(rp) = max_p |p| * h1(p·v3(rp)) / (rp*cos d2)")
    print()
    print("  扫 rp, 看 M(rp) 的形状:")
    grid = np.logspace(-2, 2, 25)
    print("  %12s %18s %18s" % ("rp", "M(rp)", "M(rp)-rp"))
    for r in grid:
        m = M_closed(P, r)
        print("  %12.6f %18.9f %+18.9f" % (r, m, m - r))
    print()
    rps = bisect(M_closed, P, 0.001, 100.0)
    print("  二分求根 => rp* = %.12f" % (rps if rps else float("nan")))
    if rps:
        v3 = v3_of(rps)
        yloc = P @ v3
        c2 = absP * h1(yloc) / (rps * COS_A)
        print("  残差 M(rp*) - rp* = %.3e" % (M_closed(P, rps) - rps))
        print("  v3*  = [%+.12f, %+.12f, %+.12f]  极角 %.9f deg"
              % (v3[0], v3[1], v3[2], math.degrees(math.atan2(v3[0], v3[2]))))
        print("  H*   = %.12f" % (math.pi * rps * SIN_A))
        print("  c2 = |p|*y_scale : min %.6f 中位 %.6f max %.6f  (max 应 = rp*)"
              % (c2.min(), np.median(c2), c2.max()))
        print("  局部高度 p·v3 范围 [%.6f, %.6f]" % (yloc.min(), yloc.max()))

    print()
    print("=" * 96)
    print("AB2  简单迭代会收敛吗 (不动点的稳定性)")
    print("=" * 96)
    h = 1e-6 * rps
    dM = (M_closed(P, rps + h) - M_closed(P, rps - h)) / (2 * h)
    print("  M'(rp*) = %+.9f   |M'| = %.9f" % (dM, abs(dM)))
    print("  稳定性判据: |M'(rp*)| < 1 才收敛; %s" % ("收敛" if abs(dM) < 1 else "不收敛/振荡"))
    print()
    for rp0 in [0.01, 0.1, 0.5, 1.0, 1.327, 3.783, 10.0, 51.154373, 100.0]:
        seq = iterate(M_closed, P, rp0, n=400)
        ok = abs(seq[-1] - seq[-2]) < 1e-9 if len(seq) > 1 else False
        tail = " -> ".join("%.6f" % x for x in seq[:6])
        print("    起点 %10.4f: %s%s  (%d 步, %s)"
              % (rp0, tail, " ..." if len(seq) > 6 else "", len(seq) - 1,
                 "收敛到 %.9f" % seq[-1] if ok else "未收敛(振荡)"))

    print()
    print("=" * 96)
    print("AB3  对比: 用哪个 y 当局部高度")
    print("=" * 96)
    print("  ① 原始(现状): y = p.y  (世界 y 分量)      —— v3 不参与 => 环断裂, 闭式 rp=3.782992")
    print("  ② 改正后:     y = p·v3 (绕 v3 的局部高度) —— v3 参与 => 环闭合, rp=%.9f" % rps)
    print()
    for tag, yfun in [("y = p.y (现状)", lambda rp: P[:, 1]),
                      ("y = p·v3(rp) (改正)", lambda rp: P @ v3_of(rp))]:
        K = float((absP * h1(yfun(1.0))).max())
        # 一维近似闭式
        rp1 = math.sqrt(K / COS_A)
        print("  %-24s  K(rp=1) = %12.6f   一维近似闭式 rp = %10.6f" % (tag, K, rp1))
    print()
    print("  => 两者数值不同, 且只有 ② 才是真正的自指环。")

    print()
    print("=" * 96)
    print("AB4  最终对比: 各方案的 rp 与失真")
    print("=" * 96)
    v3s = v3_of(rps)
    yloc = P @ v3s
    c2_closed = absP * h1(yloc) / (rps * COS_A)

    def spread(rp, c2, d2=math.radians(D2)):
        Rs = (np.maximum(c2, 1e-30) / rp) ** (1.0 / math.sin(d2))
        return np.median(Rs), math.log10(Rs.max() / Rs.min())

    rows = [
        ("现状: dn+sxxx, rp=51.154373, c2=|p|", 51.154373, absP),
        ("跳过 dn, 环断裂: 闭式 rp=3.782992, c2=|p|*h1(p.y)", 3.782992317953,
         absP * h1(P[:, 1]) / (3.782992317953 * COS_A)),
        ("跳过 dn, 环闭合: rp*, c2=|p|*h1(p·v3)", rps, c2_closed),
        ("参考: 柱面半径不动点 rp=1.326751, c2=|perp(p,v3)|", 1.326750662,
         np.linalg.norm(P - np.outer(P @ v3_of(1.326750662), v3_of(1.326750662)), axis=1)),
    ]
    print("  %-52s %13s %12s %12s" % ("方案", "rp", "Rs 中位", "跨度(dex)"))
    for tag, rp, c2 in rows:
        med, sp = spread(rp, c2)
        print("  %-52s %13.6f %12.6f %12.4f" % (tag, rp, med, sp))

    print()
    print("=" * 96)
    print("AB5  结论")
    print("=" * 96)
    print("  1. 你想要的'rp 与 v3 的均衡值'在【当前代码里不存在】—— v3 算完就丢, 没回灌。")
    print("  2. 把环按本意闭合后, 均衡值存在且唯一: rp* = %.9f, v3* 极角 %.6f deg"
          % (rps, math.degrees(math.atan2(v3s[0], v3s[2]))))
    print("  3. 但它的失真跨度是 %.4f dex, 比用 |p| 直接算的 1.9111 dex 更差 ——"
          % spread(rps, c2_closed)[1])
    print("     因为 h1 在 |p·v3| 大时饱和, 把远处的点压在一起。")
    print("  4. 若目标是'不失真', 正确做法是跳过整条 h1/c2 链, 令 rp = soft_max(柱面半径),")
    print("     那才是 nn_dn_sx.py 的方案 2, 且与 v3 无自指。")
    print()
    print("  5. 另外必须提醒: p.y 与世界坐标的 y 分量在本流程里【没有锥轴高度语义】,")
    print("     所以方案 ①② 都用了一个语义上无意义的量当高度。")
    print("     真正有意义的局部高度是 p·v3 —— 这也正是 ② 更合理的原因。")


if __name__ == "__main__":
    main()
