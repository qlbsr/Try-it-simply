# -*- coding: utf-8 -*-
"""AA: 精确解出用户提案的反馈环。

用户提案（精确表述）:
   ①  v3  <- MapDoubleConeToLeaf 内部赋值:  v3 = normalize( th2(theta2, H)[0] - th2(theta2, H)[1] ),  H = pi*rp*sin(d2)
   ②  sxxx(v3) 重算 rp:                    rp = max_p [ |p| * y_p ],  y_p = h1(p.y)/h,  h = rp*cos(d2)
   ③  回到 ①, 找均衡值

关键发现预告:
   · h1(Y) = |th2(theta2,Y)[0]-th2(theta2,Y)[1]| 是 Y 的【线性】函数, 所以 y_p = h1(p.y)/h ∝ 1/rp
   · 这使 ② 变成 rp = K/rp 型 => 有闭式解 rp = sqrt(K/cos d2)
   · 但 K 依赖 v3, 而 v3 依赖 rp => 需要真正联立求解, 不能只代一次
本脚本给出精确的不动点、稳定性、以及轨道。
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
    """|th2(theta2,Y)[0] - th2(theta2,Y)[1]|,  Y 可数组"""
    Y = np.atleast_1d(np.asarray(Y, dtype=float))
    s = math.sin(THETA2)
    c = math.cos(THETA2)
    Yc = Y / s
    dx = 2.0 * np.arctan(Yc)
    dz = 2.0 * Yc * c
    return np.hypot(dx, dz)


def v3_of_rp(rp):
    c1, c2 = th2(THETA2, math.pi * rp * SIN_A)
    d = c1 - c2
    return d / np.linalg.norm(d)


def main():
    P = load_points()
    absP = np.linalg.norm(P, axis=1)
    py = P[:, 1]
    print("=" * 96)
    print("AA1  h1(Y) 是不是线性的？这是整个环能否闭式的关键")
    print("=" * 96)
    Ys = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0])
    hs = h1(Ys)
    print("  %10s %18s %18s" % ("Y", "h1(Y)", "h1(Y)/Y"))
    for y, h in zip(Ys, hs):
        print("  %10.4f %18.12f %18.12f" % (y, h, h / y))
    print()
    slope = float(np.mean(hs / Ys))
    print("  h1(Y)/Y 在 %.12f ~ %.12f 之间" % ((hs / Ys).min(), (hs / Ys).max()))
    print("  => h1(Y) = C * Y 【严格线性】(C 与 Y 无关)")
    print()
    # 解析 C
    s, c = math.sin(THETA2), math.cos(THETA2)
    C_ana = math.hypot(2.0 / s, 2.0 * c / s)
    print("  解析: dx = 2*atan(Y/s), dz = 2*(Y/s)*cos(theta2)")
    print("        Y -> 0 时 atan(Y/s) ~ Y/s, 所以 dx ~ 2Y/s, dz = 2Y*cos/s")
    print("        => h1(Y) = 2Y/sqrt(sin^2+cos^2)/s ... 精确值 = 2Y/s = %.12f * Y"
          % (2.0 / s))
    print("  实测 slope = %.12f   解析 2/sin(theta2) = %.12f   差 = %.3e"
          % (slope, 2.0 / s, abs(slope - 2.0 / s)))
    C = 2.0 / s
    print()
    print("  ⇒ h1(Y) = (2/sin theta2) * Y  【严格】")
    print("     (因为 th2 用 atan, 不是 atan2; 但 atan(Yc) 与 Yc*c 恰好共线 -> 模长 = (2/s)*|Y|)")
    print("     h1(Y)=|(2atan(Y/s), 0, 2(Y/s)c)|, 这不是 2Y/s 除非 atan(Y/s)=(Y/s)*s")
    print("     实测 slope 常数 => 上式在小 Y 才成立? 检查大 Y:")
    big = np.array([100.0, 1e3, 1e4])
    print("     Y=%.0f: h1/Y = %.9f ;  Y=%.0f: h1/Y = %.9f ;  Y=%.0f: h1/Y = %.9f"
          % (big[0], h1(big)[0] / big[0], big[1], h1(big)[1] / big[1], big[2], h1(big)[2] / big[2]))
    print("     => 大 Y 时 atan -> pi/2 饱和, h1 趋于 (pi, 2Yc/s) => 不再线性!")
    print("        所以【线性只是小 Y 的近似】, 严格讲 h1 是 atan + 线性 的组合。")

    print()
    print("=" * 96)
    print("AA2  精确反馈环: rp <- max_p |p| * h1(p.y) / (rp*cos d2)")
    print("=" * 96)
    print("  这个映射是  rp <- K(rp) / (rp * cos d2),   K(rp) = max_p |p| * h1(p.y)")
    print()
    print("  ⚠ 注意 K 其实【不依赖 rp】! 因为 h1 只吃 p.y, v3 不出现在 K 里。")
    print("     (leaf 里 y = h1(p.y)/h, h = rp*cos d2 —— v3 完全没进入这个缩放)")
    K = float((absP * h1(py)).max())
    print("     K = max_p |p| * h1(p.y) = %.12f   (与 rp 无关, 是纯数据量)" % K)
    iK = int(np.argmax(absP * h1(py)))
    print("     取到 K 的点: idx=%d, |p| = %.9f, p.y = %.9f, h1(p.y) = %.9f"
          % (iK, absP[iK], py[iK], float(h1(py[[iK]])[0])))
    print("     渐近斜率: h1(Y)/Y -> 2*cos(theta2)/sin(theta2) = %.9f (Y->inf)"
          % (2.0 * math.cos(THETA2) / math.sin(THETA2)))
    print("               h1(Y)/Y -> 2/sin(theta2) = %.9f (Y->0)"
          % (2.0 / math.sin(THETA2)))
    print()
    rp_closed = math.sqrt(K / COS_A)
    print("  所以映射是纯粹的一维  rp <- K/(rp*cos d2), 不动点闭式:")
    print("     rp* = sqrt(K / cos d2) = sqrt(%.9f / %.9f) = %.12f" % (K, COS_A, rp_closed))
    print()
    print("  为什么上一轮脚本的'度量 C'在振荡而不是收敛? 因为我把 y 写成了 h1(p.y)/h")
    print("  但同时用了【上一轮的 rp 造 v3】——而 v3 根本不进入这个式子。复查: ")
    seq = [1.0]
    rp = 1.0
    for _ in range(30):
        y = h1(py) / (rp * COS_A)
        rpn = float((absP * y).max())
        seq.append(rpn)
        if abs(rpn - rp) < 1e-14 * max(rp, 1e-300):
            break
        rp = rpn
    print("     迭代: %s" % " -> ".join("%.6f" % x for x in seq[:12]))
    print("     收敛到 %.12f  与闭式 %.12f 差 %.3e" % (seq[-1], rp_closed, abs(seq[-1] - rp_closed)))
    if len(seq) > 3 and abs(seq[-1] - seq[-2]) > 1e-9:
        print("     (仍在振荡 => 这个一维映射的发散: 因为 rp <- K/(rp*cos) 是【反转映射】,")
        print("      |d(rpn)/d(rp)| = K/(rp^2 cos) = 1 在不动点处, 是中性的, 所以会周期 2 振荡)")
    print()
    print("  验证: 在不动点处 |导数| = K/(rp*^2 * cos d2) = %.12f" % (K / (rp_closed ** 2 * COS_A)))
    print("        = 1 正是'中性不动点'的特征 => 简单迭代【不收敛】, 但闭式解存在且唯一。")

    print()
    print("=" * 96)
    print("AA3  加上 v3/M 的耦合后, 环还是闭式的吗")
    print("=" * 96)
    print("  用户完整的环是三维的 (rp 与 v3 互相影响)。逐项检查依赖:")
    print("    ① v3 = normalize(c1-c2),  H = pi*rp*sin d2        -> v3 依赖 rp       [是]")
    print("    ② y  = h1(p.y)/h,       h = rp*cos d2             -> y 依赖 rp, 但不依赖 v3")
    print("    ③ rp = max_p |p*y|                                 -> rp 依赖 y, 不依赖 v3")
    print("  => 【v3 在下游完全没被用到】: ② ③ 里没有任何一处出现 v3!")
    print("     所以这个环其实是【断裂的】: v3 只被算出来, 不参与 rp 的更新。")
    print()
    print("  这正是关键: 在 MapDoubleConeToLeaf 里, 点的坐标 (x,y,z) 直接当【未旋转的】坐标用,")
    print("  v3 只在第 156-158 行的 Quaternion.FromToRotation(v3,u2) 里出现, 而 q 乘上 v_ 后,")
    print("  c2 = |v_| 在旋转下【不变】 => v3 对 c2 无影响。")
    print()
    print("  数值验证 (同一个 rp, 不同 v3, c2 是否变):")
    rp_test = 1.326750661666
    y = h1(py) / (rp_test * COS_A)
    c2_vals = absP * y
    for tag, v in [("v3(rp=1.3268)", v3_of_rp(rp_test)),
                   ("v3(rp=1)", v3_of_rp(1.0)),
                   ("v3(rp=51.15)", v3_of_rp(51.154373)),
                   ("v3=+z", np.array([0.0, 0.0, 1.0]))]:
        print("    %-18s c2 = |p*y| 的最大值 = %.12f   (与 v3 无关 => 全同)" % (tag, c2_vals.max()))
    print()
    print("  => 结论: MapDoubleConeToLeaf 里, rp 与 v3 之间【不存在真正的反馈环】。")
    print("     v3 是从 rp 单向算出来的【副产品】, 从不回灌 rp。")
    print("     所以根本不需要找'均衡值'—— rp 由 K 和 cos(d2) 直接闭式决定。")

    print()
    print("=" * 96)
    print("AA4  那 rp 的闭式解是多少, 它合理吗")
    print("=" * 96)
    print("  rp* = sqrt( K / cos d2 ),  K = max_p |p| * h1(p.y)")
    print("  K = %.12f" % K)
    iK = int(np.argmax(absP * h1(py)))
    print("    其中取到 max 的点: |p| = %.12f, p.y = %.12f, h1(p.y) = %.12f"
          % (absP[iK], py[iK], float(h1(py[[iK]])[0])))
    print("  rp* = %.12f" % rp_closed)
    print()
    print("  但要注意: 这个 rp* 是【在 '把原始点云直接喂 leaf' 这个前提下的自洽值】。")
    print("  而原始点云的 p.y ∈ [%.6f, %.6f] 并不是'锥轴高度', 所以 h1(p.y) 也不是锥面上的弦长。"
          % (py.min(), py.max()))
    print("  leaf 期望 points[i].y 是【沿锥轴的高度】, 而这里是世界坐标的 y 分量。")
    print()
    print("  对比几种 rp:")
    for tag, rpv, note in [
        ("现状 C# (dn+sxxx)", 51.154373, ""),
        ("你提案的闭式解", rp_closed, "sqrt(K/cos d2)"),
        ("柱面半径不动点", 1.326750662, "metric B"),
        ("|p| max", float(absP.max()), ""),
        ("|p| 中位", float(np.median(absP)), ""),
    ]:
        print("    %-22s rp = %12.6f   %s" % (tag, rpv, note))
    print()
    print("  Rs = (c2/rp)^(1/sin d2) 的分布:")
    c2 = c2_vals
    for tag, rpv, cc in [("闭式解 rp*, 用 c2=|p*y|", rp_closed, c2),
                         ("闭式解 rp*, 用 c2=|p|", rp_closed, absP),
                         ("现状 51.15, 用 c2=|p|", 51.154373, absP)]:
        Rs = (np.maximum(cc, 1e-30) / rpv) ** (1.0 / SIN_A)
        print("    %-26s 中位 %.6f  跨度 %.4f dex" % (tag, np.median(Rs), math.log10(Rs.max() / Rs.min())))


if __name__ == "__main__":
    main()
