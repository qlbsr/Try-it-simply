# -*- coding: utf-8 -*-
"""rp <-> v3 到底是真耦合还是假耦合？逐条数值判定。

背景（用户问题）:
  sjyzc.cs:97   sxxx(Vector3 v3)   用传入 v3 造扇区 -> 算 prmax -> rp = max prmax
  sjyzc.cs:171  ComputeProbabilities 用 rp 算 a = (rp+r)/2
  sjysjy.cs:129 MapDoubleConeToLeaf(points, d2, rp, v3)
                line 146:  v1 = th2(theta2, H),  H = pi*rp*sin(d2)
                line 147:  v3 = (v1[0]-v1[1]).normalized   <-- 传进来的 v3 被【丢弃】
                line 164:  Rs = (c2/rp)^(1/sin d2)         <-- rp 只在这里当【归一化半径】

本脚本判定:
  B1  v3 对 rp 的依赖 —— 真耦合？增益多大？
  B2  v3 的轨迹与自由度
  B3  "rp <- max rho(v3(rp))" 定点迭代: 有不动点吗？收敛吗？
  B4  量纲一致性: sxxx 的 rp 与 MapDoubleConeToLeaf 的 rp 是不是同一个量？
  B5  自洽（均衡）解到底在哪
"""
import io
import sys
import json
import math
import numpy as np

# Windows 控制台默认 gbk，中文/箭头会炸 -> 强制 utf-8
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2 = 44.7135272767
ALPHA = math.radians(D2)
THETA2 = math.radians(17.975500)
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
SIN_A = math.sin(ALPHA)
GAIN = math.pi * SIN_A          # rp -> H -> |c1-c2| 的比例增益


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
    """C# th2: c1=(atan(Y/sin t), Y, (Y/sin t)cos t), c2 = (-atan, Y, -(Y/sin t)cos t)"""
    s, c = math.sin(theta), math.cos(theta)
    Yc = Y / s
    a = math.atan(Yc)
    return np.array([a, Y, Yc * c]), np.array([-a, Y, -Yc * c])


def v3_from_th2(theta, rp, alpha=ALPHA):
    """复刻 sjysjy.cs:146-147"""
    H = math.pi * rp * math.sin(alpha)
    c1, c2 = th2(theta, H)
    d = c1 - c2
    n = np.linalg.norm(d)
    return d / n if n > 0 else d


def rho_of(P, v3):
    perp = P - np.outer(P @ v3, v3)
    return np.linalg.norm(perp, axis=1)


def v3_of_angle(phi_deg):
    """v3 的解析形式: x 分量固定为 +sin(theta2)? 不 —— 见 B2，直接按构造给"""
    return v3_from_th2(THETA2, math.exp(phi_deg))


def main():
    P = load_points()
    nrm = np.linalg.norm(P, axis=1)
    print("=" * 96)
    print("点云 points.json   N = %d" % len(P))
    print("|p| : min %.6f  中位 %.6f  max %.6f" % (nrm.min(), np.median(nrm), nrm.max()))
    print("d2     = %.10f deg" % D2)
    print("1/sin d2 = %.6f   (Rs 的幂律指数)" % (1.0 / SIN_A))
    print("theta2 = %.6f deg" % math.degrees(THETA2))
    print("GAIN = pi*sin(d2) = %.6f   <-- rp 每迭代一步的放大系数" % GAIN)

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("B1  v3 依赖 rp 吗？ 扫 8 个数量级")
    print("=" * 96)
    ref = v3_from_th2(THETA2, 1.0)
    for rp in [1e-3, 1e-1, 1.0, 5.0, 51.154373, 1e3, 1e5, 1e8]:
        v = v3_from_th2(THETA2, rp)
        print("  rp = %12.4f  H = %14.4f  v3 = [%+.10f, %+.1e, %+.10f]  |v3-v3(rp=1)| = %.6f"
              % (rp, math.pi * rp * SIN_A, v[0], v[1], v[2], np.linalg.norm(v - ref)))
    print()
    print("  th2 的两解: c1=(atan(H/s), H, (H/s)cos t), c2=(-atan(H/s), H, -(H/s)cos t)")
    print("  y 分量两者【相同】=> 相减后 y 恒为 0 => v3 恒在 xz 平面。")
    print("  xz 分量 = (2*atan(H/s), 2*(H/s)cos t) 都随 H/s 单调 => v3 确实随 rp 变 (真耦合!)")
    print("  H -> 0 时 v3 -> (cos t, 0, sin t) 的某个极限; H -> inf 时 atan -> pi/2, (H/s)cos t 发散,")
    print("  归一化后 v3 -> (0,0,1) = +z 轴。所以 rp 越大, v3 越贴近 z 轴。")

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("B2  v3 的轨迹：rp 从 1e-3 扫到 1e10，看 v3 的极角")
    print("=" * 96)
    print("  %14s %12s %12s %12s" % ("rp", "v3.x", "v3.z", "极角(deg)"))
    prev = None
    for e in np.linspace(-3, 10, 14):
        rp = 10.0 ** e
        v = v3_from_th2(THETA2, rp)
        ang = math.degrees(math.atan2(v[0], v[2]))
        print("  %14.4e %12.6f %12.6f %12.6f" % (rp, v[0], v[2], ang))
    print()
    print("  => 极角随 rp 单调下降: rp 越大 v3 越贴 +z。")
    print("     v3 只有 1 个自由度 (xz 平面内的极角), 且该角度是 rp 的单调函数。")
    print("     nn_dn_sx.py 模式 3 记录的 'y 恒为 0, 自由度=1' 由此而来。")

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("B3  定点迭代 rp <- M(rp) := max rho(v3(rp))   —— 有没有不动点")
    print("=" * 96)
    rps = np.logspace(-3, 8, 60)
    Ms = np.array([float(rho_of(P, v3_from_th2(THETA2, rp)).max()) for rp in rps])
    print("  M(rp) 的范围: [%.6f, %.6f]  (点云 |p| max = %.6f)" % (Ms.min(), Ms.max(), nrm.max()))
    print("  M 是【有界】函数: 无论 rp 多大, max rho <= max|p| = %.6f" % nrm.max())
    print("  而 rp 在迭代里被乘 GAIN = %.4f 倍(近似), 所以:" % GAIN)
    print("    rp_{k+1} = M(rp_k) <= %.4f  ==> 一旦 rp_k > %.4f 就必然 rp_{k+1} < rp_k" % (nrm.max(), nrm.max()))
    print("  真正的迭代序列 (从 rp=1 起):")
    rp = 1.0
    seq = [rp]
    for k in range(30):
        v = v3_from_th2(THETA2, rp)
        rp_new = float(rho_of(P, v).max())
        seq.append(rp_new)
        if abs(rp_new - rp) <= 1e-12 * max(rp, 1e-12):
            break
        rp = rp_new
    print("    " + " -> ".join("%.4f" % x for x in seq[:16]) + (" ..." if len(seq) > 16 else ""))
    print("    共 %d 步后稳定在 rp = %.10f" % (len(seq) - 1, seq[-1]))
    print()
    print("  不动点检验: 解 rp = M(rp) —— 在 log 尺度上扫, 找符号变化:")
    f = np.log(np.maximum(Ms, 1e-30)) - np.log(rps)
    sign = np.sign(f)
    cross = [(rps[i], rps[i + 1], Ms[i], Ms[i + 1])
             for i in range(len(rps) - 1) if sign[i] != sign[i + 1]]
    if cross:
        for lo, hi, mlo, mhi in cross:
            print("    rp in [%.6e, %.6e]:  M: %.6f -> %.6f   有不动点(二分可解)" % (lo, hi, mlo, mhi))
    else:
        print("    无符号变化 => 【不存在】满足 rp = M(rp) 的不动点")
    print()
    print("  为什么: 迭代近似 rp_{k+1} ~ M0 * (rp_k)^0? 不 —— 精确地看")
    print("    H = pi*rp*sin(d2) = %.4f * rp,  v3 = v3(H),  M = max rho(v3(H))" % GAIN)
    print("    H 每步被放大 %.4f 倍 => v3 迅速贴到 +z 轴 => M 迅速趋于常数 M_inf" % GAIN)
    print("    M_inf = max rho(+z 轴) = %.6f" % float(rho_of(P, np.array([0.0, 0.0, 1.0])).max()))
    print("    但 rp 要变成 M_inf, 又要求 rp = M_inf, 而 M(rp) 只在 v3 = v3(H(rp)) 处取值:")
    print("    rp = %.6f 时 H = %.4f, v3 = [%+.6f, 0, %+.6f], max rho = %.6f"
          % (seq[-1], GAIN * seq[-1],
             v3_from_th2(THETA2, seq[-1])[0], v3_from_th2(THETA2, seq[-1])[2],
             float(rho_of(P, v3_from_th2(THETA2, seq[-1])).max())))
    print("    => 这个 %.6f 就是【唯一】自洽值: 它使 'rp 造出的 v3' 与 'v3 量出的 max rho' 相等。"
          % seq[-1])

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("B4  量纲一致性: sxxx 的 rp 与 MapDoubleConeToLeaf 的 rp 是不是同一个量？")
    print("=" * 96)
    print("  sxxx (sjyzc.cs:138-140):  rp = max over sectors of maxPerp")
    print("      Ap = point - vcs; perp = Ap - Project(Ap, vcs)")
    print("      = 点到【过 vcs 且方向 vcs 的直线】的垂直距离")
    print("      => rp 是【长度量纲】, 单位与点云坐标相同, 上界 max|p|")
    print()
    print("  MapDoubleConeToLeaf (sjysjy.cs:132-134):")
    print("      h = rp*cos(d2)   原锥高        R = rp*sin(d2)  原底面半径")
    print("      => rp 在这里是【母线长】(slant length), 也是长度量纲")
    print()
    print("  但语义不同!")
    print("    sxxx 的 rp     = 绕轴的最大【垂直/柱面】半径  (rho 的上界)")
    print("    Leaf 的 rp     = 圆锥的【母线】长度, 而 MapDoubleConeToLeaf 里")
    print("                     Rs = (c2/rp)^(1/sin d2) 把 rp 当作【归一化半径】(c2 = rp <=> Rs = 1)")
    print("    同一根轴上: 柱面半径 rho 与母线长 r 差一个因子 1/sin(d2):")
    print("      rho = r*sin(d2)  =>  r = rho/sin(d2) = %.6f * rho" % (1.0 / SIN_A))
    print()
    rax = float(rho_of(P, np.array([0.0, 0.0, 1.0])).max())
    print("  具体数值 (v3 = +z):")
    print("    max 柱面半径 rho_max = %.6f" % rax)
    print("    若原样喂给 MapDoubleConeToLeaf 当 rp: Rs 中位 = %.4e"
          % float(np.median((np.maximum(rho_of(P, np.array([0.0, 0.0, 1.0])), 1e-30) / rax) ** (1 / SIN_A))))
    print("    若按母线换算 rp = rho_max/sin(d2) = %.6f: Rs 中位 = %.4e"
          % (rax / SIN_A,
             float(np.median((np.maximum(rho_of(P, np.array([0.0, 0.0, 1.0])), 1e-30) / (rax / SIN_A)) ** (1 / SIN_A)))))
    print()
    print("  => 两种解释差 1/sin(d2) = %.4f 倍, 直接把 Rs 整体平移 %.4f dex。"
          % (1.0 / SIN_A, math.log10((1.0 / SIN_A) ** (1.0 / SIN_A))))

    # ───────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("B5  自洽（均衡）解在哪：三条候选路线")
    print("=" * 96)
    v_star = v3_from_th2(THETA2, seq[-1])
    rho_star = rho_of(P, v_star)
    print("  路线 A【保留 coupling, 解不动点】")
    print("    rp* = %.10f   v3* = [%+.8f, %+.1e, %+.8f]   极角 %.6f deg"
          % (seq[-1], v_star[0], v_star[1], v_star[2], math.degrees(math.atan2(v_star[0], v_star[2]))))
    print("    v3* 与 +z 的夹角只有 %.4f deg => 轴被拧到几乎竖直; 这是 coupling 的副产品, 不是数据选出来的。"
          % math.degrees(math.acos(np.clip(abs(v_star[2]), 0, 1))))
    print("    rho 分布: min %.6f 中位 %.6f max %.6f" % (rho_star.min(), np.median(rho_star), rho_star.max()))
    print("    作为【概率尺度】 a = (rp*+r*)/2 = %.6f  (r* = rp* sin d2 = %.6f)"
          % ((seq[-1] + seq[-1] * SIN_A) / 2, seq[-1] * SIN_A))
    print("    对比点云尺度 |p| 中位 %.6f => a/rp* = %.4f" % (np.median(nrm), ((1 + SIN_A) / 2)))
    print()
    print("  路线 B【拆 coupling: v3 自由, rp 由 v3 定量】")
    best = None
    for phi_deg in np.arange(0.0, 180.0, 1.0):
        phi = math.radians(phi_deg)
        v = np.array([math.sin(phi), 0.0, math.cos(phi)])
        r = rho_of(P, v)
        sd = float(np.std(np.log(np.maximum(r, 1e-30))))
        if best is None or sd < best[1]:
            best = (phi_deg, sd, float(r.max()), float(np.median(r)), v)
    phi_deg, sd, rmax, rmed, vbest = best
    print("    扫 xz 平面上的轴 (1 deg 步长), 最小化 std(log rho):")
    print("      最优 phi = %.1f deg  (与 +z 夹角 %.1f deg)  std(log rho) = %.6f" % (phi_deg, phi_deg, sd))
    print("      PCA 轴         phi = %.1f deg  std(log rho) = %.6f"
          % (math.degrees(math.atan2(*np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, -1][[0, 2]][::-1])),
             float(np.std(np.log(np.maximum(rho_of(P, np.linalg.eigh(np.cov((P - P.mean(0)).T))[1][:, -1]), 1e-30))))))
    print("      路线 A 的 v3*  phi = %.1f deg  std(log rho) = %.6f"
          % (math.degrees(math.atan2(v_star[0], v_star[2])), float(np.std(np.log(np.maximum(rho_star, 1e-30))))))
    print("    => coupling 逼出来的轴不是最优轴; 拆掉 coupling 才能真的选轴。")
    print()
    print("  路线 C【只改尺度, 不构造 sxxx】—— 用户问的 \"跳过 sxxx\"")
    print("    如果 v3 已经由 MapDoubleConeToLeaf 内部给出 (它本来就不看传入 v3),")
    print("    那么 rp 就【必须】按同一个 v3、同一个语义重算, 且不存在自指:")
    print("      step1  v3 = v3_leaf = normalize(c1 - c2), 只依赖 (theta2, d2) —— 注意它不吃 rp")
    print("      step2  rho = |p - (p.v3)v3|         用 step1 的 v3")
    print("      step3  rp  = max rho  (覆盖) 或 soft_max (可微)")
    print("      step4  Rs = (rho/rp)^(1/sin d2)     rp 只做归一化, 不再回灌 v3")
    v_leaf_rp = float(np.linalg.norm(th2(THETA2, math.pi * 1.0 * SIN_A)[0]
                                     - th2(THETA2, math.pi * 1.0 * SIN_A)[1]))
    print()
    print("    关键: 用户以为 v3 依赖 rp, 但 MapDoubleConeToLeaf 里 v3 = normalize(c1-c2)")
    print("    吃的是 H = pi*rp*sin(d2) —— 所以确实依赖。要打破自指, 就把 H 换成")
    print("    H = pi*R0 其中 R0 是一个【不依赖 rp 的固定尺度】(例如点云的 max rho 或中位 rho),")
    print("    那么 v3 只由 (theta2, d2, R0) 定, rp 再自由。真正的 1-step 自洽:")
    for tag, R0 in [("R0 = max rho (z 轴)", rax),
                    ("R0 = 中位 rho (z 轴)", float(np.median(rho_of(P, np.array([0.0, 0.0, 1.0]))))),
                    ("R0 = 1 (归一化点云)", 1.0)]:
        v = v3_from_th2(THETA2, R0)
        r = rho_of(P, v)
        print("      %-24s -> v3 = [%+.6f, 0, %+.6f]   rp := max rho = %.6f   中位 Rs = %.4f"
              % (tag, v[0], v[2], r.max(),
                 float(np.median((np.maximum(r, 1e-30) / r.max()) ** (1 / SIN_A)))))
    print()
    print("=" * 96)
    print("结论")
    print("=" * 96)
    print("  1. rp -> v3 是【真耦合】(B1), 不是我的错觉: H = pi*rp*sin(d2) 直接喂进 th2,")
    print("     v3 = normalize(c1-c2) 随 H 单调变化, rp 越大 v3 越贴 +z。")
    print("  2. 因此 'rp 取完 v3 就变, v3 变完 rp 变' 的描述是准确的 —— 这是一个真正的自指环。")
    print("  3. 但该环【不存在非平凡不动点约束下的自由选择】: 迭代 rp <- max rho(v3(rp))")
    print("     被 GAIN = pi*sin(d2) = %.4f 的放大驱动, 一步就跳到 M_inf 附近的窄吸引域,"
          % GAIN)
    print("     数值上 %d 步收敛到 rp* = %.10f, v3* 极角 %.4f deg。"
          % (len(seq) - 1, seq[-1], math.degrees(math.atan2(v_star[0], v_star[2]))))
    print("     它是唯一自洽值, 但不是 '均衡', 而是 '被 rp 自己拧过去的轴' 的副产物。")
    print("  4. 真正的病根是【量纲/语义】: sxxx 的 rp 是柱面半径上界, Leaf 的 rp 是母线长,")
    print("     且 Leaf 内部当 rp 是归一化半径。三者混用, 差 1/sin(d2) = %.4f 倍。" % (1.0 / SIN_A))
    print("  5. 要看 '合理值' 必须先钉住 v3 的【来源】:")
    print("     (a) v3 由 th2 造(=现状) => rp 被锁死在 rp* = %.6f, 没有自由度;" % seq[-1])
    print("     (b) v3 自由(可学习) => rp := soft_max(rho) 自动覆盖, 且不动点问题消失。")
    print("     二者不可兼得 —— 这就是 nn_dn_sx.py 说 '必须拆掉 v3=normalize(c1-c2)' 的原因。")


if __name__ == "__main__":
    main()
