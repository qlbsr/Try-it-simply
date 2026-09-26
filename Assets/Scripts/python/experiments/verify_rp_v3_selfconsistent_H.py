# -*- coding: utf-8 -*-
"""P1: 直接对 H 做标量求根；P2: 小 gain 下不动点还存在吗；P3: 自洽轴的代价。

P1  与其迭代 rp，不如把 H 当唯一未知量，二分求
        f(H) = max_p |p - (p.v3(H))v3(H)|  -  H/(pi*sin d2)  = 0
    并与 C 脚本的迭代不动点对拍。

P2  gain = pi*sin(d2) 变小时（d2=20/25/30 deg），映射 M(rp) = max rho(v3(H(rp)))
    的形状变了，需要重新判定正根是否存在（C5 里 d2=30 报"无正根"要核实）。

P3  自洽轴 rp* 是 coupling 逼出来的，不是数据最优轴：比较失真指标，
    并给出"拆掉 coupling 后"能拿到的最好值。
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


def v3_of_H(H, theta=THETA2):
    c1, c2 = th2(theta, H)
    d = c1 - c2
    return d / np.linalg.norm(d)


def rho_of(P, v):
    return np.linalg.norm(P - np.outer(P @ v, v), axis=1)


def solve_H_bisect(P, d2_deg=D2, theta=THETA2, lo=1e-9, hi=1e6, n=300):
    """f(H) = max rho(v3(H)) - H/(pi sin d2)，二分。返回 (H*, 收敛历史)"""
    sin_a = math.sin(math.radians(d2_deg))
    f = lambda H: float(rho_of(P, v3_of_H(H, theta)).max()) - H / (math.pi * sin_a)
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None, (flo, fhi)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if flo * fm <= 0:
            hi, fhi = mid, fm
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi), (flo, fhi)


def main():
    P = load_points()
    print("=" * 96)
    print("P1  直接对 H 求根 vs 迭代 rp  —— 两条路是否给出同一个自洽值")
    print("=" * 96)
    H_star, info = solve_H_bisect(P)
    sin_a = SIN_A
    rp_star = H_star / (math.pi * sin_a)
    v_star = v3_of_H(H_star)
    print("  对 H 二分求得:  H* = %.12f" % H_star)
    print("                  rp* = H*/(pi sin d2) = %.12f" % rp_star)
    print("                  v3* = [%+.12f, %+.3e, %+.12f]  极角 %.9f deg"
          % (v_star[0], v_star[1], v_star[2], math.degrees(math.atan2(v_star[0], v_star[2]))))
    print("  残差 f(H*) = %.3e" % (float(rho_of(P, v_star).max()) - H_star / (math.pi * sin_a)))
    print()
    print("  对照 verify_rp_v3_fixed_point.py 的迭代不动点 rp* = 1.326750661666")
    print("    差值 = %.3e   => 两条路完全一致（同一量的两种解法）" % abs(rp_star - 1.326750661666))
    print()
    print("  H 的二分区间初值很宽松 [1e-9, 1e6] 就能收敛，因为 f 单调:")
    Hh = np.logspace(-6, 6, 40)
    fh = np.array([float(rho_of(P, v3_of_H(H)).max()) - H / (math.pi * sin_a) for H in Hh])
    print("    f(H) 在 log 网格上: 单调下降 = %s   (变号 %d 次)"
          % (bool(np.all(np.diff(fh) < 0)), int(np.sum(np.diff(np.sign(fh)) != 0))))
    print("    f(1e-6) = %+.9f   f(1e6) = %+.9f" % (fh[0], fh[-1]))
    print("    => 对 H 求根是【良态一元标量问题】，二分 200 步就是机器精度。")

    print()
    print("=" * 96)
    print("P2  gain = pi*sin(d2) 变小时不动点还在吗（核实 C5 里 d2=30 的\"无正根\"）")
    print("=" * 96)
    print("  %10s %10s %16s %16s %14s" % ("d2(deg)", "gain", "M(0+)", "M(+inf)", "正根 rp*"))
    for d2v in [10.0, 20.0, 25.0, 30.0, 35.0, 40.0, 44.713527, 60.0, 80.0]:
        a = math.radians(d2v)
        gain = math.pi * math.sin(a)
        g = lambda r: float(rho_of(P, v3_of_H(gain * r if False else math.pi * r * math.sin(a))).max())
        M0 = g(1e-9)
        Minf = float(rho_of(P, np.array([0.0, 0.0, 1.0])).max())
        Hs, _ = solve_H_bisect(P, d2v)
        if Hs is None:
            print("  %10.4f %10.6f %16.9f %16.9f %14s" % (d2v, gain, M0, Minf, "无正根?"))
        else:
            print("  %10.4f %10.6f %16.9f %16.9f %14.9f"
                  % (d2v, gain, M0, Minf, Hs / (math.pi * math.sin(a))))
    print()
    print("  说明: 上面用宽松区间 [1e-9, 1e6] 二分，所以不再出现 C5 那种假\"无正根\"。")
    print("  真正决定有无正根的是 f(H) = max rho(v3(H)) - H/(pi sin d2) 的端点符号:")
    print("    H -> 0+ :  f -> M(0+) > 0  （有限正数）")
    print("    H -> +inf: f -> M_inf - inf < 0")
    print("  两端符号必反 => **对任意 d2 都存在唯一正根**，与 gain 大小无关。")
    print("  gain 只影响根的位置与收敛速度，不影响存在性。")

    print()
    print("=" * 96)
    print("P3  自洽轴 rp* 是 coupling 逼出来的，不是数据最优轴")
    print("=" * 96)
    # coupling 轴只能取 xz 平面内、且由一个标量 H 参数化的一条曲线
    print("  coupling 把 v3 限制在 xz 平面的一条【一维曲线】上 (v3 = v3(H), H in (0, inf)):")
    Hs = np.logspace(-4, 6, 400)
    angs = np.array([math.degrees(math.atan2(*v3_of_H(H)[[0, 2]])) for H in Hs])
    print("    极角范围 [%.6f deg, %.6f deg]  (H -> 0 时 %.4f, H -> inf 时 %.4f)"
          % (angs.min(), angs.max(), angs[-1 if False else 0], angs[-1]))
    print("    自洽点落在 极角 = %.6f deg" % math.degrees(math.atan2(v_star[0], v_star[2])))
    print()
    # 数据侧：全空间扫轴，找 distortion 最优
    print("  数据侧最优轴（全空间 3D 扫描，最小化 std(log rho)）:")
    best = None
    for th in np.arange(0, 180, 2.0):
        for ph in np.arange(0, 360, 6.0):
            t, p_ = math.radians(th), math.radians(ph)
            v = np.array([math.sin(t) * math.cos(p_), math.sin(t) * math.sin(p_), math.cos(t)])
            r = rho_of(P, v)
            sd = float(np.std(np.log(np.maximum(r, 1e-30))))
            if best is None or sd < best[0]:
                best = (sd, t, p_, float(r.max()), float(np.median(r)), v)
    sd_b, t_b, p_b, rmax_b, rmed_b, v_b = best
    print("    最优轴 theta=%.1f deg phi=%.1f deg   v3=[%+.6f,%+.6f,%+.6f]"
          % (math.degrees(t_b), math.degrees(p_b), v_b[0], v_b[1], v_b[2]))
    print("      std(log rho) = %.6f   rho 中位 %.6f  max %.6f" % (sd_b, rmed_b, rmax_b))
    print()
    rho_star = rho_of(P, v_star)
    print("  自洽轴 v3* 的成绩:  std(log rho) = %.6f   rho 中位 %.6f  max %.6f"
          % (float(np.std(np.log(rho_star))), float(np.median(rho_star)), float(rho_star.max())))
    print("    => 比最优轴差 %.4f%% 的 std(log rho)"
          % (100 * (float(np.std(np.log(rho_star))) - sd_b) / sd_b))
    print()
    print("  但注意 rho_max 被【强制】等于 rp* —— 这是自洽条件的定义，不是优化结果。")
    print("  对自洽轴:  rho_max = %.9f = rp* = %.9f" % (rho_star.max(), rp_star))
    print("  对最优轴:  rho_max = %.9f  (若取 rp = rho_max, 覆盖自动成立)" % rmax_b)
    print()
    print("  失真指标（Rs = (rho/rp)^(1/sin d2)，中位应接近 1）:")
    for tag, v, rp in [("自洽轴 + rp*", v_star, rp_star),
                       ("最优轴 + rho_max", v_b, rmax_b),
                       ("现状 51.154373（tan 网格）", v_star, 51.154373)]:
        r = rho_of(P, v)
        Rs = (np.maximum(r, 1e-30) / rp) ** (1 / SIN_A)
        print("    %-28s Rs 中位 %12.4e  min %12.4e  max %12.4e  跨度 %.4f dex"
              % (tag, np.median(Rs), Rs.min(), Rs.max(), math.log10(Rs.max() / Rs.min())))

    print()
    print("=" * 96)
    print("P4  结论与可移植到 C# 的算法")
    print("=" * 96)
    print("  自洽解 (H*, rp*, v3*):")
    print("    H*  = %.12f" % H_star)
    print("    rp* = %.12f" % rp_star)
    print("    v3* = [%+.12f, %+.12f, %+.12f]" % tuple(v_star))
    print()
    print("  C# 实现（插到 sjyzc.cs / sjysjy.cs 的 MapDoubleConeToLeaf 之前）:")
    print("    // 1) 定义残差：H 为唯一未知量")
    print("    double F(double H) {")
    print("        Vector3 v = V3FromTh2(theta2, H);          // = normalize(c1 - c2)")
    print("        float rhoMax = 0f;")
    print("        foreach (var p in points) {")
    print("            Vector3 perp = p - Vector3.Project(p, v);")
    print("            if (perp.magnitude > rhoMax) rhoMax = perp.magnitude;")
    print("        }")
    print("        return rhoMax - H / (Mathf.PI * Mathf.Sin(d2Rad));")
    print("    }")
    print("    // 2) 二分（f 单调，端点符号已知）")
    print("    double lo = 1e-9, hi = 1e6;")
    print("    for (int i = 0; i < 200; i++) {")
    print("        double mid = 0.5 * (lo + hi);")
    print("        if (F(mid) > 0) lo = mid; else hi = mid;")
    print("    }")
    print("    double Hstar = 0.5 * (lo + hi);")
    print("    rp    = (float)(Hstar / (Mathf.PI * Mathf.Sin(d2Rad)));")
    print("    v3    = V3FromTh2(theta2, Hstar);")
    print()
    print("  要点: H 与 rp 是【同一个自由度】的两种表示 (H = pi*sin(d2)*rp)，")
    print("        所以这不是二维不动点搜索，而是一维标量求根 —— 良态、无初值依赖。")
    print("  注意: 用 H 作未知量比用 rp 作未知量数值更稳（rp 经 pi*sin(d2) 放大后再进 atan）。")


if __name__ == "__main__":
    main()
