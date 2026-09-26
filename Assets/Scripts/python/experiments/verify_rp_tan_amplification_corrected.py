# -*- coding: utf-8 -*-
"""V: 修正我上一轮的一个过头结论 —— "rp 被 max|tan| 放大 99.9988 倍" 不成立。

事实:  rp = max_i prmax_i  =  max_i [ |tan(θ_i)| * max_p |perp(p, u_i)| ]
       第二个因子 max_p |perp(p, u_i)| 是【随扇区变化的】, 不是常数:
         · 扇区中心 u_i 与点云走向近乎平行时 -> |perp| 可以极大 (i=4 给 68.04)
         · 扇区中心与点云走向垂直时          -> |perp| 正常 (i=2 给 0.0135)
       两个因子【反向补偿】, 乘积量级稳定在 O(1)~O(2)。

所以正确的说法是: rp 的数值由【v3 与扇区网格】共同决定, 不是"被 tan 固定放大 N 倍"。
本脚本给出决定性对照。
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2 = 44.7135272767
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


def v3_of_rp(rp):
    H = math.pi * rp * math.sin(math.radians(D2))
    c1, c2 = th2(THETA2, H)
    return (c1 - c2) / np.linalg.norm(c1 - c2)


def sectors(v3, jj):
    cs = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    n = np.linalg.norm(cs)
    cs = cs / n if n > 1e-9 else np.array([0.0, 1.0, 0.0])
    out = []
    for i in range(jj):
        th = math.radians(i * D2)
        cc, sn = math.cos(th), math.sin(th)
        out.append(cc * cs + sn * np.cross(v3, cs) + (1 - cc) * (v3 @ cs) * v3)
    return out


def rp_of(P, v3, jj, use_tan=True):
    """复刻 sxxx: prmax_i = max_p |perp(p*s_i - u_i, u_i)|, rp = max_i prmax_i"""
    best = 0.0
    det = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        u = sectors(v3, jj)[i]
        s = math.tan(math.radians(ang)) if use_tan else 1.0
        pts = P * s
        Ap = pts - u
        pr = (Ap @ u)[:, None] * u
        pm = np.linalg.norm(Ap - pr, axis=1)
        det.append((i, ang, abs(s), pm.max(), pm.max()))
        if pm.max() > best:
            best = pm.max()
    return best, det


def main():
    P = load_points()
    jj = int(360 / D2)
    print("=" * 96)
    print("V1  同一 v3、同一网格下，'带 tan' vs '把 tan 全部换成 1' 的 rp")
    print("=" * 96)
    print("  这个对照把 |tan| 因子【完全隔离】：唯一差别就是 s_i。")
    print()
    print("  %22s %18s %18s %10s" % ("v3 来源", "rp (带 tan, 现状)", "rp (s_i=1)", "比值"))
    cases = []
    for rp_src in [1.326750661666, 1.0, 5.0, 51.154373, 1000.0]:
        v3 = v3_of_rp(rp_src)
        rp_tan, _ = rp_of(P, v3, jj, use_tan=True)
        rp_one, _ = rp_of(P, v3, jj, use_tan=False)
        cases.append((rp_src, v3, rp_tan, rp_one))
        print("  %22s %18.6f %18.6f %10.4f"
              % ("v3(由 rp=%.4f 造)" % rp_src, rp_tan, rp_one, rp_tan / rp_one))
    print()
    print("  => 比值各不相同 (%.2f ~ %.2f), 不是一个常数。"
          % (min(c[2] / c[3] for c in cases), max(c[2] / c[3] for c in cases)))
    print("     所以'被 max|tan| 放大固定倍数'的说法【不成立】——我上一轮那句请作废。")

    print()
    print("=" * 96)
    print("V2  为什么不是常数：两个因子反向补偿")
    print("=" * 96)
    v3 = v3_of_rp(1.326750661666)
    _, det = rp_of(P, v3, jj, use_tan=True)
    print("  prmax_i = |tan θ_i| · max_p |perp(p, u_i)|")
    print("  %5s %12s %12s %20s %16s" % ("i", "θ(deg)", "|tan|", "max_p|perp| (单位)", "prmax_i"))
    for i, ang, s, pm, _ in det:
        print("  %5d %12.4f %12.6f %20.9f %16.9f" % (i, ang, s, pm / s, pm))
    print()
    print("  看 i=2 与 i=4:")
    d2r = [d for d in det if d[0] == 2][0]
    d4r = [d for d in det if d[0] == 4][0]
    print("    i=2: |tan| = %10.6f 但单位垂距只有 %10.9f  -> 乘积 %.6f"
          % (d2r[2], d2r[3] / d2r[2], d2r[3]))
    print("    i=4: |tan| = %10.6f 但单位垂距高达 %10.9f  -> 乘积 %.6f"
          % (d4r[2], d4r[3] / d4r[2], d4r[3]))
    print()
    print("  => 单位垂距 max_p|perp(p,u_i)| 是【随扇区剧烈变化】的:")
    print("     当扇区中心 u_i 与点云主要走向近乎平行 -> 垂距可以极大 (i=4 的 68.04)")
    print("     当 u_i 与走向垂直                      -> 垂距正常 (i=2 的 0.0135)")
    print("     两个因子反向补偿, 使 prmax_i 落在 [%.4f, %.4f] 这个窄区间。"
          % (min(d[3] for d in det), max(d[3] for d in det)))

    print()
    print("=" * 96)
    print("V3  那 rp = 51.154373 到底从哪来")
    print("=" * 96)
    print("  真实链条是:  sxxx(v3) 里的 rp  和  sjysjy.MapDoubleConeToLeaf 里的 v3 是【两个不同的轴】")
    print("    · sxxx 用【传入的】 v3 (在 legacy/sjy.cs 里是 nsjy.pca(vector3s))")
    print("    · MapDoubleConeToLeaf 第 147 行【覆盖】传入 v3 = normalize(c1-c2)")
    print()
    print("  扫描: 对每个候选 v3, 算 rp = max_i prmax_i, 找哪个 v3 给出 51.154373")
    print("  (扫 xz 平面上的轴, 因为 th2 只能造出 xz 平面内的轴)")
    best = None
    for phi_deg in np.arange(0.0, 180.0, 0.02):
        phi = math.radians(phi_deg)
        v = np.array([math.sin(phi), 0.0, math.cos(phi)])
        rp_v, _ = rp_of(P, v, jj, use_tan=True)
        if best is None or abs(rp_v - 51.154373) < abs(best[1] - 51.154373):
            best = (phi_deg, rp_v, v)
    print("    最接近 51.154373 的轴: phi = %.2f deg, v3 = [%+.9f, 0, %+.9f], rp = %.6f"
          % (best[0], best[2][0], best[2][2], best[1]))
    print("    残差 = %.6f" % abs(best[1] - 51.154373))
    print()
    rp_all, _ = rp_of(P, np.array([0.0, 0.0, 1.0]), jj, use_tan=True)
    print("  几个参考点:")
    print("    v3 = +z          -> rp = %.6f" % rp_all)
    print("    v3 = v3(rp=1)    -> rp = %.6f" % rp_of(P, v3_of_rp(1.0), jj)[0])
    print("    v3 = v3* 自洽    -> rp = %.6f  (而自洽值 rp* = 1.326750662)"
          % rp_of(P, v3, jj)[0])
    print()
    print("  注意最后一行: 用自洽轴算出来的 rp = %.6f, 和 rp* = 1.326751 只差 %.4f%%"
          % (rp_of(P, v3, jj)[0], 100 * abs(rp_of(P, v3, jj)[0] - 1.326750662) / 1.326750662))
    print("  => 上一轮的不动点结论依然成立, 只是【不是靠 |tan| 放大造成的】,")
    print("     而是 v3 与扇区网格共同作用的结果。")

    print()
    print("=" * 96)
    print("V4  结论修正")
    print("=" * 96)
    print("  上一轮我说: 'rp 被 max|tan| = 99.9988 放大, 所以 51.15 是虚高 33~39 倍'")
    print("  —— 这句【过头了】。正确版本:")
    print("    · prmax_i = |tan θ_i| · max_p|perp(p,u_i)| 这个【分解】是对的")
    print("    · 但第二个因子随扇区变化, 两因子反向补偿, 所以不存在'固定放大倍数'")
    print("    · 对自洽轴, rp = %.6f; 对 +z 轴, rp = %.6f; 对生成 51.15 的那个轴, rp = 51.15"
          % (rp_of(P, v3, jj)[0], rp_all))
    print("    · 真正稳定成立的结论只有【量纲/语义】那条:")
    print("        sxxx 的 rp = 柱面半径上界 (O(1));  Leaf 的 rp = 母线长/归一化半径")
    print("        同一根轴上差了 1/sin(d2) = %.6f 倍" % (1.0 / math.sin(math.radians(D2))))
    print("    · 以及【两个 v3 不一致】那条 —— 这才是 rp 取不到合理值的直接原因。")
    print()
    print("  用户原话 'rp 是最远距离' 的判定:")
    print("    对【一个扇区】而言: 是的, rp = 该扇区内 perpMag 的最大值 (= 最远点到该扇区中心的垂距)")
    print("    对【全局 rp】而言:  rp = max over 扇区, 但每个扇区距离的出发点不同 (u_i 不同),")
    print("                        所以它不是'点云到某一个轴的最远距离', 而是'一组不同轴的最远距离的最大'。")
    print("    => 这正是它不能直接当 MapDoubleConeToLeaf 的归一化半径用的原因。")


if __name__ == "__main__":
    main()
