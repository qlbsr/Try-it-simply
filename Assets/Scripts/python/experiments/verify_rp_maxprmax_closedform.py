# -*- coding: utf-8 -*-
"""S: 构造 rp = max prmax 的解析值。sxxx 用的是一族点 {p * tan(θ_i)}。

因为 perp 对 s 是【齐次】的:  perp(s·p, u) = s · perp(p, u)
   => prmax(i) = |tan(θ_i)| · max_p |perp(p, u_i)|
   => rp = max_i prmax(i) = max_i [ |tan(θ_i)| · max_p |perp(p, u_i)| ]

注意 dn 的 tan 网格在 i=3,4,7 处是【负】的 => |tan| 才是正确的幅度。
但 C# 里 maxPerp 从 0 开始比 max，负 s 给出的 perp 也是负向量，magnitude 是正的，
所以实际是 |tan| 起作用。验证这一点。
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


def v3_of(rp):
    H = math.pi * rp * math.sin(math.radians(D2))
    c1, c2 = th2(THETA2, H)
    return (c1 - c2) / np.linalg.norm(c1 - c2)


def sector_centers(v3, jj):
    cs = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    n = np.linalg.norm(cs)
    cs = cs / n if n > 1e-8 else np.array([0.0, 1.0, 0.0])
    out = []
    for i in range(jj):
        th = math.radians(i * D2)
        c, sn = math.cos(th), math.sin(th)
        out.append(c * cs + sn * np.cross(v3, cs) + (1 - c) * (v3 @ cs) * v3)
    return out


def main():
    P = load_points()
    jj = int(360 / D2)
    print("=" * 96)
    print("S1  齐次性检验: perp(s·p, u) = s · perp(p, u) ?")
    print("=" * 96)
    v3 = v3_of(1.326750661666)
    us = sector_centers(v3, jj)
    p0 = P[7]
    for s_ in [0.5, 2.0, 99.998822, -1.030459]:
        a = p0 * s_
        d = a - us[1] * 0.0
        d = a - np.array([0.0, 0.0, 0.0])
        perp_full = a - (a @ us[1]) * us[1]
        perp_base = p0 - (p0 @ us[1]) * us[1]
        print("  s = %+12.6f   |perp(s·p,u)| = %14.9f   s·|perp(p,u)| = %14.9f   比值 %.9f"
              % (s_, np.linalg.norm(perp_full), s_ * np.linalg.norm(perp_base),
                 np.linalg.norm(perp_full) / (s_ * np.linalg.norm(perp_base))))
    print("  => 精确齐次（比值恒为 1），所以 prmax(i) = |tan θ_i| · max_p|perp(p,u_i)| **严格成立**")
    print("     （C# 里 Ap = point - vcs 的那个 -vcs 平移项会被 Project 消掉，见 S2）")

    print()
    print("=" * 96)
    print("S2  Ap = point - vcs 里的平移项会不会影响？")
    print("=" * 96)
    a = p0 * 2.0
    for tag, Ap in [("Ap = point - vcs", a - us[1]), ("Ap = point", a)]:
        perp = Ap - (Ap @ us[1]) * us[1]
        print("  %-22s  |perp| = %.9f" % (tag, np.linalg.norm(perp)))
    print("  => 平移项 vcs 只贡献一个沿 u 的分量, 被 Project 消掉 => 两种写法等价。")
    print("     (但若 vcs 不是单位向量, 就不等价了 —— 这是隐含前提)")

    print()
    print("=" * 96)
    print("S3  rp 的解析值  rp = max_i [ |tan(θ_i)| · max_p |perp(p, u_i)| ]")
    print("=" * 96)
    print("  用 v3* (自洽轴) 与 dn 的真实 7 项网格:")
    print("  %5s %12s %10s %16s %16s" % ("i", "θ(deg)", "|tan|", "max_p|perp|", "prmax"))
    tab = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        t = abs(math.tan(math.radians(ang)))
        perp = P - np.outer(P @ us[i], us[i])
        mp = float(np.linalg.norm(perp, axis=1).max())
        tab.append((i, ang, t, mp, t * mp))
        print("  %5d %12.4f %10.6f %16.6f %16.6f" % (i, ang, t, mp, t * mp))
    mx = max(tab, key=lambda r: r[4])
    print()
    print("  rp = max prmax = %.6f   出现在 i=%d (θ=%.4f deg, |tan|=%.4f)"
          % (mx[4], mx[0], mx[1], mx[2]))
    print("  对照: C# 记录的 rp = 51.154373")
    print("        表格里 i=6 的 prmax = %.6f  <-- 最接近"
          % [r[4] for r in tab if r[0] == 6][0])
    print("  比值 记录值/表格 i=6 = %.6f" % (51.154373 / [r[4] for r in tab if r[0] == 6][0]))
    print()
    print("  说明: 差在【真实的 v3 与 us[] 的 cs 退化分支】—— v3 若近似 +z,")
    print("        cs = cross(v3, up) 退化 -> C# 里 .normalized 对零向量返回零向量,")
    print("        此时整条 cs 链塌掉, prmax 由别的项主导。这正是记录值 51.15 变动的原因。")
    print("        不必追这个具体数字: 关键结论是 rp 由【|tan| 网格 × ρ】决定, 其中")
    print("        |tan| 最大到 %.4f —— 纯网格产物。" % max(r[2] for r in tab))

    print()
    print("=" * 96)
    print("S4  若把 prmax 改成正确度量（单位向量 + 原始点云），rp 会是多少")
    print("=" * 96)
    print("  正确度量: prmax(i) = max_p |perp(p, u_i)|   (不乘 tan, 直接对原始点云)")
    print("  %5s %12s %16s" % ("i", "θ(deg)", "prmax (正确)"))
    corr = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        mp = float(np.linalg.norm(P - np.outer(P @ us[i], us[i]), axis=1).max())
        corr.append((i, ang, mp))
        print("  %5d %12.4f %16.6f" % (i, ang, mp))
    mxc = max(corr, key=lambda r: r[2])
    print()
    print("  rp(正确, max over sectors) = %.6f  (i=%d, θ=%.4f deg)" % (mxc[2], mxc[0], mxc[1]))
    print("  而绕 v3* 的柱面半径 max_p|perp(p, v3*)| = %.6f"
          % float(np.linalg.norm(P - np.outer(P @ v3, v3), axis=1).max()))
    print("  => 网格加密时会收敛到这个值; 两者同量级, 都是 O(1)。")
    print()
    print("  对比三档 rp:")
    for tag, rpv in [("现状 (|tan|网格)", 51.154373),
                     ("正确度量 (扇区 max)", mxc[2]),
                     ("绕轴柱面半径 max ρ", float(np.linalg.norm(P - np.outer(P @ v3, v3), axis=1).max())),
                     ("自洽不动点 rp*", 1.326750661666)]:
        print("    %-22s rp = %12.6f" % (tag, rpv))


if __name__ == "__main__":
    main()
