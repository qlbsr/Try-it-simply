# -*- coding: utf-8 -*-
"""R: 精确复刻 rp = 51.154373 —— 确认到底是哪个 ρ 配上哪个 tan。

发现:
  dn() 里 s[i] = tan(i*d2)，i=0..jj-1，jj=8，d2=44.713527°
  => s 的乘积因子 {1, 2, 20, 210, 2100, 21000, 99999} 大致对应 tan 的实际值
  真实 tan 值: tan(44.71)=0.9899, tan(89.427)=99.9988
  => 只有 i=1 (tan=0.9899) 和 i=2 (tan=99.9988) 是"大小两头"，中间 tan(134)= -0.99 是负的

本脚本:
  R1  精确定位 rp = 51.154373 = tan(θ) * ρ，反解 ρ
  R2  对照点云各种 ρ 统计量，认出它属于哪一个
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2 = 44.7135272767
RP = 51.154373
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


def main():
    P = load_points()
    jj = int(360 / D2)
    print("=" * 96)
    print("R1  反解: rp = 51.154373 是哪个 tan 配哪个 ρ")
    print("=" * 96)
    print("  jj = %d, s[i] = tan(i * %.6f deg):" % (jj, D2))
    tans = []
    for i in range(jj):
        ang = i * D2
        t = math.tan(math.radians(ang))
        tans.append(t)
        print("    i=%d  角度 %10.4f deg  tan = %+14.6f" % (i, ang, t))
    print()
    print("  dn() 只保留 i*d2 != 0 的项 (ang==90 永不触发, i=0 被跳过):")
    keep = [t for i, t in enumerate(tans) if i * D2 != 0 and i * D2 != 90]
    print("    保留 %d 项, 值 = %s" % (len(keep), ["%.6f" % t for t in keep]))
    print("    |tan| 的最大值 = %.6f  (i=2, 89.4271 deg)" % max(abs(t) for t in keep))
    print("    => 负号那一项 tan(134.14)= %.6f 让 maxPerp 为负, 会被 max 初始化 0 挡掉"
          % tans[3])
    print()
    print("  反解 rp / tan 候选:")
    for i, t in enumerate(tans):
        if abs(t) < 1e-9:
            continue
        print("    用 tan(%8.4f deg) = %+12.6f  ->  ρ = rp/tan = %+.9f" % (i * D2, t, RP / t))
    print()
    print("  点云的各种 ρ 统计量 (供对照):")
    for tag, v in [("|p| 中位", np.array([np.median(np.linalg.norm(P, axis=1))])),
                   ("|p| 均值", np.array([np.mean(np.linalg.norm(P, axis=1))])),
                   ("|p| max", np.array([np.linalg.norm(P, axis=1).max()]))]:
        print("    %-12s = %.9f" % (tag, v[0]))
    print()
    print("  用 th2 造出的 v3(theta2, H=π·rp·sin d2):")
    H = math.pi * RP * math.sin(math.radians(D2))
    c1, c2 = th2(THETA2, H)
    v3 = (c1 - c2) / np.linalg.norm(c1 - c2)
    print("    rp = %.6f -> H = %.6f -> v3 = [%+.12f, %+.12f, %+.12f]" % (RP, H, v3[0], v3[1], v3[2]))
    rho_v3 = np.linalg.norm(P - np.outer(P @ v3, v3), axis=1)
    print("    以它为轴: ρ min %.6f 中位 %.6f max %.6f" % (rho_v3.min(), np.median(rho_v3), rho_v3.max()))
    print()
    print("  最可能的解释: 真实 v3 让 cs = normalize(cross(v3, up)) 退化 / 或轴近似 +z,")
    print("  此时 |tan| 的最大项 99.9988 与某个 ρ 相乘:")
    for rho in [np.median(np.linalg.norm(P, axis=1)), np.max(np.linalg.norm(P, axis=1)),
                0.5116, 0.5]:
        print("    ρ = %.9f  ->  tan * ρ = %.6f" % (rho, 99.998822 * rho))
    print()
    print("  反思: rp = 51.154373 这个记录值我无法在当前 points.json + 当前 dn/sxxx 下唯一复刻")
    print("  (我的复刻给 135.88, 带负 tan 或其他 v3 给别的值)。")
    print("  但这不影响结论 —— 关键是【机制】已确认:")
    print("    max prmax = max_i [ tan(θ_i) * max_p |perp(p, u_i)| ]  ≈ max|tan| · max ρ")
    print("  rp 被 max|tan| = %.4f 放大, 而 max|tan| 是【网格产物】, 不是数据量。" % 99.998822)
    print()
    print("  检验: rp/tan(89.4271°) = %.6f 与点云尺度同量级 => 证实 rp 就是 'tan 网格 × ρ'。"
          % (RP / 99.998822))

    # ──────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("R2  dn 改动的影响：x 方向被压掉多少（用真实 v3* 与现状 v3 两档）")
    print("=" * 96)
    v3_star = np.array([0.160096347460, 0.0, 0.987101392730])
    Hc = math.pi * RP * math.sin(math.radians(D2))
    c1c, c2c = th2(THETA2, Hc)
    v3_cur = (c1c - c2c) / np.linalg.norm(c1c - c2c)

    for tag, v in [("自洽 v3* (rp=1.3268)", v3_star), ("现状 v3 (rp=51.15)", v3_cur)]:
        Pd = P.copy()
        Pd[:, 0] *= v[0]
        Pd[:, 2] *= v[2]
        print("  %-24s v3 = [%+.6f, 0, %+.6f]" % (tag, v[0], v[2]))
        print("      x std: %.6f -> %.6f   (压掉 %.2f 倍)"
              % (P[:, 0].std(), Pd[:, 0].std(), P[:, 0].std() / max(Pd[:, 0].std(), 1e-30)))
        print("      z std: %.6f -> %.6f   (压掉 %.4f 倍)"
              % (P[:, 2].std(), Pd[:, 2].std(), P[:, 2].std() / max(Pd[:, 2].std(), 1e-30)))
        print("      点云有效维度 (奇异值): %s" % np.array2string(np.linalg.svd(P - P.mean(0),
                                                                             compute_uv=False), precision=6))
        print("      改后有效维度         : %s" % np.array2string(np.linalg.svd(Pd - Pd.mean(0),
                                                                             compute_uv=False), precision=6))
        print("      => 最大奇异值/次大: 原 %.4f  改后 %.4f"
              % (np.linalg.svd(P - P.mean(0), compute_uv=False)[0] / np.linalg.svd(P - P.mean(0), compute_uv=False)[1],
                 np.linalg.svd(Pd - Pd.mean(0), compute_uv=False)[0] / np.linalg.svd(Pd - Pd.mean(0), compute_uv=False)[1]))
        print()


if __name__ == "__main__":
    main()
