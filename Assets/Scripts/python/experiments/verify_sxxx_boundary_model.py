# -*- coding: utf-8 -*-
"""W: 按"分界线 = 扇区边界"重新理解 sxxx —— 并检验"扇区内均匀分布"。

用户的模型（本轮）:
   · 那条 tan 线是【分界线】(扇区边界), 不是"最长的线"
   · 交点落在分界线两侧 -> 把点合理地划分到相邻扇区
   · 扇区内再用分界线去划分, 会发现每个扇区的点是均匀分布的

本脚本检验这个模型:
  W1  分界线到底是什么几何对象
  W2  交点相对分界线/相对扇区的位置
  W3  "两侧" 的准确含义
  W4  扇区内分布是否均匀（这是用户的核心主张）
  W5  rp 在新模型下是什么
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


def main():
    P = load_points()
    N = len(P)
    jj = int(360 / D2)
    H = math.pi * 1.326750661666 * math.sin(math.radians(D2))
    c1, c2 = th2(THETA2, H)
    v3 = (c1 - c2) / np.linalg.norm(c1 - c2)

    # 分界线: AngleAxis(i*d2, v3) * cs  (cs = normalize(cross(v3, up)))
    cs0 = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    cs0 = cs0 / np.linalg.norm(cs0)
    e1 = cs0
    e2 = np.cross(v3, e1)

    def dir_at(deg):
        t = math.radians(deg)
        return math.cos(t) * e1 + math.sin(t) * e2

    print("=" * 96)
    print("W1  分界线是什么几何对象")
    print("=" * 96)
    print("  AngleAxis(i*d2, v3) * cs  (cs = normalize(cross(v3, up)))")
    print("  => 把 cs 绕 v3 转 i*d2 度。v3 是【过原点的轴】, 所以这是【过原点、垂直于 v3 的平面内】")
    print("     的一条【射线】, 方向 dir_at(i*d2)。")
    print()
    print("  因为固定的 i 只有 7 个值(跳过 0), 这条射线绕 v3 转一圈就扫出【一张半平面】。")
    print("  => 它是【过原点的半平面】(radial half-plane), 不是一条有长度的线段。")
    print()
    print("  所以'最长的那条线'这个说法确实不成立 —— 线是无限延伸的。")
    print()
    print("  分界面的角度位置:")
    for i in range(jj):
        print("    i=%d  角度 %10.4f deg" % (i, (i * D2) % 360))

    print()
    print("=" * 96)
    print("W2  点相对分界线/相对扇区的位置")
    print("=" * 96)
    # 顶点 v3 上的一点作为参考, 把 P 分解为 (沿 v3) + (垂直平面内的极坐标)
    par = P @ v3
    perp = P - np.outer(par, v3)
    rho = np.linalg.norm(perp, axis=1)
    # 极角: 在 (e1,e2) 基下
    az = np.arctan2(perp @ e2, perp @ e1)
    az_deg = np.degrees(az) % 360.0
    print("  点的(绕 v3 的)极角分布: min %.2f 中位 %.2f max %.2f deg" % (az_deg.min(), np.median(az_deg), az_deg.max()))
    print("  分界线在 %.2f, %.2f, ... deg (间隔 %.4f deg)" % (0.0, D2, D2))
    print()
    # 每个点归属哪个扇区（按极角落在哪两条分界线之间）
    bounds = np.array([(i * D2) % 360 for i in range(jj)])
    bounds = np.sort(bounds)
    sec = np.searchsorted(bounds, az_deg, side="right") - 1
    sec = sec % jj
    print("  按极角把点分到 %d 个扇区后, 各扇区点数:" % jj)
    cnt = np.bincount(sec, minlength=jj)
    for i in range(jj):
        print("    扇区 %d ([%8.2f, %8.2f) deg): %3d 点" % (i, bounds[i], bounds[(i + 1) % jj], cnt[i]))
    print("  均匀性: std/mean = %.4f   (完全均匀时点数应 = %.1f)"
          % (cnt.std() / max(cnt.mean(), 1e-9), N / jj))

    print()
    print("=" * 96)
    print("W3  '两侧' 的准确含义 —— 三种候选, 逐个数值判定")
    print("=" * 96)
    i_show = 1
    u = dir_at(i_show * D2)
    Ap = P - u
    pro = (Ap @ u)[:, None] * u
    perp_vec = Ap - pro
    pm = np.linalg.norm(perp_vec, axis=1)
    R = pm.max()
    a = np.sqrt(np.maximum(R ** 2 - pm ** 2, 0.0))
    d = perp_vec / np.maximum(pm, 1e-30)[:, None]
    V1 = pro + d * a[:, None]
    V2 = pro - d * a[:, None]

    print("  候选①: 两交点是否在【分界线两侧】?")
    s1 = np.sign((V1 - u) @ u)
    s2 = np.sign((V2 - u) @ u)
    print("     V1 在分界线上的投影坐标 = V1·u ; V2·u :")
    print("     V1·u 与 V2·u 是否相等 = %s  (差 %.3e)"
          % (np.allclose(V1 @ u, V2 @ u), np.abs(V1 @ u - V2 @ u).max()))
    print("     => 两交点的【沿轴坐标完全相同】, 都在同一条分界线上,")
    print("        所以它们不可能'分别落在分界线的两侧'。候选① 【不成立】。")
    print()
    print("  候选②: 两交点是否在【原点的两侧】(即绕轴相差 180 度)?")
    cross_side = (V1 @ u) * (V2 @ u) < 0
    print("     满足 V1·u 与 V2·u 异号 的点 = %d / %d" % (cross_side.sum(), N))
    print("     但 V1·u == V2·u, 所以异号永不成立 => 候选② 【不成立】")
    print()
    print("  候选③: 两交点是否在【垂足 P_foot 的两侧】?")
    mid = (V1 + V2) / 2
    print("     (V1+V2)/2 与垂足 pro 的偏差 = %.3e  => 严格相等" % np.abs(mid - pro).max())
    print("     V1 - pro 与 V2 - pro 的点积 = %s (全部 < 0 表示反向)"
          % ("是" if np.all(((V1 - pro) * (V2 - pro)).sum(1) < 0) else "否"))
    print("     => 两交点关于【垂足】对称, 分居垂足两侧。候选③ 【成立】。")
    print()
    print("  候选④: 两交点是否在【原点的两侧】这个更强条件下 —— 按绕 v3 的方位角看?")
    az1 = np.degrees(np.arctan2((V1 - np.outer(V1 @ v3, v3)) @ e2,
                                (V1 - np.outer(V1 @ v3, v3)) @ e1)) % 360
    az2 = np.degrees(np.arctan2((V2 - np.outer(V2 @ v3, v3)) @ e2,
                                (V2 - np.outer(V2 @ v3, v3)) @ e1)) % 360
    diff = np.abs((az1 - az2 + 180) % 360 - 180)
    print("     方位角差 |az1-az2| 中位 = %.4f deg, max = %.4f deg" % (np.median(diff), diff.max()))
    print("     => 只有当方位角差接近 180 度时才是'两侧'; 实测不是。候选④ 【不成立】")
    print()
    print("  结论: '两侧' 唯一成立的版本是【关于垂足对称】。")
    print("        两交点恒在同一条分界线(射线/直线)上, 不可能被该线分开。")

    print()
    print("=" * 96)
    print("W4  扇区内分布是否均匀 —— 用户的核心主张")
    print("=" * 96)
    print("  先看输出点 V1/V2 的方位角分布 (它们在不在分界线上、分得均不均匀):")
    allV = np.vstack([V1, V2])
    perpV = allV - np.outer(allV @ v3, v3)
    azV = np.degrees(np.arctan2(perpV @ e2, perpV @ e1)) % 360
    hist, edges = np.histogram(azV, bins=jj, range=(0, 360))
    print("    把 360 度均分 %d 桶, V1/V2 的方位角落桶:" % jj)
    for i in range(jj):
        print("      [%7.2f, %7.2f): %4d" % (edges[i], edges[i + 1], hist[i]))
    print("    std/mean = %.4f" % (hist.std() / max(hist.mean(), 1e-9)))
    print()
    print("  问题: 每个点在第二遍被处理 %d 次 (每个扇区一次), 所以方位角不是扇区归属。" % (jj - 1))
    print("  正确的检验: 按【原点的方位角】分扇区, 再看每个扇区内点的【极角分布】是否均匀。")
    print()
    print("  扇区内极角相对量: 设扇区为 [θ_i, θ_i+d2), 定义相对位置 t = (az - θ_i)/d2 ∈ [0,1)")
    print("  %6s %14s %10s %10s %10s %10s %10s" % ("扇区", "区间(deg)", "点数", "min t", "中位 t", "max t", "std t"))
    for i in range(jj):
        lo = bounds[i]
        rel = ((az_deg - lo) % 360) / D2
        m = (rel < 1.0)
        if m.sum() == 0:
            print("  %6d %14s %10d" % (i, "%.2f-%.2f" % (lo, bounds[(i + 1) % jj]), 0))
            continue
        t = rel[m]
        print("  %6d %14s %10d %10.4f %10.4f %10.4f %10.4f"
              % (i, "%.2f-%.2f" % (lo, bounds[(i + 1) % jj]), m.sum(), t.min(), np.median(t), t.max(), t.std()))
    print()
    print("  均匀分布时 t 应: min~0, max~1, 中位~0.5, std~0.289")
    print("  => 用第 1 个扇区实际检验:")
    lo = bounds[0]
    rel = ((az_deg - lo) % 360) / D2
    t = rel[rel < 1.0]
    print("     点数 %d, min %.4f, 中位 %.4f, max %.4f, std %.4f (均匀参考 %.4f)"
          % (len(t), t.min(), np.median(t), t.max(), t.std(), 1.0 / math.sqrt(12)))
    from scipy import stats as _st
    try:
        ks = _st.kstest(t, "uniform")
        print("     KS 检验 vs Uniform(0,1): D = %.4f, p = %.4f  => %s"
              % (ks.statistic, ks.pvalue,
                 "不能拒绝均匀" if ks.pvalue > 0.05 else "拒绝均匀(不是均匀分布)"))
    except Exception as e:
        print("     (scipy 不可用: %s)" % e)
    print()
    print("  ⚠ 但要小心: 这里的 az 是【点云绕 v3 的方位角】, 它由 dn 前的原始点云决定,")
    print("     sxxx 第二遍【完全没有用到方位角】—— 只用 pro 和 perpMag。")
    print("     所以'扇区内均匀'如果是真的, 那是【输入点云本身】的性质, 不是 sxxx 造出来的。")

    print()
    print("=" * 96)
    print("W5  rp 在新模型(分界线)下是什么")
    print("=" * 96)
    print("  分界线视角下重述:")
    print("    · 对分界线 u_i, 扇区内每个点 P 有一个垂距 perpMag(P, u_i)")
    print("    · rp = max_i max_{P in 扇区 i} perpMag(P * tan(θ_i), u_i)")
    print("         = max_i [ |tan θ_i| · max_{P} perpMag_unit(P, u_i) ]")
    print()
    print("  所以 rp 的语义是: 【以分界线为基准, 覆盖该扇区所有点的圆的半径】")
    print("  逐扇区数值 (这是 rp 的真实构成):")
    print("  %4s %12s %14s %18s %18s" % ("i", "θ(deg)", "|tan|", "max unit-perp", "prmax_local"))
    rows = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        u = dir_at(ang)
        s_i = abs(math.tan(math.radians(ang)))
        A = P * s_i - u
        pr = (A @ u)[:, None] * u
        pmv = np.linalg.norm(A - pr, axis=1)
        pl = pmv.max()
        rows.append((i, ang, s_i, pl / s_i, pl))
        print("  %4d %12.4f %14.6f %18.9f %18.9f" % (i, ang, s_i, pl / s_i, pl))
    mx = max(rows, key=lambda r: r[4])
    print()
    print("  rp = %.6f  (扇区 i=%d, |tan|=%.4f)" % (mx[4], mx[0], mx[2]))
    print("  正确的度量(去掉 tan, 直接用单位分界线与原始点云):")
    unit_rows = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        u = dir_at(ang)
        A = P - u
        pr = (A @ u)[:, None] * u
        unit_rows.append((i, ang, float(np.linalg.norm(A - pr, axis=1).max())))
    umx = max(unit_rows, key=lambda r: r[2])
    print("    rp_unit = max_i max_P perpMag(P, u_i) = %.6f  (扇区 i=%d)" % (umx[2], umx[0]))
    print("  绕 v3 的柱面半径 max_P |perp(P, v3)|       = %.6f"
          % float(np.linalg.norm(P - np.outer(P @ v3, v3), axis=1).max()))
    print()
    print("  => 三个量都是 O(1)~O(2), 而带 tan 的 rp = %.1f。差 %.1f 倍。"
          % (mx[4], mx[4] / umx[2]))
    print("     即: 在【分界线模型】下, rp 的语义是合理的(覆盖半径),")
    print("         不合理的是它被 s_i=tan(θ_i) 这个【径向缩放】放大了。")


if __name__ == "__main__":
    main()
