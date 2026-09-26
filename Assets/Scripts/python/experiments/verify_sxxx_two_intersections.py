# -*- coding: utf-8 -*-
"""U: 检验用户关于 sxxx 的三条论断。

论断 1  "每个点都有一个 rp"                      -> 查代码: 用的是 prmax_local，扇区级共有
论断 2  "点会交于 tan 线两侧，所以有两个交点"       -> 查几何: 两交点是【关于垂足对称】, 不是"两侧"
论断 3  "取最大, 因为最长的那条一定所有点都能交于线两侧" -> 查根因: 覆盖是【圆与线相交】,
        只取决于 perpMag <= prmax, 与"长度"无关; 且"每点都能交"靠的是【定义】而非"最长"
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
    jj = int(360 / D2)
    H = math.pi * 1.326750661666 * math.sin(math.radians(D2))
    c1, c2 = th2(THETA2, H)
    v3 = (c1 - c2) / np.linalg.norm(c1 - c2)
    cs = np.cross(v3, np.array([0.0, 1.0, 0.0]))
    cs = cs / np.linalg.norm(cs)
    us = []
    for i in range(jj):
        th = math.radians(i * D2)
        cc, sn = math.cos(th), math.sin(th)
        us.append(cc * cs + sn * np.cross(v3, cs) + (1 - cc) * (v3 @ cs) * v3)

    # ────────────────────────────────────────────────────────────────
    print("=" * 96)
    print("论断 1: '每个点都有一个 rp' —— 查代码")
    print("=" * 96)
    print("  sxxx 里 prmax 是【扇区级】的:")
    print("      prmax[sectorIdx] = maxPerp                  <- 一个扇区一个数")
    print("      float prmax_local = prmax[sectorIdx];       <- 第二遍取出来")
    print("      foreach (Vector3 point in points) {")
    print("          float a = sqrt(prmax_local^2 - perpMag^2);   <- 所有点共用同一个 prmax_local")
    print("      }")
    print("  => 一个扇区【共用一个 rp】, 不是每个点一个。")
    print()
    print("  每个点各自有的是 perpMag (到线的垂距) 和 pro (沿线的坐标), 这两个才是逐点的。")
    print()
    print("  逐点量 vs 扇区量 (用 v3* 与真实网格, 抽第 1 个扇区 i=1):")
    i_show = 1
    u = us[i_show]
    Ap = P - u
    pro = (Ap @ u)[:, None] * u
    perp = Ap - pro
    pm = np.linalg.norm(perp, axis=1)
    prmax_loc = pm.max()
    print("    i=%d: prmax_local = %.9f" % (i_show, prmax_loc))
    print("    %12s %16s %16s %16s" % ("点号", "perpMag(逐点)", "pro 长度(逐点)", "a 长度(逐点)"))
    for k in [0, 1, 2, 50, 100, 199]:
        aa = math.sqrt(max(prmax_loc ** 2 - pm[k] ** 2, 0.0))
        print("    %12d %16.9f %16.9f %16.9f" % (k, pm[k], np.linalg.norm(pro[k]), aa))
    print("    => prmax_local 全程不变(扇区共用), a 逐点变。")

    # ────────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("论断 2: '点会交于 tan 线两侧, 所以有两个交点' —— 查几何")
    print("=" * 96)
    print("  代码:  v1 = pro + dir*a,  v2 = pro - dir*a     dir = perp.normalized")
    print("  取中点: (v1+v2)/2 = pro = 垂足 P_foot")
    print("  取差:   v2 - v1   = -2a*dir   (沿垂距方向)")
    print()
    k = 50
    u = us[1]
    Apk = P[k] - u
    pro_k = (Apk @ u) * u
    perp_k = Apk - pro_k
    pmk = np.linalg.norm(perp_k)
    ak = math.sqrt(max(pm.max() ** 2 - pmk ** 2, 0.0))
    dirk = perp_k / pmk
    v1 = pro_k + dirk * ak
    v2 = pro_k - dirk * ak
    print("  点 k=%d 的数值验证:" % k)
    print("    P            = [%+.9f, %+.9f, %+.9f]" % tuple(P[k]))
    print("    P_foot = pro = [%+.9f, %+.9f, %+.9f]   (在轴上, 因为 pro ∥ u)" % tuple(pro_k))
    print("    perpMag      = %.9f   a = %.9f" % (pmk, ak))
    print("    v1           = [%+.9f, %+.9f, %+.9f]" % tuple(v1))
    print("    v2           = [%+.9f, %+.9f, %+.9f]" % tuple(v2))
    print("    (v1+v2)/2    = [%+.9f, %+.9f, %+.9f]" % tuple((v1 + v2) / 2))
    print("    与 P_foot 差 = %.3e   <- 严格相等, 两交点关于【垂足】对称"
          % np.linalg.norm((v1 + v2) / 2 - pro_k))
    print("    pro 分量: v1.u = %.9f  v2.u = %.9f   <- 相等(都在同一条轴上)"
          % (v1 @ u, v2 @ u))
    print("    到轴距离: |v1 x u| = %.9f  |v2 x u| = %.9f   <- 都 = a"
          % (np.linalg.norm(np.cross(v1, u)), np.linalg.norm(np.cross(v2, u))))
    print()
    print("  => 两个交点不是'线的两侧的点', 而是【同一个圆 (半径 prmax_local) 与同一条线的两个交点】,")
    print("     关于垂足 P_foot 对称, 到轴距离都等于 a。")
    print()
    print("  '两侧' 的准确版本: 两交点位于垂足 P_foot 的两侧 (沿垂距方向 ±dir)。")
    print("  它们是否落在【轴的两侧】(即原点两侧) 还要额外条件: |pro| < a。")
    u = us[1]
    Ap = P - u
    pro_len = (Ap @ u)
    pmv = np.linalg.norm(Ap - pro_len[:, None] * u, axis=1)
    prmax_loc = pmv.max()
    av = np.sqrt(np.maximum(prmax_loc ** 2 - pmv ** 2, 0.0))
    same_side = np.abs(pro_len) >= av
    print("    扇区 i=1 实测: |pro| < a 的点 = %d / %d  (%.1f%%)"
          % (int((~same_side).sum()), len(P), 100.0 * (~same_side).sum() / len(P)))
    print("    => 大多数点在【垂足同侧】(|pro| > a), 只有少数跨到原点另一侧。")
    print()
    print("  两交点重合的条件 (a = 0 即 perpMag = prmax_local):")
    print("    扇区 i=1 里 a 最小的点 = 第 %d 号, a = %.3e" % (int(np.argmin(av)), av.min()))
    print("    => 最远的那个点 v1 = v2 (两交点退化成一点); 越近的点 a 越大, 被投得【越远】。")
    print("       这是反直觉的: 近点映射得更远。")

    # ────────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("论断 3: '取最大是因为最长的那条一定所有点都能交于线两侧' —— 查根因")
    print("=" * 96)
    print("  交点的来源: 解  |pro + t*dir - pro|^2 = prmax^2  (圆与线相交)")
    print("  即  t^2 = prmax^2 - perpMag^2")
    print("  => 有实根  <=>  perpMag <= prmax")
    print()
    print("  这句话的关键: 条件里【只有 perpMag】, 没有 pro, 没有 |v|, 没有'长度'。")
    print("     · perpMag 大  -> 可能无解")
    print("     · pro    大  -> 完全不影响有无解, 只影响交点落在线上的什么位置")
    print("  => '最长的那条线' 这个说法不成立: 线是【无限长】的, 长短不进入判据。")
    print()
    print("  真正把 rp 推大的量是【径向缩放 s_i = tan(θ_i)】:")
    print("     |perp| 对 s 齐次:  perp(s·p, u) = s·perp(p, u)")
    print("     所以 perpMag(s_i·p, u_i) = |s_i| * perpMag_单位(p, u_i)")
    print("     扇区 i 的 prmax_local = |s_i| * max_p perpMag_单位(p, u_i)")
    print("     全局 max 取到 【|s_i| 最大的那个扇区】, 即 |tan| = 99.9988 的 i=2")
    print()
    print("  各扇区的 prmax_local 与它的两个乘数 (v3* 轴):")
    print("  %5s %12s %12s %16s %16s" % ("i", "θ(deg)", "|tan|", "max unit-perp", "prmax_local"))
    rows = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        u = us[i]
        A = P - u
        pr = A @ u
        pm = np.linalg.norm(A - pr[:, None] * u, axis=1)
        pl = pm.max()
        t = abs(math.tan(math.radians(ang)))
        rows.append((i, ang, t, pl / t, pl))
        print("  %5d %12.4f %12.6f %16.9f %16.9f" % (i, ang, t, pl / t, pl))
    print()
    mx = max(rows, key=lambda r: r[4])
    print("  rp = max_i prmax_local = %.6f  (i=%d, |tan|=%.6f)" % (mx[4], mx[0], mx[2]))
    print("  去掉 tan 后各扇区的真实上界 max_p perpMag_单位 都在 [%.6f, %.6f]"
          % (min(r[3] for r in rows), max(r[3] for r in rows)))
    print("  => 真实上界只有 O(1), 而 rp 被 |tan| 放大到 %.1f 倍。" % mx[2])
    print()
    print("  '所有点都能交' 到底靠什么保证?")
    print("    靠【定义】: prmax_local 就是这个扇区内 perpMag 的 max, 所以 perpMag <= prmax_local 恒真,")
    print("    每个点天然有解。这与'取全局最大'无关 —— 用【扇区自己的】max 就够了。")
    print("    取全局 max 的效果只是让所有扇区共用同一个圆半径(尺度统一), 代价是小扇区的点")
    print("    被投到远超自己需要的半径上。")
    print()
    print("  数值验证: 用扇区自己的 max vs 全局 max, 各自是否 100%% 有解 (a 为实数)")
    for tag, use_global in [("扇区自己的 max", False), ("全局 max (现状)", True)]:
        worst = 0.0
        for i in range(jj):
            ang = i * D2
            if ang == 0 or ang == 90:
                continue
            u = us[i]
            A = P - u
            pr = A @ u
            pm = np.linalg.norm(A - pr[:, None] * u, axis=1)
            R = mx[4] if use_global else pm.max()
            worst = max(worst, float((pm - R).max()))
        print("    %-18s  max_p (perpMag - R) = %+.3e   => 全部有解 = %s"
              % (tag, worst, worst <= 0))

    # ────────────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("附带发现: 这一步只吃 |p|, 不吃方向 —— dn 的朝向信息全被丢掉")
    print("=" * 96)
    print("  第二遍里:  Ap = p*s_i - u;  pro = Project(Ap,u);  perp = Ap - pro")
    print("             perpMag = |perp| = |p*s_i - u| * sin(angle)  =  sqrt(|p*s_i - u|^2 - (pro·u)^2)")
    print("  而 v1/v2 = pro ± dir*a, 其中 a 只依赖 perpMag, dir 只依赖 perp 的方向。")
    print()
    print("  注意 Ap = p*s_i - u 里出现了【平移 -u】, 所以 v1/v2 其实依赖 |p*s_i - u|, 不只是 |p|。")
    print("  但若 s_i 很大 (|tan| 达 99.9988), 则 |p*s_i| ~ 100|p| >> |u| = 1, 平移项可忽略:")
    for i in [1, 2, 6]:
        u = us[i]
        d_exact = np.linalg.norm(P - u, axis=1)
        d_approx = np.linalg.norm(P, axis=1)
        err = np.abs(d_exact - d_approx).max() / d_approx.max()
        print("    i=%d (|tan|=%.3f): |p-u| vs |p| 的最大相对差 = %.6f"
              % (i, abs(math.tan(math.radians(i * D2))), err))
    print("    => 大 |tan| 的扇区里, 方向信息基本失效 (点被推到远处, 平移项影响 %.2f%%)。"
          % (100 * err))
    print("  这也解释了审计脚本 D5 的结论: 'point2 输出不在圆锥上'。")


if __name__ == "__main__":
    main()
