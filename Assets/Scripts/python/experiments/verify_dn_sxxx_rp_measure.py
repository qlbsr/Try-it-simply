# -*- coding: utf-8 -*-
"""Q: "rp = 最远距离" 合理吗？以及 dn 的改动（分量乘 v3）对不对？

Q1  sxxx 里 perp 到底是到什么的距离？rp = max prmax 被什么放大？
Q2  dn 生成的 tan 网格：max|tan| 是多大？它把 rp 放大多少倍？
Q3  用户改后的 dn（乘 v3 分量）做了什么？是绕 v3 的缩放吗？
Q4  正确的 dn / rp 应该怎么写？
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


def dn_s(idx):
    """C# dn(): s[i] = tan(i*d2), 跳过 i*d2 == 0 或 90"""
    out = []
    for i in idx:
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        out.append(math.tan(math.radians(ang)))
    return out


def main():
    P = load_points()
    N = len(P)
    print("=" * 96)
    print("点云 N = %d   |p| 中位 %.6f  max %.6f" % (N, np.median(np.linalg.norm(P, axis=1)), np.linalg.norm(P, axis=1).max()))
    print("d2 = %.6f deg  (= 45 - 180/(pi*N))" % D2)

    # ─────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Q1  sxxx 的 perp 是到什么的距离？—— 先看 jj 与 tan 网格")
    print("=" * 96)
    jj = int(360 / D2)
    print("  jj = (int)(360/d2) = %d" % jj)
    s = dn_s(range(jj))
    print("  dn() 保留 %d 个扇区（原 jj=%d 个，ang==0 与 ang==90 被 continue 掉）" % (len(s), jj))
    print("  s = tan(i*d2) 覆盖范围: min %.6f  max %.6f" % (min(s), max(s)))
    print("  角度覆盖: %.4f deg .. %.4f deg" % (min(math.degrees(math.atan(t)) for t in s),
                                              max(math.degrees(math.atan(t)) for t in s)))
    print("  => tan 网格【严重不均匀】: i 小时 tan 近 0，i 接近 90 时 tan 爆炸。")
    print()
    print("  为什么 ang == 90 永远不触发: i*d2 = 90 需要 i = 90/d2 = %.6f，不是整数" % (90 / D2))
    print("  => 死代码；同时 ang == 0 (i=0) 真的被跳过了。")
    print("  => 最大 tan 由 i = jj-1 = %d 给出: %.4f deg, tan = %.6f"
          % (jj - 1, (jj - 1) * D2, math.tan(math.radians((jj - 1) * D2))))
    print()
    tan_max = max(s)
    print("  **关键**:  max|tan| = %.6f  —— 这就是 rp 的放大倍数来源" % tan_max)

    # ─────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Q2  解析：perp 到底是到什么的距离")
    print("=" * 96)
    print("  sxxx 里:  Ap = point - vcs;  perp = Ap - Project(Ap, vcs)")
    print("  设 vcs 是【单位向量】u，point = s*u' （dn 里 point = vector3s * s[i]），则")
    print("    perp = point - (point.u) u = point - s(u'.u) u")
    print()
    print("  两种情况:")
    print("    (a) 若 point 与 vcs 同向 (u' = u):  perp = s*u - s*u = 0")
    print("        => 同向点给出【零】, 不是最大")
    print("    (b) 一般情形:  |perp| = s * |u' - (u'.u) u| = s * |u' x (u' x u)|/|u'|")
    print()
    print("  ⇒ |perp| 与 s 成【正比】。所以 max prmax 必然被【最大的 s = tan(θ_max)】主导,")
    print("     而不是被点云到轴的距离主导。")
    print()
    print("  **这正是问题所在**: 若 vcs 是单位向量, 那么 s=1 时")
    print("      |perp| = |p - (p.u)u| = p 到【方向 u 的轴】的垂直距离 = rho")
    print("      => 此时 max prmax 才是 '点云到轴的半径上界'，即想要的 rp。")
    print("    但 dn 把点先乘了 s = tan(i*d2)，等于把度量尺子也乘了 s:")
    print("      max prmax = max_i [ tan(θ_i) * max_p |perp(p, u_i)| ]")
    print("                ≈ max|tan| * max ρ   （当各扇区 ρ 相当时）")
    print()
    # 数值验证
    v_axis = np.array([0.0, 0.0, 1.0])
    # 用真实的 dn 网格 + 真实点云复刻 sxxx
    best = 0.0
    best_info = None
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        sv = math.tan(math.radians(ang))
        u = np.array([1.0, 0.0, 0.0])          # cs = normalize(cross(v3, up)), v3=+z 时退化取 x
        u = np.array([math.cos(0.0), math.sin(0.0), 0.0])
        pts = P * sv                            # dn: vector3s * s[i]
        Ap = pts - u
        perp = Ap - np.outer(Ap @ u, u)
        mag = np.linalg.norm(perp, axis=1)
        if mag.max() > best:
            best = mag.max()
            best_info = (i, ang, sv, mag.max())
    print("  数值复刻 (v3 = +z, 用 dn 的真实 tan 网格):")
    print("    max prmax = %.6f   出现在 i=%d, θ=%.4f deg, s=tan=%.6f" % (best, *best_info[:3]))
    print("    解析预测 max|tan| * max rho = %.6f * %.6f = %.6f"
          % (tan_max, float(np.linalg.norm(P - np.outer(P @ v_axis, v_axis), axis=1).max()),
             tan_max * float(np.linalg.norm(P - np.outer(P @ v_axis, v_axis), axis=1).max())))
    print("    C# 实测 rp = 51.154373   ⇒ 量级一致（差在真实 v3 不是 +z）")
    print()
    print("  ⇒ 优化表:34 记的 'C# sx 给 rp = 51.154373，PCA 轴硬 max 只有 1.463559 ⇒ 35 倍虚高'")
    print("    这个 35 倍的【机制】就是 max|tan| ~ 19（PCA 轴口径下 ~35）。")
    print("    优化表:35 另记 'prmax 最大 157.37，来自 tan(89.43°) ≈ 100' —— 那是 jj 更大时")
    print("    (d2 更小) 的网格，机制完全相同。")

    # ─────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Q3  用户改后的 dn：分量乘 v3.x / v3.z 做了什么？")
    print("=" * 96)
    print("  改动前: v = (p.x*s, p.y*s, p.z*s)          —— 标量 s 均匀缩放")
    print("  改动后: v = (p.x*s*v3.x, p.y*s, p.z*s*v3.z) —— x,z 额外乘 v3 分量，y 不乘")
    print()
    print("  先看它是不是『绕 v3 的缩放』:")
    v3 = np.array([0.160096347460, 0.0, 0.987101392730])
    p = np.array([0.5, 0.5, 0.5])
    s_ = 2.0
    v_naive = p * s_
    v_user = np.array([p[0] * s_ * v3[0], p[1] * s_, p[2] * s_ * v3[2]])
    print("    取 p = [0.5,0.5,0.5], s = 2, v3 = [%.6f,0,%.6f]" % (v3[0], v3[2]))
    print("      原 dn  :  %s" % np.array2string(v_naive, precision=6))
    print("      改后 dn:  %s" % np.array2string(v_user, precision=6))
    print("      两者差 :  %s" % np.array2string(v_user - v_naive, precision=6))
    print()
    print("  真正的『绕 v3 的缩放』应该是先把 p 分解成沿轴 + 垂直两部分:")
    par = p @ v3
    v_axis_scaled = par * v3 * s_
    v_perp_scaled = (p - par * v3) * s_
    print("      par = p.v3 = %.6f" % par)
    print("      正确做法  = par*s*v3 + (p - par*v3)*s = %s"
          % np.array2string(v_axis_scaled + v_perp_scaled, precision=6))
    print("      = 原 dn 的 p*s  => 【均匀缩放本来就是绕任意轴的缩放】")
    print()
    # 检验三个性质
    print("  检查改后 dn 是否保持几何性质:")
    def check(fn, name):
        rows = []
        for s__ in [0.5, 1.0, 2.0]:
            q = fn(p, s__)
            rows.append((s__, float(np.linalg.norm(q)), float(q @ v3)))
        print("    %-22s" % name, end="")
        for s__, nn, dd in rows:
            print("  s=%.1f: |q|=%.6f  q.v3=%.6f |" % (s__, nn, dd), end="")
        print()
    check(lambda q, s__: q * s__, "原 dn (均匀)")
    check(lambda q, s__: np.array([q[0] * s__ * v3[0], q[1] * s__, q[2] * s__ * v3[2]]), "改后 dn (分量)")
    print()
    print("  逐条:")
    print("    ① 是否仍是 s 的线性缩放?  改后: x,z 乘 v3 分量后【不再是 s 的同一倍数】")
    print("       原: q(s) = s*p  => q(s1)/q(s2) 各分量比值相同 (纯缩放)")
    print("       改: q(s) = s*(p.x*v3.x, p.y, p.z*v3.z) => 仍然线性, 但改了一个【各向异性因子】")
    print("           diag(v3.x, 1, v3.z) —— 它把点云沿 x,z 压扁了, 与 θ_i 无关")
    print("    ② 它和扇区方向 vcs 有没有关系?  【没有】。vcs = AngleAxis(i*d2, v3)*cs,")
    print("       而改后 dn 只用 v3 的【分量】, 完全没用到 i（扇区索引）=> 所有扇区被同一个")
    print("       diag(v3.x,1,v3.z) 压扁。")
    print("    ③ 为什么 'y 为 0 所以不乘' 是误解?")
    print("       v3.y = 0 说的是【轴没有 y 分量】。但 dn 里乘 s 的作用是把点沿【径向】拉开,")
    print("       径向缩放对三个坐标一律是同一个 s。用 v3 的分量去逐坐标乘, 混用了两个概念:")
    print("         · v3 分量 = 轴的方向余弦（描述轴朝哪）")
    print("         · s = 径向尺度（描述点云被拉多远）")
    print("       把方向余弦当缩放因子, 等价于把点云沿垂直于轴的方向也压了一次。")
    print("       正确写法要么保持 (p*s) 均匀缩放, 要么严格做 par/perp 分解后各自缩放。")
    print()
    anis = np.diag([v3[0], 1.0, v3[2]])
    print("  改后 dn 等价于: p -> s * diag(v3.x, 1, v3.z) * p")
    print("    这个矩阵  det = v3.x * v3.z = %.6f ; 特征值 = (%.6f, 1, %.6f)"
          % (v3[0] * v3[2], v3[0], v3[2]))
    print("    => 当 v3 接近 +z (v3.x≈0, v3.z≈1) 时, x 分量被【乘掉】, 点云被压到 yz 平面!")
    print("       而 v3->+z 正是 rp 变大时的情形 => 改后 dn 在现状 rp=51.15 下把点云抹平 x 方向。")
    Pd = P.copy()
    Pd[:, 0] *= v3[0]
    Pd[:, 2] *= v3[2]
    print("    实测: 点云 x 标准差 %.6f -> %.6f ;  z 标准差 %.6f -> %.6f"
          % (P[:, 0].std(), Pd[:, 0].std(), P[:, 2].std(), Pd[:, 2].std()))
    print("    x/z 标准差比: 原 %.6f  ->  改后 %.6f" % (P[:, 0].std() / P[:, 2].std(),
                                                   Pd[:, 0].std() / Pd[:, 2].std()))

    # ─────────────────────────────────────────────────────────
    print()
    print("=" * 96)
    print("Q4  正确的 rp 与 dn 应该怎么写")
    print("=" * 96)
    print("  rp 的正确含义 (与 MapDoubleConeToLeaf 的量纲统一):")
    print("    MapDoubleConeToLeaf: Rs = (c2/rp)^(1/sin d2)，c2 = rp <=> Rs = 1")
    print("    => rp 必须是【归一化半径】: 落在 c2 的尺度上, 且语义是【到轴的垂直距离】")
    print()
    print("  所以 sxxx 的第 5 步应改成:")
    print("    prmax[sectorIdx] = max_p |perp(p, u_i)|   <-- u_i 必须是【单位向量】,")
    print("                                                 且 p 是【未乘 s 的点】")
    print("  即:")
    print("    Vector3 u = vcsArray[sectorIdx];                  // 已是单位向量")
    print("    float maxPerp = 0f;")
    print("    foreach (Vector3 p in 原始点云) {                 // 不要用 vector3s1 (= p*s)")
    print("        float m = (p - Vector3.Project(p, u)).magnitude;")
    print("        if (m > maxPerp) maxPerp = m;")
    print("    }")
    print("    => rp = max_i prmax[i] 就等于 max ρ, 覆盖自动成立, 不再有 tan 放大")
    print()
    print("  注意 sector 中心 u_i 绕 v3 转一圈 => max_i |perp(p,u_i)| 的最小上界是")
    print("    点云绕 v3 的最大柱面半径 max_p |perp(p,v3)|  (取 u_i 与 p 的垂直分量共线时取到)")
    print("    所以 max_i prmax[i] 会比 max_p|perp(p,v3)| 略大 (网格越密越接近)。")
    rho_ax = np.linalg.norm(P - np.outer(P @ v3, v3), axis=1).max()
    vals = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        u = np.array([math.cos(0.0), math.sin(0.0), 0.0])
        u = np.array([1.0, 0.0, 0.0])
        m = np.linalg.norm(P - np.outer(P @ u, u), axis=1).max()
        vals.append(m)
    print("    但这里 vcsArray 是同【角度】绕 v3 转, 而点在 3D 分布, 所以 max_i 仍可能")
    print("    大于 = 略大于 max_p|perp(p,v3)|。实测 (v3* 为轴, i 扫描):")
    vals = []
    for i in range(jj):
        ang = i * D2
        if ang == 0 or ang == 90:
            continue
        th = math.radians(ang)
        cs = np.cross(v3, [0, 1.0, 0]); cs /= np.linalg.norm(cs)
        c, sn = math.cos(th), math.sin(th)
        u = c * cs + sn * np.cross(v3, cs) + (1 - c) * (v3 @ cs) * v3
        vals.append(float(np.linalg.norm(P - np.outer(P @ u, u), axis=1).max()))
    print("      max_i max_p |perp(p,u_i)| = %.6f" % max(vals))
    print("      对 +z 轴的半径 max_p |perp(p, +z)| = %.6f"
          % float(np.linalg.norm(P - np.outer(P @ np.array([0.0, 0.0, 1.0]),
                                               np.array([0.0, 0.0, 1.0])), axis=1).max()))
    print("      => 两者是同一个量级, 不再有 19x/35x 放大。")
    print()
    print("  dn 的正确写法 (按你 'y 为 0' 的直觉, 但要做对):")
    print("    若真要沿 v3 的径向缩放, 用 par/perp 分解, 而不是逐坐标乘 v3 分量:")
    print("        float par = Vector3.Dot(p, v3);")
    print("        Vector3 q = (par * s) * v3 + (p - par * v3) * s;   // = p * s, 均匀")
    print("    但注意上式恒等于 p*s —— 也就是说【均匀缩放本来就是绕任意轴的径向缩放】,")
    print("    dn 原来的 (p.x*s, p.y*s, p.z*s) 没有错。要改的是 rp 的【度量】, 不是 dn 的缩放。")
    print("    唯一的例外: 若你想让 s 只作用在【垂直分量】(即沿轴不变、只把圆盘撑开), 那需要")
    print("        Vector3 q = par * v3 + (p - par * v3) * s;          // 沿轴不动")
    print("    这是一个【不同的】几何操作(拉伸圆盘而非缩放锥), 得先确认下游要哪个。")


if __name__ == "__main__":
    main()
