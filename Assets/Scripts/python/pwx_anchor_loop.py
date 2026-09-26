# -*- coding: utf-8 -*-
"""pwx 锚点闭环探针（Python 版，对应 pwx.cs 的 BuildLoop）

过程（按你的确认）：
    两个输入：v3（轴，固定） + 残差向量（第二输入，可随机）
    第一次的【起始向量】= v3；之后每次起始向量 = 上一圈的锚点
    每圈：Vss1(v3, 起始向量) → 两叶端点/弦 → FindIntersections 得交接处
          → 锚点 = 能量搜索（|anchor| = scale 的球面上最小化 en2）
          → en1 = 从起始向量走到交接处（第一层弧）；en2 = 从交接处走到锚点（第二层弧）
          → 锚点回灌成下一圈起始向量
全程非线性；锚点运动只由能量决定。
"""
import math
import numpy as np

np.random.seed(7)


# ---------------- 基本向量/旋转 ----------------
def nz(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 1e-300 else v


def cross(a, b):
    return np.cross(a, b)


def angle(a, b):
    c = float(np.dot(nz(a), nz(b)))
    return math.acos(max(-1.0, min(1.0, c)))


def rot_from_to(a, b):
    """Unity Quaternion.FromToRotation 的等价实现（最小旋转）"""
    a = nz(a); b = nz(b)
    v = cross(a, b); c = float(np.dot(a, b)); s = float(np.linalg.norm(v))
    if s < 1e-12:
        if c > 0:
            return np.eye(3)
        # 反向：绕任意垂直轴转 180°
        t = np.array([1.0, 0, 0]) if abs(a[0]) < 0.9 else np.array([0, 1.0, 0])
        ax = nz(cross(a, t))
        return axis_angle(ax, math.pi)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def axis_angle(axis, ang):
    """Unity Quaternion.AngleAxis 的等价实现"""
    a = nz(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * (K @ K)


# ---------------- sjy.cs:472-527 Vss1（原样搬运，字段改参数） ----------------
def vss1(axis, dirv, zLength=None):
    v_flat = nz(axis)
    v_2 = np.asarray(dirv, dtype=float)
    R_ray = rot_from_to([0, 0, 1.0], v_flat)
    v_bent = nz(R_ray.T @ v_2)
    R_space = rot_from_to(v_flat, v_bent)
    R_total = R_ray @ R_space
    ax = nz(cross(v_flat, v_bent))
    R = axis_angle(ax, angle(v_flat, v_bent))
    ex_bent = R @ np.array([1.0, 0, 0])
    ey_bent = R @ np.array([0, 1.0, 0])
    ez_bent = R @ np.array([0, 0, 1.0])

    # 主轴：按当前向量的【最大分量】选基向量（你的分支）
    # zLength：不再取 max|分量|（那会让 ±e_x/±e_y/±e_z 六个方向退化、附近病态），
    #          改成外部尺度（原版语义 √r[2]，默认 0.7）
    a = np.abs(v_flat)
    idx = int(np.argmax(a))
    if zLength is None:
        zLength = 0.7
    zLength = float(min(max(zLength, 1e-3), 0.999))
    z2 = 1.0 - zLength
    if idx == 0:
        v_final = R_space @ (ex_bent * zLength)
    elif idx == 1:
        v_final = R_space @ (ey_bent * zLength)
    else:
        v_final = R_space @ (ez_bent * zLength)

    V_3 = nz(cross(v_final, v_2))
    V_A = V_3 * z2
    V_D = -V_A
    v_c = v_final - V_A - nz(v_final) * z2
    v_c1 = v_final + V_A
    V_q1 = v_final + v_2 - V_A - (v_final / zLength) * z2
    V_q2 = v_final + v_2 + V_A
    return dict(V=v_final, V_A=V_A, V_D=V_D, V_q1=V_q1, V_q2=V_q2,
                v_c=v_c, v_c1=v_c1, V_3=V_3, R_total=R_total, z2=z2,
                zLength=zLength)


# ---------------- sjy.cs:576-638 FindIntersections（尾部原文，头部重建） ----------------
def find_intersections(v_final, V_3, v_c, v_c1):
    zLength = float(np.linalg.norm(v_final))
    z2 = 1.0 - zLength
    if abs(z2) < 1e-9 or zLength < 1e-9:
        return None
    e1 = nz(v_final)
    e2 = nz(cross(nz(V_3), e1))
    u0, v0 = float(np.dot(v_c, e1)), float(np.dot(v_c, e2))
    u1, v1 = float(np.dot(v_c1, e1)), float(np.dot(v_c1, e2))
    du, dv = u1 - u0, v1 - v0
    A = (zLength / (z2 * z2)) * dv * dv
    B = (zLength / (z2 * z2)) * 2 * v0 * dv + du
    C = (zLength / (z2 * z2)) * v0 * v0 + u0 - zLength
    if abs(A) < 1e-12:
        return v_c, v_c1, True
    disc = B * B - 4 * A * C
    ss = []
    if disc >= 0:
        sq = math.sqrt(disc)
        s1, s2 = (-B - sq) / (2 * A), (-B + sq) / (2 * A)
        ss = sorted([s for s in (s1, s2) if 0 <= s <= 1])
    if len(ss) < 2:
        # 原文的降级方案：sjy.cs:632-636「降级方案，返回端点」
        return v_c, v_c1, True
    return v_c + ss[0] * (v_c1 - v_c), v_c + ss[1] * (v_c1 - v_c), False


def vertex_from_four(p1, p2, p3, p4):
    origin = np.asarray(p1, dtype=float)
    x_axis = nz(np.asarray(p2) - origin)
    normal = nz(cross(np.asarray(p3) - origin, np.asarray(p2) - origin))
    y_axis = nz(cross(normal, x_axis))
    X = [float(np.dot(np.asarray(p) - origin, x_axis)) for p in (p2, p3, p4)]
    Y = [float(np.dot(np.asarray(p) - origin, y_axis)) for p in (p2, p3, p4)]
    x2, x3, x4 = X
    y2, y3, y4 = Y
    det = x2 * x2 * (x3 - x4) + x3 * x3 * (x4 - x2) + x4 * x4 * (x2 - x3)
    if abs(det) < 1e-10:
        return None
    a = (y2 * (x3 - x4) + y3 * (x4 - x2) + y4 * (x2 - x3)) / det
    b = (x2 * x2 * (y3 - y4) + x3 * x3 * (y4 - y2) + x4 * x4 * (y2 - y3)) / det
    c = (x2 * x2 * (x3 * y4 - x4 * y3) + x3 * x3 * (x4 * y2 - x2 * y4)
         + x4 * x4 * (x2 * y3 - x3 * y2)) / det
    if abs(a) < 1e-12:
        return None
    xv = -b / (2 * a)
    yv = a * xv * xv + b * xv + c
    return origin + xv * x_axis + yv * y_axis


# ---------------- 抛物线常量与能量（AnchorLeastAction 闭式） ----------------
def arc_from(anchor, q1, q2):
    anchor = np.asarray(anchor, dtype=float)
    L = float(np.linalg.norm(anchor))
    if L < 1e-12:
        return None
    e1 = anchor / L
    d = np.asarray(q2) - np.asarray(q1)
    perp = d - float(np.dot(d, e1)) * e1
    np_ = float(np.linalg.norm(perp))
    if np_ < 1e-12:
        return None
    e2 = perp / np_
    Z = np_ * 0.5
    return dict(L=L, Z=Z, k=2 * L / (Z * Z), e1=e1, e2=e2,
                vA=float(np.dot(q1, e2)), vB=float(np.dot(q2, e2)))


def bend_energy(a, v0, v1):
    # [修正] 原文未排序积分区间：v1 < v0 时结果变负 ⇒ 能量非正定、搜索出伪极小
    if v1 < v0:
        v0, v1 = v1, v0
    k2 = a["k"] ** 2

    def F(v):
        t = 1 + k2 * v * v
        return k2 * v * (3 + 2 * k2 * v * v) / (3 * t * math.sqrt(t))
    return F(v1) - F(v0)


def second_layer_energy(anchor, q1, q2):
    a = arc_from(anchor, q1, q2)
    if a is None:
        return float("inf")
    return bend_energy(a, a["vA"], a["vB"])


def search_anchor(scale, q1, q2, coarse=2000, refine=60):
    """球面 Fibonacci 粗搜 + 切平面 8 向细化（相对阈值）"""
    best, best_dir = float("inf"), None
    ga = math.pi * (3 - math.sqrt(5))
    for i in range(coarse):
        z = 1 - 2 * (i + 0.5) / coarse
        rr = math.sqrt(max(0.0, 1 - z * z))
        th = ga * i
        d = np.array([rr * math.cos(th), rr * math.sin(th), z])
        e = second_layer_energy(d * scale, q1, q2)
        if e < best:
            best, best_dir = e, d
    if best_dir is None or not np.isfinite(best):
        return None, float("inf")
    cur, h = best_dir, 0.5
    t0 = np.array([1.0, 0, 0]) if abs(cur[0]) < 0.9 else np.array([0, 1.0, 0])
    tang = nz(cross(cur, t0))
    for _ in range(refine):
        improved = False
        for s in range(8):
            ang = s * math.pi / 4
            cand = (math.cos(h) * cur +
                    math.sin(h) * (math.cos(ang) * tang + math.sin(ang) * cross(cur, tang)))
            cand = nz(cand)
            e = second_layer_energy(cand * scale, q1, q2)
            if e < best * (1 - 1e-9):
                best, cur, improved = e, cand, True
        if not improved:
            h *= 0.7
        if h < 1e-6:
            break
    return cur * scale, best


# ---------------- 闭环 ----------------
def run(v3, zLength=0.7, scale=1.31, iters=12, residual_mode="random", fixed_res=None):
    v3 = nz(v3)
    vk = v3.copy()                      # 第一次起始向量 = v3
    rows = []
    for k in range(iters):
        if residual_mode == "random":
            res = nz(np.random.randn(3))
        else:
            res = nz(fixed_res)
        # 【修正】首圈 axis = v3；之后 axis = 上一圈锚点（v3 不再参与）
        #          第二输入 = 残差方向；锚点回灌进 axis ⇒ en1 每圈都会变
        dirv = res
        axis = vk
        blend = float(np.dot(nz(axis), res))
        s = vss1(axis, dirv, zLength)
        j1, j2, degraded = find_intersections(s["V"], s["V_3"], s["v_c"], s["v_c1"])
        if degraded and k == 0:
            print("   [k=%d] 交接处降级为端点（|V_A| = %.3e, |V| = %.4f, cos(v_k,res) = %+.4f）"
                  % (k, np.linalg.norm(s["V_A"]), np.linalg.norm(s["V"]), blend))
        anchor, en2 = search_anchor(scale, s["V_q1"], s["V_q2"])
        a1 = arc_from(s["V"], s["V_A"], s["V_D"])
        en1 = bend_energy(a1, a1["vA"], a1["vB"]) if a1 else float("nan")
        if anchor is None:
            anchor = vertex_from_four(j1, j2, s["V_q1"], s["V_q2"])
            if anchor is None:
                rows.append((k, vk.copy(), None, en1, float("nan"), float("nan"), None))
                break
        move = float(np.linalg.norm(anchor - vk))
        rows.append((k, vk.copy(), anchor.copy(), en1, en2, move, s["R_total"]))
        vk = anchor
    return rows


def show(tag, rows):
    print("=" * 78)
    print(tag)
    print("%3s %-26s %-26s %10s %10s %10s" % ("k", "起点 v_k", "锚点 anchor_k", "en1", "en2", "|Δ|"))
    for (k, vk, ak, en1, en2, mv, _) in rows:
        print("%3d (%+.4f,%+.4f,%+.4f) %s %10.5f %10.5f %10.3e" %
              (k, vk[0], vk[1], vk[2],
               ("(%+.4f,%+.4f,%+.4f)" % (ak[0], ak[1], ak[2])) if ak is not None else "—",
               en1, en2, mv))
    if rows[-1][2] is not None:
        print("末态锚点 = (%+.6f, %+.6f, %+.6f)，|anchor| = %.6f" %
              (rows[-1][2][0], rows[-1][2][1], rows[-1][2][2], np.linalg.norm(rows[-1][2])))
    r0 = rows[0][6]
    if r0 is not None:
        print("首圈 R_total 与单位阵的差 = %.3e（v3==起始向量 时应为 0）"
              % float(np.abs(r0 - np.eye(3)).max()))


if __name__ == "__main__":
    v3a = np.array([0.160096, 0.0, 0.987101])          # 之前算出的 th2 轴
    v3b = np.array([0.0, 0.0, 1.0])                    # 任选第二个初始向量
    print("zLength = 0.7, scale = 1.31, 残差每圈随机（seed 固定）\n")
    show("初始向量 A: v3 = (0.160096, 0, 0.987101)", run(v3a))
    show("初始向量 B: v3 = (0, 0, 1)", run(v3b))

    print("=" * 78)
    print("对照：残差固定成同一方向（(0.6,0.3,0.74) 归一化）")
    show("固定残差 · 初始向量 A", run(v3a, residual_mode="fixed", fixed_res=(0.6, 0.3, 0.74)))
