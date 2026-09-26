# -*- coding: utf-8 -*-
"""MoveByMinEnergy：按你的语义实现 —— (起始位置, 能量, 交接处两点) → 移动后的点

    next = argmin_{ x : d(start, x) = R(energy) }  E₂(x ; j1, j2)
    R(energy) = R0 * tanh(energy / e0)        能量 → 距离（含归一化，防 R→0 塌缩）

两段：a1 = Move(v3, en1, j1, j2)，a2 = Move(a1, en2, j1, j2)（en2 顺序化取上一轮/当前段几何）
并测【敏感度】：改变 energy 或起点，终点是否跟着动（= 反解有没有可能成立）。
"""
import math
import numpy as np
from pwx_anchor_loop import vss1, find_intersections, second_layer_energy, arc_from, bend_energy, nz

np.random.seed(5)
R0 = 1.31
E0 = 1.0


def tangent_basis(u):
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def circle_min(start, energy, q1, q2, n=180, refine=24):
    """在以 start 为心、测地半径 R(energy) 的圆上取 E₂ 最小点"""
    R = R0 * math.tanh(energy / E0)
    R = min(max(R, 1e-4), math.pi / 2)          # 夹取，防塌缩/越界
    u = nz(start)
    t1, t2 = tangent_basis(u)

    def pt(phi):
        d = math.cos(phi) * t1 + math.sin(phi) * t2
        return nz(math.cos(R) * u + math.sin(R) * d) * R0

    best, bf = None, float("inf")
    for i in range(n):
        phi = 2 * math.pi * i / n
        e = second_layer_energy(pt(phi), q1, q2)
        if e < bf: bf, best = e, phi
    # 黄金分割细化
    gr = 0.6180339887498949
    a, b = best - math.pi / n, best + math.pi / n
    c, d = b - gr * (b - a), a + gr * (b - a)
    Fc, Fd = second_layer_energy(pt(c), q1, q2), second_layer_energy(pt(d), q1, q2)
    for _ in range(refine):
        if Fc < Fd:
            b, d, Fd = d, c, Fc
            c = b - gr * (b - a); Fc = second_layer_energy(pt(c), q1, q2)
        else:
            a, c, Fc = c, d, Fd
            d = a + gr * (b - a); Fd = second_layer_energy(pt(d), q1, q2)
    phi = 0.5 * (a + b)
    return pt(phi), second_layer_energy(pt(phi), q1, q2), R, phi


def en_of(vertex, j1, j2):
    a = arc_from(vertex, j1, j2)
    return bend_energy(a, a["vA"], a["vB"]) if a else 0.0


def main():
    zLength = 0.7
    v3 = nz([0.160096, 0.0, 0.987101])
    res = nz([0.6, 0.3, 0.74])
    s = vss1(v3, res, zLength)
    j = find_intersections(s["V"], s["V_3"], s["v_c"], s["v_c1"])
    j1, j2 = j[0], j[1]
    tag = "有解" if j[2] is False else "降级为端点（FindIntersections 无解）"
    print("弦 = 交接处 (%s)" % tag)

    # 第一段：起点 v3，能量 en1 = 起点→交接处 的几何能量
    en1 = en_of(s["V"], j1, j2)
    a1, e_a1, R1, phi1 = circle_min(v3, en1, j1, j2)
    print("\n第一段: en1 = %.5f  R1 = %.4f  phi1 = %+.4f  终点 a1 = (%.4f, %.4f, %.4f)  E₂(a1) = %.5f"
          % (en1, R1, phi1, a1[0], a1[1], a1[2], e_a1))

    # 第二段：起点 a1，能量 en2（顺序化：用当前段的几何能量当尺度）
    en2 = en_of(a1, j1, j2)
    a2, e_a2, R2, phi2 = circle_min(a1, en2, j1, j2)
    print("第二段: en2 = %.5f  R2 = %.4f  phi2 = %+.4f  终点 a2 = (%.4f, %.4f, %.4f)  E₂(a2) = %.5f"
          % (en2, R2, phi2, a2[0], a2[1], a2[2], e_a2))

    # 第三段（继续循环）
    en3 = en_of(a2, j1, j2)
    a3, e_a3, R3, phi3 = circle_min(a2, en3, j1, j2)
    print("第三段: en3 = %.5f  R3 = %.4f  phi3 = %+.4f  终点 a3 = (%.4f, %.4f, %.4f)"
          % (en3, R3, phi3, a3[0], a3[1], a3[2]))

    # ---- 敏感度：能量 ±10% / 起点 ±小扰动，终点是否动 ----
    print("\n--- 敏感度（决定反解是否可能）---")
    base = a1
    for k in (-0.1, 0.1):
        v, _, _, _ = circle_min(v3, en1 * (1 + k), j1, j2)
        print("  en1 ×%.2f  ⇒ 终点位移 %.4f" % (1 + k, np.linalg.norm(v - base)))
    t1, t2 = tangent_basis(nz(v3))
    for h in (0.05, 0.15):
        v, _, _, _ = circle_min(nz(nz(v3) + h * t1), en1, j1, j2)
        print("  起点沿切向移 %.2f ⇒ 终点位移 %.4f" % (h, np.linalg.norm(v - base)))
    # ---- 半径限制下 E₂ 的可达范围（若几乎不变 ⇒ 仍然退化）----
    u = nz(v3); tt1, tt2 = tangent_basis(u)
    ez = [second_layer_energy(nz(math.cos(R1) * u + math.sin(R1) *
          (math.cos(2 * math.pi * i / 180) * tt1 + math.sin(2 * math.pi * i / 180) * tt2)) * R0, j1, j2)
          for i in range(180)]
    print("  半径 R1 圆上 E₂ 范围 [%.5f, %.5f]，跨度 %.5f（跨度≈0 ⇒ 仍然退化）"
          % (min(ez), max(ez), max(ez) - min(ez)))


if __name__ == "__main__":
    main()
