# -*- coding: utf-8 -*-
"""黎曼梯度细搜 vs 8 向盲试：Python 实现 + 对比 + "曲线 → 残差" 反解测试。

forward(一步)： 起点 from --(细搜)--> 锚点 anchor
reverse(每段)： 给定目标锚点 target，解残差方向 dir 使 forward 命中 target
"""
import math
import numpy as np
from pwx_anchor_loop import vss1, find_intersections, second_layer_energy, nz

np.random.seed(11)
EVALS = [0]          # 能量求值计数器


def E_unit(u, scale, q1, q2):
    EVALS[0] += 1
    return second_layer_energy(nz(u) * scale, q1, q2)


def tangent_basis(u):
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def riemann_grad(u, scale, q1, q2, eps=1e-5):
    t1, t2 = tangent_basis(u)
    g1 = (E_unit(u + eps * t1, scale, q1, q2) - E_unit(u - eps * t1, scale, q1, q2)) / (2 * eps)
    g2 = (E_unit(u + eps * t2, scale, q1, q2) - E_unit(u - eps * t2, scale, q1, q2)) / (2 * eps)
    if not np.isfinite(g1): g1 = 0.0
    if not np.isfinite(g2): g2 = 0.0
    return g1 * t1 + g2 * t2


def line_search_geodesic(u, ghat, hmax, scale, q1, q2, iters=20):
    gr = 0.6180339887498949
    a, b = 0.0, hmax
    c, d = b - gr * (b - a), a + gr * (b - a)
    Fc = E_unit(math.cos(c) * u + math.sin(c) * ghat, scale, q1, q2)
    Fd = E_unit(math.cos(d) * u + math.sin(d) * ghat, scale, q1, q2)
    for _ in range(iters):
        if Fc < Fd:
            b, d, Fd = d, c, Fc
            c = b - gr * (b - a)
            Fc = E_unit(math.cos(c) * u + math.sin(c) * ghat, scale, q1, q2)
        else:
            a, c, Fc = c, d, Fd
            d = a + gr * (b - a)
            Fd = E_unit(math.cos(d) * u + math.sin(d) * ghat, scale, q1, q2)
    return 0.5 * (a + b)


def walk_grad(frm, scale, q1, q2, h0=0.25, max_step=60, h_min=1e-6, gtol=1e-7):
    """黎曼：切平面梯度定方向 + 测地线线搜定步长"""
    path = []
    u = nz(frm) if np.linalg.norm(frm) > 1e-12 else np.array([0.0, 0, 1.0])
    h = h0
    e = E_unit(u, scale, q1, q2)
    path.append(u * scale)
    for _ in range(max_step):
        g = riemann_grad(u, scale, q1, q2)
        gn = np.linalg.norm(g)
        if gn < gtol: break
        ghat = -g / gn
        hmax = min(2 * h, math.pi / 2)
        ho = line_search_geodesic(u, ghat, hmax, scale, q1, q2, 20)
        if ho < h_min: break
        nxt = nz(math.cos(ho) * u + math.sin(ho) * ghat)
        en = E_unit(nxt, scale, q1, q2)
        if not (en < e): break
        u, e, h = nxt, en, ho
        path.append(u * scale)
    return path


def walk_8dir(frm, scale, q1, q2, h0=0.25, max_step=200, h_min=1e-6, tol=1e-9):
    """8 向盲试 + 步长 ×0.7 收缩"""
    path = []
    u = nz(frm) if np.linalg.norm(frm) > 1e-12 else np.array([0.0, 0, 1.0])
    cur = u * scale
    h = h0
    e = E_unit(u, scale, q1, q2)
    path.append(cur.copy())
    if not np.isfinite(e): return path
    for _ in range(max_step):
        t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
        tang = nz(np.cross(u, t0))
        best, bestE = u, e
        for s in range(8):
            ang = s * math.pi / 4
            d = math.cos(ang) * tang + math.sin(ang) * np.cross(u, tang)
            cand = nz(math.cos(h) * u + math.sin(h) * d)
            ec = E_unit(cand, scale, q1, q2)
            if ec < bestE * (1 - tol): bestE, best = ec, cand
        if np.array_equal(best, u): h *= 0.7
        else: u, e = best, bestE
        path.append(u * scale)
        if h < h_min: break
    return path


def main():
    scale, zLength = 1.31, 0.7
    v3 = nz([0.160096, 0.0, 0.987101])
    res = nz([0.6, 0.3, 0.74])
    s = vss1(v3, res, zLength)
    j = find_intersections(s["V"], s["V_3"], s["v_c"], s["v_c1"])
    j1, j2 = (j[0], j[1])
    print("弦 = 交接处:", "有解" if j[2] is False else "降级为端点")
    q1, q2 = j1, j2

    print("\n%-26s %10s %8s %12s %12s" % ("方法", "求值次数", "步数", "起能量", "终能量"))
    for name, fn in (("8 向盲试", walk_8dir), ("黎曼梯度+线搜", walk_grad)):
        EVALS[0] = 0
        p = fn(v3, scale, q1, q2)
        e0 = second_layer_energy(nz(p[0]) * scale, q1, q2)
        e1 = second_layer_energy(nz(p[-1]) * scale, q1, q2)
        print("%-26s %10d %8d %12.5f %12.5f" % (name, EVALS[0], len(p) - 1, e0, e1))

    # ---------------- 反向：曲线 → 残差 ----------------
    print("\n--- 反向：给定球面上的曲线，解每段的残差方向 ---")
    K = 6
    traj = []
    for k in range(K + 1):
        t = k / K
        th = 0.5 * math.pi * t
        traj.append(scale * np.array([math.cos(th), math.sin(th), 0.0]))

    def forward_dir(axis, dirv, scale, use_grad=True):
        s = vss1(axis, dirv, zLength)
        j = find_intersections(s["V"], s["V_3"], s["v_c"], s["v_c1"])
        q1, q2 = j[0], j[1]
        p = (walk_grad if use_grad else walk_8dir)(axis, scale, q1, q2,
                                                   h0=0.25, max_step=12)
        return nz(p[-1]) * scale

    errs = []
    axis = traj[0]
    for k in range(K):
        target = traj[k + 1]
        dirv = nz(target + 0.25 * np.random.randn(3))       # 初值
        for it in range(20):                                 # 切平面 2D 牛顿
            a0 = forward_dir(axis, dirv, scale)
            r = target - a0
            if np.linalg.norm(r) < 2e-3 * scale: break
            t1, t2 = tangent_basis(dirv)
            h = 1e-4
            a1 = forward_dir(axis, nz(dirv + h * t1), scale)
            a2 = forward_dir(axis, nz(dirv + h * t2), scale)
            J = np.column_stack([(a1 - a0) / h, (a2 - a0) / h])
            d, *_ = np.linalg.lstsq(J, r, rcond=None)
            step = d[0] * t1 + d[1] * t2
            n = np.linalg.norm(step)
            dirv = nz(dirv + min(n, 0.4) * (step / n if n > 1e-12 else 0.0))
        err = float(np.linalg.norm(target - forward_dir(axis, dirv, scale)))
        errs.append(err)
        print("  段 %d: |Δ| = %.4f  反解误差 = %.3e  (%.2f%% 步长)"
              % (k, np.linalg.norm(target - axis), err, 100 * err / np.linalg.norm(target - axis)))
        axis = target
    print("→ 反解误差 max = %.3e，中位 = %.3e（判据：< 1%% 步长 = %.3e）"
          % (max(errs), float(np.median(errs)), 0.01 * 0.343))


if __name__ == "__main__":
    main()
