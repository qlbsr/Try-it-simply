# -*- coding: utf-8 -*-
"""能量当预算 + 残差当方向：Move(start, dir, B, j1, j2) → next
     ĝ  = dir 在切平面的投影方向（残差给方向）
     s* = 解 E(exp_start(s·ĝ)) = E(start) − B     （预算耗尽点，二分）
     next = exp_start(s*·ĝ)
每步 2 个输入（dir 的 1 个方位 + 预算 B）= 目标点的 2 DOF ⇒ 原则上可反解。
测试：给定球面上的曲线，逐段解 (dir, B) 看误差，判定能否模拟该曲线。
"""
import math
import numpy as np
from pwx_anchor_loop import vss1, find_intersections, second_layer_energy, nz

np.random.seed(13)
R = 1.31


def tangent_basis(u):
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def E_at(x, q1, q2):
    return second_layer_energy(x, q1, q2)


def budget_point(start, ghat, B, q1, q2, iters=40):
    """沿大圆走，直到能量下降恰为 B；返回该点（B 大 ⇒ 走得远）"""
    u = nz(start)
    E0 = E_at(u * R, q1, q2)
    if not np.isfinite(E0):
        return u * R, 0.0
    target = E0 - B
    lo, hi = 0.0, math.pi / 2
    f = lambda s: E_at(nz(math.cos(s) * u + math.sin(s) * ghat) * R, q1, q2) - target
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        # 预算花不完（能量沿方向单调下降但到不了 target）⇒ 取端点
        return nz(math.cos(hi) * u + math.sin(hi) * ghat) * R, hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if f(mid) * flo <= 0: hi = mid
        else: lo, flo = mid, f(mid)
    s = 0.5 * (lo + hi)
    return nz(math.cos(s) * u + math.sin(s) * ghat) * R, s


def move(start, dirv, B, q1, q2):
    """残差 dir 定方向，预算 B 定距离"""
    u = nz(start)
    t1, t2 = tangent_basis(u)
    w = dirv - np.dot(dirv, u) * u              # 残差在切平面的分量
    n = np.linalg.norm(w)
    if n < 1e-9:
        w = t1
        n = 1.0
    ghat = w / n
    return budget_point(u, ghat, B, q1, q2)


def main():
    zLength = 0.7
    v3 = nz([0.160096, 0.0, 0.987101])
    res0 = nz([0.6, 0.3, 0.74])
    s0 = vss1(v3, res0, zLength)
    j = find_intersections(s0["V"], s0["V_3"], s0["v_c"], s0["v_c1"])
    q1, q2 = j[0], j[1]
    E0 = E_at(nz(v3) * R, q1, q2)
    print("弦 = 交接处（%s）；起点能量 E(v3) = %.5f" % ("有解" if j[2] is False else "降级为端点", E0))

    # ---- 先看单步：B 增大 ⇒ 走得更远（预算语义是否成立）----
    print("\n--- 单步：预算 B ⇒ 走过距离 s ---")
    for B in (0.05, 0.5, 2.0, 5.0, 10.0):
        p, s = move(v3, res0, B, q1, q2)
        print("  B = %6.2f ⇒ s = %.4f rad，终点位移 %.4f，终点能量 %.5f"
              % (B, s, np.linalg.norm(p - nz(v3) * R), E_at(p, q1, q2)))

    # ---- 曲线 → (dir, B) 反解 ----
    print("\n--- 给定曲线，逐段解 (dir, B) ---")
    K = 5
    traj = [R * nz([math.cos(0.5 * math.pi * k / K), math.sin(0.5 * math.pi * k / K), 0.0])
            for k in range(K + 1)]

    def forward(axis, dirv, B):
        p, _ = move(axis, dirv, B, q1, q2)
        return p

    errs = []
    axis = traj[0]
    dirv = res0.copy()
    B = 1.0
    for k in range(K):
        target = traj[k + 1]
        for it in range(25):
            a0 = forward(axis, dirv, B)
            r = target - a0
            if np.linalg.norm(r) < 3e-3: break
            t1, t2 = tangent_basis(nz(dirv))
            h, dB = 1e-3, 1e-3
            J = np.column_stack([(forward(axis, nz(dirv + h * t1), B) - a0) / h,
                                 (forward(axis, nz(dirv + h * t2), B) - a0) / h,
                                 (forward(axis, dirv, B + dB) - a0) / dB])
            d, *_ = np.linalg.lstsq(J, r, rcond=None)
            dirv = nz(dirv + np.clip(d[0], -0.3, 0.3) * t1 + np.clip(d[1], -0.3, 0.3) * t2)
            B = max(1e-4, B + np.clip(d[2], -1.0, 1.0))
        e = float(np.linalg.norm(target - forward(axis, dirv, B)))
        errs.append(e)
        print("  段 %d: 步长 %.4f  误差 %.3e (%.1f%% 步长)  B = %.4f  dir = (%+.3f,%+.3f,%+.3f)"
              % (k, np.linalg.norm(target - axis), e, 100 * e / np.linalg.norm(target - axis),
                 B, dirv[0], dirv[1], dirv[2]))
        axis = target
    print("→ 反解误差 max = %.3e，中位 %.3e（判据 < 1%% 步长 = %.3e）⇒ %s"
          % (max(errs), float(np.median(errs)), 0.01 * 0.4115,
             "可以模拟该曲线 ✓" if max(errs) < 0.01 * 0.4115 else "仍不能 ✗"))


if __name__ == "__main__":
    main()
