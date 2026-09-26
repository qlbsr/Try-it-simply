# -*- coding: utf-8 -*-
"""判据终检：修正几何之后，
   ① 预算灵敏度是否从 0.7% 升到 O(1)
   ② 反解误差是否掉到 < 1% 步长

预算模型（沿用 pwx_budget_curve.py 的语义）：
    E(x) = 第二层弧（锚点弧）的弯曲能量，弦 = 交接处 (j1, j2)
    s* = 解 E(exp_start(s·ĝ)) = E(start) − B   （预算耗尽点）
    next = exp_start(s*·ĝ)

对照：旧几何（弦取 v_c/v_c1、弧取 H=|v_final|） vs 修正几何（弧穿过端点、弦取真实交点）

运行: python _pwx_budget_fixed.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections, bend_energy
from pwx_fixed_step import step

ZL = 0.7
R = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
RES0 = nz([0.6, 0.3, 0.74])
rng = np.random.default_rng(13)


def tangent_basis(u):
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    return t1, nz(np.cross(u, t1))


def E_at(x, q1, q2):
    a = make_arc(x, q1, q2)
    if a is None or not math.isfinite(a["k"]):
        return float("inf")
    return bend_energy(a, 4001)


def budget_point(start, ghat, B, q1, q2, iters=45, hmax=math.pi / 2):
    u = nz(start)
    E0 = E_at(u * R, q1, q2)
    if not math.isfinite(E0):
        return u * R, 0.0, False
    target = E0 - B
    f = lambda s: E_at(nz(math.cos(s) * u + math.sin(s) * ghat) * R, q1, q2) - target
    lo, hi = 0.0, hmax
    flo, fhi = f(lo), f(hi)
    if not (math.isfinite(flo) and math.isfinite(fhi)) or flo * fhi > 0:
        return nz(math.cos(hi) * u + math.sin(hi) * ghat) * R, hi, False
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if flo * fm <= 0:
            hi = mid
        else:
            lo, flo = mid, fm
    s = 0.5 * (lo + hi)
    return nz(math.cos(s) * u + math.sin(s) * ghat) * R, s, True


def move(start, dirv, B, q1, q2):
    u = nz(start)
    t1, _ = tangent_basis(u)
    w = dirv - float(np.dot(dirv, u)) * u
    n = np.linalg.norm(w)
    ghat = (w / n) if n > 1e-9 else t1
    p, s, ok = budget_point(u, ghat, B, q1, q2)
    return p, s, ok


# ==================================================================== 两种几何
s0 = vss1(V3, RES0, ZL)
old_q = (s0["v_c"], s0["v_c1"])                     # 旧：弦 = 退化返回的"端点"

o = step(V3, RES0)
new_arc1 = make_arc(o["geom"]["V"], o["geom"]["V_A"], o["geom"]["V_D"])
junctions, st = find_intersections(new_arc1, o["geom"]["v_c"], o["geom"]["v_c1"])
if len(junctions) >= 2:
    new_q = tuple(new_arc1["P"](v) for v in junctions[:2])   # 新：弦 = 真实交点
else:
    new_q = old_q

print("=" * 78)
print("0. 两种『弦』的定义")
print("=" * 78)
print("  旧（降级返回）: q1 = %s" % np.array2string(old_q[0], precision=6))
print("                  q2 = %s   弦长 %.6f" % (np.array2string(old_q[1], precision=6),
                                               np.linalg.norm(old_q[1] - old_q[0])))
print("  新（真实交点）: q1 = %s" % np.array2string(new_q[0], precision=6))
print("                  q2 = %s   弦长 %.6f" % (np.array2string(new_q[1], precision=6),
                                               np.linalg.norm(new_q[1] - new_q[0])))
print("  两弦之差: |Δq1| = %.6f   |Δq2| = %.6f"
      % (np.linalg.norm(new_q[0] - old_q[0]), np.linalg.norm(new_q[1] - old_q[1])))

print()
print("=" * 78)
print("判据①  预算灵敏度：B 变 ⇒ 位移是否变成 O(1)（旧：0.7%）")
print("=" * 78)
for tag, qq in (("旧弦", old_q), ("新弦", new_q)):
    print()
    print("  [%s]  起点 = v3" % tag)
    print("     %8s %12s %14s %14s" % ("B", "s (rad)", "位移", "终点能量"))
    disp = []
    for B in (0.05, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0):
        p, s, ok = move(V3, RES0, B, *qq)
        d = float(np.linalg.norm(p - nz(V3) * R))
        disp.append(d)
        print("     %8.2f %12.6f %14.6f %14.6f%s" % (B, s, d, E_at(p, *qq),
                                                     "" if ok else "   (预算花不完)"))
    span = max(disp) - min(disp)
    rel = span / max(disp) if max(disp) > 0 else 0.0
    print("     ⇒ 位移跨度 = %.6f ，相对 = %.4f%%" % (span, 100 * rel))

print()
print("=" * 78)
print("判据②  反解误差：给定球面曲线，逐段解 (dir, B)")
print("=" * 78)
K = 5
traj = [R * nz([math.cos(0.5 * math.pi * k / K), math.sin(0.5 * math.pi * k / K), 0.0])
        for k in range(K + 1)]
step_len = float(np.linalg.norm(traj[1] - traj[0]))
print("  段长 = %.4f   判据 = 1%% 步长 = %.4e" % (step_len, 0.01 * step_len))

for tag, qq in (("旧弦", old_q), ("新弦", new_q)):
    print()
    print("  [%s]" % tag)
    axis = traj[0]
    dirv = RES0.copy()
    B = 1.0
    errs = []
    for k in range(K):
        target = traj[k + 1]
        for _ in range(25):
            a0, _, _ = move(axis, dirv, B, *qq)
            r = target - a0
            if np.linalg.norm(r) < 3e-3:
                break
            t1, t2 = tangent_basis(nz(dirv))
            h, dB = 1e-3, 1e-3

            def fwd(dv, bb):
                p, _, _ = move(axis, dv, bb, *qq)
                return p

            J = np.column_stack([(fwd(nz(dirv + h * t1), B) - a0) / h,
                                 (fwd(nz(dirv + h * t2), B) - a0) / h,
                                 (fwd(dirv, B + dB) - a0) / dB])
            try:
                d, *_ = np.linalg.lstsq(J, r, rcond=None)
            except np.linalg.LinAlgError:
                break
            dirv = nz(dirv + np.clip(d[0], -0.3, 0.3) * t1 + np.clip(d[1], -0.3, 0.3) * t2)
            B = max(1e-4, B + np.clip(d[2], -1.0, 1.0))
        p, _, _ = move(axis, dirv, B, *qq)
        e = float(np.linalg.norm(target - p))
        errs.append(e)
        print("     段 %d: 误差 %.4e (%.1f%% 步长)  B = %.4f" %
              (k, e, 100 * e / step_len, B))
        axis = target
    print("     ⇒ max = %.4e  中位 = %.4e  ⇒ %s"
          % (max(errs), float(np.median(errs)),
             "可以模拟该曲线 ✓" if max(errs) < 0.01 * step_len else "仍不能 ✗"))

print()
print("=" * 78)
print("③  灵敏度来源：E_at 对锚点的梯度（B 能否有效推动锚点）")
print("=" * 78)
for tag, qq in (("旧弦", old_q), ("新弦", new_q)):
    u = nz(V3)
    t1, t2 = tangent_basis(u)
    g = []
    for t in (t1, t2):
        h = 1e-4
        gp = E_at(nz(u + h * t) * R, *qq)
        gm = E_at(nz(u - h * t) * R, *qq)
        g.append((gp - gm) / (2 * h))
    print("  [%s]  |∇E| = %.4f   E(起点) = %.6f" %
          (tag, math.hypot(g[0], g[1]), E_at(u * R, *qq)))
