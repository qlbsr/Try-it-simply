# -*- coding: utf-8 -*-
"""反向验证：给定【锚点轨迹】，反解每步的残差方向，看能不能重现这条曲线。

正向： (axis=当前锚点, dir=残差) → Vss1 → 交接处 → 能量搜锚点 = 下一个锚点
反向： 给定下一个锚点 target，解 dir ∈ S² 使 anchor = target（切平面数值 Newton，2x2 最小二乘）

能反解 ⇒ 任意落在球面 |anchor| = scale 上的曲线都能被这套定式模拟。
每一段同时给出抛物线七常量 (L, Z, k, vA, vB)，可以直接拿去重建曲线做比对。
"""
import math
import numpy as np
from pwx_anchor_loop import (vss1, find_intersections, search_anchor, arc_from,
                             bend_energy, nz)

np.random.seed(3)


def forward(axis, dirv, scale):
    s = vss1(axis, dirv)
    j = find_intersections(s["V"], s["V_3"], s["v_c"], s["v_c1"])
    # 反解里把搜索降档（粗搜要跑上千次能量，否则一步就要几十秒）
    anchor, en2 = search_anchor(scale, s["V_q1"], s["V_q2"], coarse=200, refine=15)
    return anchor, s, j, en2


def invert(axis, target, scale, iters=25, tol=2e-3):
    """在 S² 上解 dir，使 forward(axis, dir, scale) ≈ target"""
    dirv = nz(target + 0.3 * np.random.randn(3))          # 任意初值
    err = float("inf")
    for it in range(iters):
        a0, _, _, _ = forward(axis, dirv, scale)
        r = target - a0
        err = float(np.linalg.norm(r))
        if err < tol * scale:
            break
        t = np.array([1.0, 0, 0]) if abs(dirv[0]) < 0.9 else np.array([0, 1.0, 0])
        e1 = nz(np.cross(dirv, t)); e2 = nz(np.cross(dirv, e1))
        h = 1e-4
        a1, _, _, _ = forward(axis, nz(dirv + h * e1), scale)
        a2, _, _, _ = forward(axis, nz(dirv + h * e2), scale)
        J = np.column_stack([(a1 - a0) / h, (a2 - a0) / h])   # 3x2
        d, *_ = np.linalg.lstsq(J, r, rcond=None)
        step = d[0] * e1 + d[1] * e2
        n = np.linalg.norm(step)
        dirv = nz(dirv + min(n, 0.4) * (step / n if n > 1e-12 else step))
    a, s, j, en2 = forward(axis, dirv, scale)
    return dirv, float(np.linalg.norm(target - a)), s, j, en2


def trajectory(kind, n, scale):
    """给定的锚点轨迹（必须落在 |anchor| = scale 的球面上）"""
    out = []
    for i in range(n + 1):
        t = i / n
        if kind == "great_circle":        # 大圆
            th = 0.6 * math.pi * t
            out.append(scale * np.array([math.cos(th), math.sin(th), 0.0]))
        elif kind == "spiral":            # 球面螺旋
            th = 0.8 * math.pi * t
            z = -0.6 + 1.2 * t
            rr = math.sqrt(max(0.0, 1 - z * z))
            out.append(scale * np.array([rr * math.cos(th), rr * math.sin(th), z]))
        elif kind == "sine":              # 球面上的正弦式摆动
            phi = 0.7 * math.pi * t
            lam = 0.5 * math.sin(3.0 * math.pi * t)
            out.append(scale * np.array([math.cos(lam) * math.cos(phi),
                                         math.cos(lam) * math.sin(phi),
                                         math.sin(lam)]))
    return out


def run(kind, n=8, scale=1.31):
    traj = trajectory(kind, n, scale)
    print("=" * 92)
    print("轨迹: %-12s  段数 %d   scale = %.3f   弦长/段 ≈ %.4f"
          % (kind, n, scale, np.linalg.norm(traj[1] - traj[0])))
    print("%3s %12s %12s %12s %10s %9s %9s %9s" %
          ("k", "反解 err", "|Δanchor|", "段长 2Z", "L", "k曲率", "vA", "vB"))
    errs, segs = [], []
    for k in range(n):
        axis, target = traj[k], traj[k + 1]
        dirv, err, s, j, en2 = invert(axis, target, scale)
        a = arc_from(axis, s["V_q1"], s["V_q2"])          # 第二层弧（锚点段的形状）
        errs.append(err)
        if a:
            segs.append((a["L"], a["Z"], a["k"], a["vA"], a["vB"]))
            print("%3d %12.3e %12.4f %12.4f %10.4f %9.4f %9.4f %9.4f" %
                  (k, err, float(np.linalg.norm(target - axis)),
                   a["Z"] * 2, a["L"], a["k"], a["vA"], a["vB"]))
        else:
            print("%3d %12.3e %12.4f   —（弧退化）" % (k, err, float(np.linalg.norm(target - axis))))
    print("→ 反解误差: 中位 %.3e，max %.3e（阈值 %.1e×scale = %.3e）"
          % (np.median(errs), max(errs), 1e-5, 1e-5 * scale))
    if segs:
        L = np.array([s[0] for s in segs]); Z = np.array([s[1] for s in segs])
        span = np.array([s[4] - s[3] for s in segs])
        print("→ 段常量: L ∈ [%.4f,%.4f]，2Z ∈ [%.4f,%.4f]，跨度 vB−vA ∈ [%.4f,%.4f]"
              % (L.min(), L.max(), 2 * Z.min(), 2 * Z.max(), span.min(), span.max()))
    return errs


if __name__ == "__main__":
    allerr = []
    for kind in ("great_circle", "spiral", "sine"):
        allerr += run(kind)
    print("=" * 92)
    print("总结：三条轨迹共 %d 段，反解误差 max = %.3e"
          % (len(allerr), max(allerr)))
    print("若 max 误差 ≈ 0 ⇒ 锚点轨迹可被精确重建 ⇒ 该定式能模拟落在球面上的任意曲线；")
    print("否则说明锚点可达集小于整个球面（自由度不足），需要放开 scale 或增加每段参数。")
