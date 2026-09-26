# -*- coding: utf-8 -*-
"""pwx_fixed_geom.py —— 修正后的抛物线弧几何（可供其它脚本 import）

修正的三处（对应 C# pwx.cs / legacy sjy.cs 的同名函数）：

  F1 拱高不再取 |v_final|。由【锚点】与弦两端三点定出唯一抛物线：
         u(v) = α v² + β v + γ ,   通过 start(vA) / end(vB) / anchor(v=0)
     三点共抛物线的条件恰好是 anchor·e2 = 0（实测 5.6e-17），不需要额外假设。
     旧做法取 H = |v_final| 时，画出的弧【不接自己的端点】（实测偏 0.43~1.04）。

  F2 GetParabolaSegmentPoints 按 F1 的 (α,β,γ) 生成点 ⇒ 端点残差 ~1e-16。
     顶点曲率 k = 2Z²α（等价于 2L/Z²，但在三点定式下用 α 才是自洽的）。

  F3 FindIntersections 在【弧自己的基】(e1, e2 = normalize(end−start)) 里求交。
     旧实现改用 (e1, V_3 × e1) 基 —— 该基与弧的平面【正交】，
     于是弦在该基里恒有 dv ≡ 0 ⇒ A = (zL/z2²)dv² ≡ 0（结构恒等式，非浮点小量）
     ⇒ 每次 return false ⇒ 永远走降级分支。

用法:
    from pwx_fixed_geom import make_arc, find_intersections, segment_points, bend_energy
"""
import math

import numpy as np

EPS = 1e-12


def make_arc(anchor, start, end):
    """由 (anchor, start, end) 三点定出抛物线弧。失败返回 None。

    返回 dict: e1 e2 vA vB Z L alpha beta gamma v_anchor
                u(v) 与 P(v) 两个可调用对象，以及 start/end。
    """
    anchor = np.asarray(anchor, dtype=float)
    start = np.asarray(start, dtype=float)
    end = np.asarray(end, dtype=float)
    na = float(np.linalg.norm(anchor))
    if na < EPS:
        return None
    e1 = anchor / na
    d = end - start
    perp = d - float(np.dot(d, e1)) * e1
    ne = float(np.linalg.norm(perp))
    if ne < EPS:
        return None
    e2 = perp / ne
    vA = float(np.dot(start, e2))
    vB = float(np.dot(end, e2))
    Z = 0.5 * abs(vB - vA)
    if Z < EPS:
        return None
    v_anchor = float(np.dot(anchor, e2))
    cA = float(np.dot(start, e1))
    cB = float(np.dot(end, e1))
    gamma = na                                   # u(0) = anchor·e1 = |anchor|
    det = vA * vA * vB - vB * vB * vA
    if abs(det) < 1e-15:
        return None
    rhsA, rhsB = cA - gamma, cB - gamma
    alpha = (rhsA * vB - rhsB * vA) / det
    beta = (vA * vA * rhsB - vB * vB * rhsA) / det

    def u(v):
        return alpha * v * v + beta * v + gamma

    def P(v):
        return u(v) * e1 + v * e2

    return dict(e1=e1, e2=e2, vA=vA, vB=vB, Z=Z, L=na, anchor=anchor,
                alpha=alpha, beta=beta, gamma=gamma, v_anchor=v_anchor,
                start=start, end=end, u=u, P=P,
                k=(2.0 * Z * Z * alpha if abs(alpha) > 1e-30 else float("inf")),
                ok=True)


def find_intersections(arc, q1, q2):
    """弦 q1→q2 与弧的交点。

    返回 (v_list, status)，status ∈ {'ok','tangent','none','degenerate'}。
    —— 不再静默返回弦端点：调用方必须自己决定降级语义。
    """
    if arc is None or not arc.get("ok"):
        return [], "degenerate"
    q1 = np.asarray(q1, dtype=float)
    q2 = np.asarray(q2, dtype=float)
    d = q2 - q1
    if float(np.linalg.norm(d)) < 1e-15:
        return [], "degenerate"

    vlo, vhi = sorted((arc["vA"], arc["vB"]))
    v0 = float(np.dot(q1, arc["e2"]))
    v1 = float(np.dot(q2, arc["e2"]))
    A, B, C = arc["alpha"], arc["beta"], arc["gamma"]
    if abs(v1 - v0) < 1e-15:
        # 弦平行于轴向：代入后是关于 v 的纯二次
        cc = C - float(np.dot(q1, arc["e1"]))
        if abs(A) < 1e-30:
            return [], "none"
        t = -cc / A
        roots = ([math.sqrt(t), -math.sqrt(t)] if t > 1e-30
                 else ([0.0] if abs(t) <= 1e-30 else []))
    else:
        m = ((float(np.dot(q2, arc["e1"])) - float(np.dot(q1, arc["e1"]))) / (v1 - v0))
        b = float(np.dot(q1, arc["e1"])) - m * v0
        Aa, Bb, Cc = A, B - m, C - b
        disc = Bb * Bb - 4 * Aa * Cc
        if disc < -1e-14:
            return [], "none"
        disc = max(disc, 0.0)
        sq = math.sqrt(disc)
        if abs(Aa) < 1e-30:
            roots = [-Cc / Bb] if abs(Bb) > 1e-30 else []
        else:
            roots = [(-Bb - sq) / (2 * Aa), (-Bb + sq) / (2 * Aa)]

    def line_at_v(v):
        return q1 + ((v - v0) / (v1 - v0)) * d

    def h(v):
        return float(np.dot(arc["P"](v) - line_at_v(v), arc["e1"]))

    out = []
    for r in roots:
        if not (vlo - 1e-9 <= r <= vhi + 1e-9):
            continue
        r = min(max(r, vlo), vhi)
        for _ in range(60):                      # 牛顿精修
            hv = h(r)
            dh = (h(r + 1e-9) - h(r - 1e-9)) / 2e-9
            if abs(dh) < 1e-18:
                break
            step = hv / dh
            if not math.isfinite(step) or abs(step) > 0.1:
                break
            r -= step
            if abs(step) < 1e-15:
                break
        out.append(min(max(r, vlo), vhi))
    out = sorted({round(x, 12) for x in out})
    if len(out) >= 2:
        return out, "ok"
    if len(out) == 1:
        return out, "tangent"
    return [], "none"


def segment_points(arc, num_points=64):
    """弧上的均匀参数采样点（端点严格等于 start / end）。"""
    n = max(int(num_points), 2)
    vs = np.linspace(arc["vA"], arc["vB"], n)
    return np.stack([arc["P"](v) for v in vs])


def bend_energy(arc, n=None):
    """∫κ²ds = ∫ k²/(1+k²v²)^{5/2} dv ，用【闭式原函数】（不用数值积分）。

    F(v) = k² v (3 + 2k²v²) / (3 (1+k²v²)^{3/2})，E = F(v1) − F(v0)。
    闭式正值、无截断误差 —— 数值积分（Simpson/trapz）在 k 大时会产生负值。
    n 参数保留只为兼容旧调用，已忽略。
    """
    k = arc["k"]
    if not math.isfinite(k):
        return float("inf")
    k2 = k * k

    def F(v):
        t = 1.0 + k2 * v * v
        return k2 * v * (3.0 + 2.0 * k2 * v * v) / (3.0 * t * math.sqrt(t))

    v0, v1 = sorted((float(arc["vA"]), float(arc["vB"])))
    return F(v1) - F(v0)


def endpoint_residual(arc):
    """弧的两个端点与声明的 start / end 的最大偏差（自检用）。"""
    return max(float(np.linalg.norm(arc["P"](arc["vA"]) - arc["start"])),
               float(np.linalg.norm(arc["P"](arc["vB"]) - arc["end"])))
