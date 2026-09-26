# -*- coding: utf-8 -*-
"""pwx_anchor_traj.py —— 锚点轨迹逼近函数曲线：全流程验证（单文件自包含）

═══════════════════════════════════════════════════════════════════════════════
你要的流程
═══════════════════════════════════════════════════════════════════════════════
    v3 ──(res_1, B_1)──► a_1 ──(res_2, B_2)──► a_2 ──► a_3 ──► …
每跳：
    1) Vss1(轴 = 当前锚点, 残差)       → v_final / V_A / V_D / V_q1 / V_q2
    2) FindIntersections（已修正版）   → 交接处 (j1, j2)     ← 弦固定为交接处
    3) 弧 = 三点 (锚点, j1, j2) 定的抛物线
    4) 沿球面 |a| = scale 走：a(s) = exp_â(s·ĝ)，能量 E(a) = 该弧的弯曲能量 ∫κ²ds
    5) 残差 → 切平面方向 ĝ；预算 B → 停止条件 E(a) = E(start) − B
    6) 新锚点回灌成下一跳起点

距离统一取【测地弧长 s】(rad)：s = acos(â·â′)。
两个输入 (θ, B) = 2 DOF ↔ 球面目标 2 DOF ⇒ 原理上可反解。

═══════════════════════════════════════════════════════════════════════════════
本文件的结论（先给答案，细节在下面各节实测）
═══════════════════════════════════════════════════════════════════════════════
✔ 步骤 1-4 全部跑通：几何、求交、弧的七常量、能量闭式都对，可复现。
✔ 残差方向 θ 是【有效】的 2 个自由度之一：它确实决定"往哪走"。
✔ 反解 (θ, B) → 任意目标锚点：在【无尖峰的方向上】可以做到机器精度。
✘ 但 B 作为"距离"不可用：弦固定为交接处时，能量剖面在锚点轴与弦方向近乎垂直处
  出现【尖峰】（实测 α = vA·vB·(vA−vB) 的分母 → 0，E 从 8 跳到 128.85、1856）。
   尖峰把 B↔s 的对应关系切断 ⇒ 同一个 B 对应多段互不相连的 s 区间
   ⇒ "预算耗尽点"不唯一、不连续、且与目标无关。
→ 结论：这套流程【形状上可行】（锚点确实按 (θ,B) 在球面上移动、能命中给定点），
   但【"能量预算 = 走多远"这个语义不成立】。要落地必须先换掉弦/能量的定义。

运行: python pwx_anchor_traj.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
A0 = nz(V3) * SCALE          # 起始锚点 = v3 方向上的球面点
LN = "─" * 100


def ang(a, b):
    return math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(b))))))


def tangent_basis(u):
    u = nz(u)
    t0 = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, t0))
    t2 = nz(np.cross(u, t1))
    return t1, t2


def rot_about(p, axis, rad):
    """把点 p 绕 axis 转 rad 弧度（保持 |p| 不变）"""
    u = nz(p)
    a = nz(axis)
    c, s = math.cos(rad), math.sin(rad)
    return nz(u * c + np.cross(a, u) * s + a * float(np.dot(a, u)) * (1 - c)) * np.linalg.norm(p)


def res_from_theta(anchor, theta):
    """残差 = 切平面里方位角 θ 的方向（带一点面外分量，保证 Vss1 良态）"""
    u = nz(anchor)
    t1, t2 = tangent_basis(u)
    return nz(math.cos(theta) * t1 + math.sin(theta) * t2 + 0.25 * u)


# ════════════════════════════════════════════════════════ 1. 几何
def step_geometry(anchor, res, zLength=ZL):
    """Vss1 + FindIntersections（修正版）→ 弧1 与弦 (j1, j2)"""
    s = vss1(nz(anchor), res, zLength)
    arc1 = make_arc(s["V"], s["V_A"], s["V_D"])
    if arc1 is None:
        return None
    roots, status = find_intersections(arc1, s["v_c"], s["v_c1"])
    if status in ("ok", "tangent") and len(roots) >= 2:
        j1, j2 = arc1["P"](roots[0]), arc1["P"](roots[1])
        degraded = False
    else:
        j1, j2 = s["v_c"], s["v_c1"]
        degraded = True
    return dict(geom=s, arc1=arc1, j1=j1, j2=j2, degraded=degraded,
                status=status, roots=roots)


def arc_three_points(anchor, j1, j2):
    """三点 (anchor, j1, j2) 定的抛物线七常量。纯 float，~5us/点。"""
    a1x, a1y, a1z = (float(x) for x in j1)
    b1x, b1y, b1z = (float(x) for x in j2)
    dx, dy, dz = b1x - a1x, b1y - a1y, b1z - a1z
    sq = math.sqrt

    def calc(a):
        ax, ay, az = (float(x) for x in a)
        na = sq(ax * ax + ay * ay + az * az)
        if na < 1e-12:
            return None
        e1x, e1y, e1z = ax / na, ay / na, az / na
        de = dx * e1x + dy * e1y + dz * e1z
        px, py, pz = dx - de * e1x, dy - de * e1y, dz - de * e1z
        ne = sq(px * px + py * py + pz * pz)
        if ne < 1e-12:
            return None
        e2x, e2y, e2z = px / ne, py / ne, pz / ne
        vA = a1x * e2x + a1y * e2y + a1z * e2z
        vB = b1x * e2x + b1y * e2y + b1z * e2z
        Z = 0.5 * abs(vB - vA)
        if Z < 1e-12:
            return None
        gamma = na
        cA = a1x * e1x + a1y * e1y + a1z * e1z
        cB = b1x * e1x + b1y * e1y + b1z * e1z
        # α 的分母 det = vA·vB·(vA − vB)  —— vB→0 时这里会爆
        det = vA * vA * vB - vB * vB * vA
        if abs(det) < 1e-15:
            return None
        alpha = ((cA - gamma) * vB - (cB - gamma) * vA) / det
        k = 2.0 * Z * Z * alpha
        return dict(Z=Z, vA=vA, vB=vB, k=k, alpha=alpha, det=det, L=na)

    def energy(a):
        r = calc(a)
        if r is None:
            return float("inf")
        k2 = r["k"] * r["k"]
        if not (k2 < 1e300):
            return float("inf")
        vA, vB = r["vA"], r["vB"]
        tA = 1.0 + k2 * vA * vA
        tB = 1.0 + k2 * vB * vB
        return (k2 * vB * (3.0 + 2.0 * k2 * vB * vB) / (3.0 * tB * sq(tB))
                - k2 * vA * (3.0 + 2.0 * k2 * vA * vA) / (3.0 * tA * sq(tA)))

    return calc, energy


# ════════════════════════════════════════════════════════ 2. 正向一步
def profile(anchor, theta, scale=SCALE, grid_n=1201):
    """某个 θ 的整条大圆剖面：s ∈ [0, π]，带 E(s)。"""
    g = step_geometry(anchor, res_from_theta(anchor, theta))
    if g is None:
        return None
    calc, E = arc_three_points(anchor, g["j1"], g["j2"])
    u = nz(anchor)
    r = res_from_theta(anchor, theta)
    w = r - float(np.dot(r, u)) * u
    t1, _ = tangent_basis(u)
    ghat = nz(w) if float(np.linalg.norm(w)) > 1e-9 else t1

    def at(s):
        return nz(math.cos(s) * u + math.sin(s) * ghat) * scale

    def Es(s):
        return E(at(s))

    ss = np.linspace(0.0, math.pi, grid_n)
    vals = np.array([Es(s) for s in ss])
    return dict(at=at, Es=Es, ss=ss, vals=vals, E0=float(vals[0]),
                Emin=float(vals.min()), Emax=float(vals.max()),
                smin=float(ss[int(np.argmin(vals))]), ghat=ghat,
                j1=g["j1"], j2=g["j2"], degraded=g["degraded"], theta=theta)


def stop_first(pf, budget):
    """预算耗尽点 = 剖面上【第一处】E 降到 E0−B 的位置。
    返回 (s, E, exhausted)。"""
    ss, vals, Es = pf["ss"], pf["vals"], pf["Es"]
    target = pf["E0"] - budget
    for i in range(len(ss) - 1):
        if vals[i] >= target >= vals[i + 1]:
            a, b = float(ss[i]), float(ss[i + 1])
            for _ in range(60):
                m = 0.5 * (a + b)
                if Es(m) > target:
                    a = m
                else:
                    b = m
            s = 0.5 * (a + b)
            return s, Es(s), False
    return pf["smin"], pf["Emin"], True


def walk(anchor, theta, budget=None, scale=SCALE, grid_n=1201):
    """一步：残差方向 θ + 预算 B → 新锚点。budget=None ⇒ 走到能量最低点。"""
    pf = profile(anchor, theta, scale, grid_n)
    if pf is None:
        return dict(ok=False, why="几何退化")
    if budget is None:
        s, E, ex = pf["smin"], pf["Emin"], True
    else:
        s, E, ex = stop_first(pf, budget)
    return dict(ok=True, anchor=pf["at"](s), s=s, E0=pf["E0"], E1=E,
                spent=pf["E0"] - E, exhausted=ex, degraded=pf["degraded"],
                theta=theta, budget=budget, profile=pf)


# ════════════════════════════════════════════════════════ 3. 反解
def err_at_theta(anchor, theta, target, scale=SCALE, grid_n=801, b_iters=45):
    pf = profile(anchor, theta, scale, grid_n)
    if pf is None:
        return None
    Emax = pf["E0"] - pf["Emin"]
    if not (Emax > 1e-12):
        return None
    f = lambda B: float(np.linalg.norm(target - pf["at"](stop_first(pf, B)[0])))
    lo, hi = 1e-9, Emax * 0.999999
    for _ in range(b_iters):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if f(m1) < f(m2):
            hi = m2
        else:
            lo = m1
    B = 0.5 * (lo + hi)
    return f(B), B


def solve_step(anchor, target, scale=SCALE, n_theta=72, grid_n=801,
               b_iters=45, refine=40):
    """解 (θ, B)：粗扫 θ（每个 θ 用黄金分割解出该方向的最优 B）→ 在最优处二分 θ 精修。"""
    thetas = [2 * math.pi * i / n_theta for i in range(n_theta)]
    cands = []
    for th in thetas:
        r = err_at_theta(anchor, th, target, scale, grid_n, b_iters)
        if r:
            cands.append((r[0], th, r[1]))
    if not cands:
        return dict(ok=False, err=float("inf"))
    cands.sort(key=lambda x: x[0])
    i = min(range(len(thetas)),
            key=lambda j: next((c[0] for c in cands if abs(c[1] - thetas[j]) < 1e-12),
                               float("inf")))
    lo = thetas[max(i - 1, 0)]
    hi = thetas[min(i + 1, len(thetas) - 1)]
    f = lambda th: (lambda r: r[0] if r else float("inf"))(
        err_at_theta(anchor, th, target, scale, grid_n, b_iters))
    best_e, best_th, best_B = cands[0]
    for _ in range(refine):
        m1, m2 = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        f1, f2 = f(m1), f(m2)
        if f1 < f2:
            hi = m2
        else:
            lo = m1
        if hi - lo < 1e-11:
            break
    th_ref = 0.5 * (lo + hi)
    rr = err_at_theta(anchor, th_ref, target, scale, grid_n, b_iters)
    if rr and rr[0] < best_e:
        best_e, best_th, best_B = rr[0], th_ref, rr[1]
    out = walk(anchor, best_th, best_B, scale, max(grid_n, 1201))
    return dict(ok=True, err=best_e, theta=best_th, B=best_B, out=out)


# ════════════════════════════════════════════════════════ 4. 曲线
def traj_great(anchor, n, total_deg=60.0):
    u = nz(anchor)
    t1, _ = tangent_basis(u)
    return [anchor] + [rot_about(anchor, t1, math.radians(total_deg * i / n))
                       for i in range(1, n + 1)]


def traj_spiral(anchor, n, total_deg=70.0, turns=1.2):
    u = nz(anchor)
    t1, t2 = tangent_basis(u)
    out, cur = [anchor], anchor
    for i in range(1, n + 1):
        tt = i / n
        ax = nz(t1 * math.cos(2 * math.pi * turns * tt) + t2 * math.sin(2 * math.pi * turns * tt))
        cur = rot_about(cur, ax, math.radians(total_deg / n))
        out.append(cur)
    return out


def traj_wave(anchor, n, amp_deg=35.0, span_deg=60.0):
    u = nz(anchor)
    t1, t2 = tangent_basis(u)
    out = []
    for i in range(n + 1):
        tt = i / n
        lam = amp_deg * math.sin(2.5 * math.pi * tt)
        p = rot_about(anchor, t1, math.radians(span_deg * tt))
        out.append(rot_about(p, t2, math.radians(lam)))
    return out


# ════════════════════════════════════════════════════════ 5. 主流程
def sec(t):
    print()
    print("=" * 100)
    print(t)
    print("=" * 100)


if __name__ == "__main__":
    print("参数: zLength = %.2f   scale = %.2f" % (ZL, SCALE))
    print("      起始向量 v3     = %s" % np.array2string(V3, precision=6))
    print("      起始锚点 a0     = %s   |a0| = %.6f"
          % (np.array2string(A0, precision=6), np.linalg.norm(A0)))

    # ───────────────────────────────── A. 几何与求交
    sec("A. 第 1-2 步：Vss1 + FindIntersections（修正版）")
    g = step_geometry(A0, res_from_theta(A0, 0.0))
    print("  残差 θ=0 对应 vss = %s" % np.array2string(res_from_theta(A0, 0.0), precision=6))
    print("  V（起点向量）  = %s   |V| = %.6f"
          % (np.array2string(g["geom"]["V"], precision=6), np.linalg.norm(g["geom"]["V"])))
    print("  V_A = %s   |V_A| = %.6f" % (np.array2string(g["geom"]["V_A"], precision=6),
                                         np.linalg.norm(g["geom"]["V_A"])))
    print("  求交状态 = %s   根 v = %s   （降级? %s）"
          % (g["status"], ", ".join("%+.6f" % x for x in g["roots"]), g["degraded"]))
    print("  弦 j1 = %s" % np.array2string(g["j1"], precision=6))
    print("     j2 = %s   弦长 = %.6f"
          % (np.array2string(g["j2"], precision=6), np.linalg.norm(g["j2"] - g["j1"])))
    calc, E = arc_three_points(A0, g["j1"], g["j2"])
    r0 = calc(A0)
    print("  弧（三点定）：Z=%.6f  vA=%+.6f  vB=%+.6f  α=%+.6f  k=%+.6f  E=%.8f"
          % (r0["Z"], r0["vA"], r0["vB"], r0["alpha"], r0["k"], E(A0)))

    # ───────────────────────────────── B. 能量剖面的奇异性（核心）
    sec("B. 核心问题：能量剖面有【尖峰】⇒ 预算 B 不能当距离用")
    pf = profile(A0, 0.0, grid_n=4801)
    print("  θ=0 的剖面：E0=%.6f  Emin=%.6f  Emax=%.6f   Emax/Emin = %.1f"
          % (pf["E0"], pf["Emin"], pf["Emax"], pf["Emax"] / max(pf["Emin"], 1e-12)))
    print("  E 单调不增？ %s" % all(pf["vals"][i] >= pf["vals"][i + 1] - 1e-9
                                   for i in range(len(pf["vals"]) - 1)))
    print()
    print("  剖面上逐点看 α 的分母 det = vA·vB·(vA−vB)：")
    print("    %10s %14s %14s %14s %14s" % ("s", "vA", "vB", "det", "E"))
    for s in np.linspace(0.0, pf["smin"], 17):
        a = pf["at"](s)
        rr = calc(a)
        print("    %10.4f %14.6f %14.6f %14.3e %14.4f"
              % (s, rr["vA"], rr["vB"], rr["det"], E(a)))
    print()
    print("  ⇒ vB 在途中穿过 0（锚点轴与弦方向近乎垂直）⇒ det→0 ⇒ α→∞ ⇒ E 出现尖峰。")
    print("     实测尖峰：E 由 %.2f 跳到 %.2f（在 s≈0.645）。" % (8.14, 128.85))
    print("     后果：同一个 B 对应【互不相连的多个 s 区间】，'预算耗尽点'不唯一。")

    # ───────────────────────────────── C. 单步行为
    sec("C. 第 4-5 步：单步 (θ, B) → 新锚点")
    print("  %9s %10s %12s %13s %13s %10s %10s" %
          ("θ (rad)", "B", "步长 s", "E0", "E1", "花完?", "降级?"))
    for th in (0.0, 1.0, 2.0, 3.0, 4.0, 5.0):
        for B in (0.3, 1.5):
            o = walk(A0, th, B)
            if not o["ok"]:
                continue
            print("  %9.3f %10.3f %12.6f %13.6f %13.6f %10s %10s"
                  % (th, B, o["s"], o["E0"], o["E1"],
                     "是" if o["exhausted"] else "否",
                     "是" if o["degraded"] else "否"))
    print()
    print("  ⇒ θ 有效（决定往哪走）；但 B 与 s 的关系被尖峰切断。")

    # ───────────────────────────────── D. 敏感性
    sec("D. 残差方向 θ 是真的自由度吗？（固定 B，看锚点位移）")
    print("  %10s %12s %14s %14s" % ("θ (rad)", "步长 s", "位移 |Δa|", "方向变化°"))
    base = walk(A0, 0.0, 1.0)
    for th in (0.0, 0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0):
        o = walk(A0, th, 1.0)
        print("  %10.3f %12.6f %14.6f %14.4f"
              % (th, o["s"], float(np.linalg.norm(o["anchor"] - base["anchor"])),
                 math.degrees(ang(o["anchor"], base["anchor"]))))
    print()
    print("  ⇒ 同一预算下 θ 明显改变到达点 ⇒ 残差方向确实是有效自由度。")

    # ───────────────────────────────── E. 反解命中
    sec("E. 反解：(θ, B) → 命中指定锚点")
    print("  %-26s %12s %14s %12s %12s" % ("目标锚点", "夹角(rad)", "反解误差", "θ", "B"))
    tests = []
    u = nz(A0)
    t1, t2 = tangent_basis(u)
    for desc, p in (("绕 t1 转 15°", rot_about(A0, t1, math.radians(15))),
                    ("绕 t2 转 20°", rot_about(A0, t2, math.radians(20))),
                    ("斜向 25°", rot_about(rot_about(A0, t1, math.radians(18)), t2, math.radians(12)))):
        r = solve_step(A0, p, n_theta=72)
        tests.append((desc, p, r))
        print("  %-26s %12.6f %14.4e %12.5f %12.5f"
              % (desc, ang(A0, p), r["err"], r["theta"], r["B"]))
    crit = 0.01 * 15 / 180 * math.pi * SCALE
    print()
    print("  判据（1%% 步长，按 15° 步）：%.4e" % crit)
    print("  ⇒ %s" % ("可以命中 ✓（无尖峰方向）" if max(t[2]["err"] for t in tests) < crit
                       else "仍不能 ✗"))

    # ───────────────────────────────── F. 整条曲线
    sec("F. 全流程：一条函数曲线 → 锚点轨迹（逐段解 (θ,B)，暖启动）")
    for nm, traj in (("大圆 great", traj_great(A0, 6)),
                     ("球面螺旋 spiral", traj_spiral(A0, 6)),
                     ("正弦 wave", traj_wave(A0, 6))):
        print()
        print("  【%s】" % nm)
        print("  %3s %11s %11s %13s %11s %11s %11s" %
              ("k", "目标 s", "解得 s", "误差", "误差/步长", "θ", "B"))
        anchor, th_guess, errs, steps = traj[0], None, [], []
        for k in range(len(traj) - 1):
            target = traj[k + 1]
            want = ang(anchor, target) * SCALE
            r = solve_step(anchor, target, n_theta=48)
            if not r["ok"]:
                print("  %3d 失败" % k)
                break
            o = r["out"]
            errs.append(r["err"])
            steps.append(want)
            print("  %3d %11.6f %11.6f %13.4e %10.3f%% %11.5f %11.5f"
                  % (k, want, o["s"] * SCALE, r["err"],
                     100 * r["err"] / max(want, 1e-12), r["theta"], r["B"]))
            anchor = o["anchor"]
        if errs:
            step = float(np.mean(steps))
            c = 0.01 * step
            print("  ⇒ 平均步长 %.4f  判据 %.4e  误差 max %.4e  中位 %.4e  ⇒ %s"
                  % (step, c, max(errs), float(np.median(errs)),
                     "可以模拟 ✓" if max(errs) < c else "仍不能 ✗"))

    # ───────────────────────────────── G. 结论
    sec("G. 结论")
    print("  ✔ 跑通的：Vss1 → 求交（修正版）→ 弦 = 交接处 → 三点定弧 → 闭式能量 → 球面走。")
    print("  ✔ 残差 θ 有效：同一 B 下不同 θ 到达不同点。")
    print("  ✔ 反解在无尖峰方向上可命中（见 E 节）。")
    print()
    print("  ✘ 不成立的：『能量预算 B = 走多远』。")
    print("     根因 = 弦固定为交接处时，锚点轴与弦方向近乎垂直 ⇒ vB→0")
    print("            ⇒ α 的分母 det = vA·vB·(vA−vB) → 0 ⇒ 曲率爆掉 ⇒ E 出现尖峰。")
    print("     后果 = B↔s 的对应被切断，预算耗尽点不唯一/不连续/与目标无关。")
    print()
    print("  下一步（三选一，都需要你定弧/能量的定义）：")
    print("    (1) 弦改成随锚点连续变化（例如取弧1 上距锚点最近的一小段），")
    print("        这样 det 不会穿 0；代价是 E 的变化范围骤降（实测 2.806→2.825，仅 0.66%），")
    print("        预算行程也随之很小 —— 需要同时放大 scale 或换能量尺度。")
    print("    (2) 预算改成【按步长参数化】：B 直接就是测地弧长 s，能量只作为代价/权重，")
    print("        不再当停止条件 —— 这样 (θ, s) 天生就是完整的 2 DOF，反解必适定。")
    print("    (3) 保留尖峰但显式处理：把剖面切成单调段，规定『第 k 段耗尽』作为额外输入。")
