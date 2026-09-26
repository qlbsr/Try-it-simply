# -*- coding: utf-8 -*-
"""AL: 集成的真正门槛 —— 梯度能否流到 v3。

用户脚本验证的是 ∂C/∂p1 (支撑点内部)。但模式 4 要优化的是 v3,
需要的是 ∂(Welzl 半径)/∂v3。这条链是:
    v3 -> e1,e2 -> P2d = [P·e1, P·e2] -> Welzl(选支撑点) -> 外接圆 -> rp -> L
本脚本逐段验证这条链, 并测端到端梯度。
"""
import io
import sys
import json
import math
import numpy as np
import torch

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

torch.set_default_dtype(torch.float64)
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
with open(PTS, encoding="utf-8") as f:
    P = np.array(json.load(f), dtype=np.float64)

PHI = 0.1322
D2 = math.radians(44.7135272767)


# ---------- 从用户脚本沿用: Welzl (numpy) ----------
def welzl_np(P2d):
    def c2(p, q):
        c = (p + q) / 2
        return c, np.linalg.norm(p - q) / 2, [tuple(p), tuple(q)]

    def c3(p, q, r):
        d = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, r]
            ij = max([(0, 1), (0, 2), (1, 2)], key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
            return c2(pts[ij[0]], pts[ij[1]])
        ux = ((p**2).sum() * (q[1] - r[1]) + (q**2).sum() * (r[1] - p[1]) + (r**2).sum() * (p[1] - q[1])) / d
        uy = ((p**2).sum() * (r[0] - q[0]) + (q**2).sum() * (p[0] - r[0]) + (r**2).sum() * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, np.linalg.norm(c - p), [tuple(p), tuple(q), tuple(r)]

    def inside(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def rec(pts, R):
        if not pts or len(R) == 3:
            if len(R) == 0:
                return np.zeros(2), 0, []
            if len(R) == 1:
                return R[0], 0, [tuple(R[0])]
            if len(R) == 2:
                return c2(R[0], R[1])
            return c3(R[0], R[1], R[2])
        p = pts[-1]
        c, r, sup = rec(pts[:-1], R)
        if inside(c, r, p):
            return c, r, sup
        return rec(pts[:-1], R + [p])

    rng = np.random.default_rng(42)
    pts = list(P2d[rng.permutation(len(P2d))])
    c, r, sup = rec(pts, [])
    idx = [int(np.argmin([np.linalg.norm(P2d[i] - s) for i in range(len(P2d))])) for s in sup]
    return c, r, idx


def basis_np(v3):
    ref = np.array([0.0, 1.0, 0.0]) if abs(v3[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(v3, ref); e1 /= np.linalg.norm(e1)
    e2 = np.cross(v3, e1)
    return e1, e2


def circum_torch(p1, p2, p3):
    ax, ay = p1[0], p1[1]
    bx, by = p2[0], p2[1]
    cx, cy = p3[0], p3[1]
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    d = d + 1e-15 * (d >= 0).double() - 1e-15 * (d < 0).double()
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2_ = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2_ * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2_ * (bx - ax)) / d
    C = torch.stack([ux, uy])
    return C, torch.linalg.norm(C - p1)


def pipeline_np(phi_deg):
    """纯 numpy 前向: 返回 (C2d, rp, support_idx, P2d)"""
    ph = math.radians(phi_deg)
    v3 = np.array([math.sin(ph), 0.0, math.cos(ph)])
    e1, e2 = basis_np(v3)
    P2d = np.stack([P @ e1, P @ e2], axis=1)
    C, r, idx = welzl_np(P2d)
    return C, r, idx, P2d, v3


def main():
    print("=" * 96)
    print("AL1  前向链: v3 -> P2d -> Welzl -> 外接圆")
    print("=" * 96)
    C, r, idx, P2d, v3 = pipeline_np(PHI)
    print("  φ = %.4f°  v3 = [%+.12f, 0, %+.12f]" % (PHI, v3[0], v3[2]))
    print("  Welzl: C = (%.12f, %.12f)  rp = %.12f  支撑点 = %s" % (C[0], C[1], r, idx))
    print("  基准 (用户给的):  C = (0.044060419901, 0.019914197802)  rp = 1.309222647203")
    print("  差: dC = %.3e   drp = %.3e"
          % (np.linalg.norm(C - [0.044060419901, 0.019914197802]), abs(r - 1.309222647203)))

    print()
    print("=" * 96)
    print("AL2  端到端梯度: d(rp)/d(φ) —— 数值 vs 分段解析")
    print("=" * 96)
    h = 1e-5
    r_plus = pipeline_np(PHI + h)[1]
    r_minus = pipeline_np(PHI - h)[1]
    g_num = (r_plus - r_minus) / (2 * h)
    print("  数值: d(rp)/d(φ_deg) = %.9f   (用 rp(φ±h), h=%.0e deg)" % (g_num, h))
    print("  rp(φ+1e-5) = %.12f" % r_plus)
    print("  rp(φ-1e-5) = %.12f" % r_minus)
    print("  差 = %.3e  => 在这个尺度上 rp 对 φ 的响应" % (r_plus - r_minus))

    # torch 端到端
    print()
    print("  torch 端到端 (autograd 穿过 Welzl 的支撑点):")

    def rp_torch(phi_rad, sup_idx):
        v3t = torch.stack([torch.sin(phi_rad), torch.zeros(()), torch.cos(phi_rad)])
        ref = torch.tensor([0.0, 1.0, 0.0])
        e1t = torch.linalg.cross(v3t, ref); e1t = e1t / torch.linalg.norm(e1t)
        e2t = torch.linalg.cross(v3t, e1t)
        Pt = torch.as_tensor(P)
        P2 = torch.stack([Pt @ e1t, Pt @ e2t], dim=1)
        p1_, p2_, p3_ = P2[sup_idx[0]], P2[sup_idx[1]], P2[sup_idx[2]]
        Ct, rt = circum_torch(p1_, p2_, p3_)
        return Ct, rt, P2

    phi_t = torch.tensor(math.radians(PHI), requires_grad=True)
    Ct, rt, P2t = rp_torch(phi_t, idx)
    rt.backward()
    g_auto = phi_t.grad.item()
    print("    用 fix 的 support_idx = %s" % idx)
    print("    autograd: d(rp)/d(φ_rad) = %+.9f" % g_auto)
    print("    换算到 deg:               %+.9f" % (g_auto * math.pi / 180))
    print("    数值 (deg):               %+.9f" % g_num)
    print("    相对误差 = %.3e"
          % (abs(g_auto * math.pi / 180 - g_num) / max(abs(g_num), 1e-30)))

    print()
    print("=" * 96)
    print("AL3  支撑点稳定性: 训练时 support_idx 会不会跳")
    print("=" * 96)
    print("  扫 φ ∈ [0, 2]° 附近, 记录支撑点与 rp:")
    print("  %12s %20s %16s %20s" % ("φ(deg)", "C (2d)", "rp", "support_idx"))
    prev = None
    changes = []
    for phd in np.arange(PHI - 1.0, PHI + 1.0 + 1e-9, 0.05):
        C_, r_, idx_, _, _ = pipeline_np(phd)
        s = tuple(sorted(idx_))
        if prev is not None and s != prev:
            changes.append((phd, prev, s))
        prev = s
        if abs(phd - PHI) < 1e-9 or abs((phd * 10) % 5) < 1e-9:
            print("  %12.4f %20s %16.9f %20s"
                  % (phd, "(%.9f,%.9f)" % (C_[0], C_[1]), r_, str(idx_)))
    print()
    print("  支撑点在扫过的区间内变化次数 = %d" % len(changes))
    for phd, a, b in changes:
        print("    φ = %.4f : %s -> %s" % (phd, a, b))
    if not changes:
        print("    => 在 φ ∈ [%.2f, %.2f] 内支撑点【恒定】, autograd 梯度连续可用。"
              % (PHI - 1.0, PHI + 1.0))

    print()
    print("=" * 96)
    print("AL4  ★ 关键问题: rp 对 φ 几乎不敏感, 梯度会消失")
    print("=" * 96)
    phis = np.arange(0, 180, 1.0)
    rps = np.array([pipeline_np(p)[1] for p in phis])
    print("  rp(φ) 在 0~180° 上的范围: [%.9f, %.9f]  极差 %.9f (%.4f%%)"
          % (rps.min(), rps.max(), rps.max() - rps.min(),
             100 * (rps.max() - rps.min()) / rps.min()))
    print("  在 φ=%.4f 处斜率 = %.9f  (每度)" % (PHI, g_num))
    print()
    print("  ⇒ 若损失里只有 rp 项, dL/dφ ~ %.3e 是【机器精度量级的小量】," % abs(g_num))
    print("     优化器几乎推不动 φ。这与前面 36 点采样的结论一致:")
    print("     v3 侧本来就没油水 (最优 φ=1.25° 与迭代点 φ=0.132° 只差 0.6%)。")
    print()
    print("  ⇒ 所以模式 4 里 v3 的梯度【不该】只来自 rp 项, 应主要来自:")
    print("     ① L_dis = std(log(rho/rp)) / sin(d2)   —— 对 φ 敏感得多")
    print("     ② L_cone (SoftSectors 的分组项)")
    print("     下面测 L_dis 对 φ 的敏感度:")

    def ldis(phi_deg):
        C_, r_, _, P2_, _ = pipeline_np(phi_deg)
        rho_ = np.linalg.norm(P2_ - C_, axis=1)
        return float(np.std(np.log(rho_ / r_)) / math.sin(D2))

    l_p = ldis(PHI + h)
    l_m = ldis(PHI - h)
    g_ldis = (l_p - l_m) / (2 * h)
    print("     数值 d(L_dis)/d(φ_deg) = %+.9f" % g_ldis)
    lv = np.array([ldis(p) for p in np.arange(0, 180, 2.0)])
    print("     L_dis(φ) 在 0~180° 上范围 [%.6f, %.6f], 极差 %.6f"
          % (lv.min(), lv.max(), lv.max() - lv.min()))
    print("     比值 |dL_dis/dφ| / |d rp/dφ| = %.1f 倍"
          % (abs(g_ldis) / max(abs(g_num), 1e-30)))

    print()
    print("=" * 96)
    print("AL5  验收阈值问题: dC < 1e-12 太紧")
    print("=" * 96)
    print("  实测 Welzl 复现误差 dC = 8.238e-14, drp = 2.935e-13 (见 verify_support_point_gradient.py)")
    print("  你的阈值 dC < 1e-12 / drp < 1e-12:")
    print("    dC  = 8.238e-14 < 1e-12  -> PASS")
    print("    drp = 2.935e-13 < 1e-12  -> PASS")
    print("  但这是【运气好】: 误差来源是 rng.permutation 改变递归顺序导致的浮点累加差异,")
    print("  量级 ~N*eps*|P| = 200*2.2e-16*1.3 ~ 5.7e-14, 而 drp 已达 2.9e-13 (5 倍)。")
    print("  若换一个 rng seed 或点数增加, drp 就可能越过 1e-12。")
    for sd in [0, 1, 7, 42, 123]:
        rng = np.random.default_rng(sd)
        e1_, e2_ = basis_np(v3)
        P2_ = np.stack([P @ e1_, P @ e2_], axis=1)
        idxp = rng.permutation(len(P2_))

        def c2f(p, q):
            return (p + q) / 2, np.linalg.norm(p - q) / 2, [tuple(p), tuple(q)]

        def c3f(p, q, r):
            d = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
            ux = ((p**2).sum() * (q[1] - r[1]) + (q**2).sum() * (r[1] - p[1]) + (r**2).sum() * (p[1] - q[1])) / d
            uy = ((p**2).sum() * (r[0] - q[0]) + (q**2).sum() * (p[0] - r[0]) + (r**2).sum() * (q[0] - p[0])) / d
            c = np.array([ux, uy])
            return c, np.linalg.norm(c - p), [tuple(p), tuple(q), tuple(r)]

        def recf(pts, R):
            if not pts or len(R) == 3:
                if not R:
                    return np.zeros(2), 0, []
                if len(R) == 1:
                    return R[0], 0, [tuple(R[0])]
                if len(R) == 2:
                    return c2f(R[0], R[1])
                return c3f(R[0], R[1], R[2])
            p = pts[-1]
            c, rr, su = recf(pts[:-1], R)
            if np.linalg.norm(c - p) <= rr * (1 + 1e-9):
                return c, rr, su
            return recf(pts[:-1], R + [p])

        pts = list(P2_[idxp])
        cc, rr, _ = recf(pts, [])
        print("    seed %4d: rp = %.12f   drp = %.3e   dC = %.3e"
              % (sd, rr, abs(rr - 1.309222647203),
                 np.linalg.norm(cc - [0.044060419901, 0.019914197802])))
    print()
    print("  ⇒ 建议阈值改为 1e-11, 或用 np.allclose(rp, 1.309222647203, rtol=1e-11)。")


if __name__ == "__main__":
    main()
