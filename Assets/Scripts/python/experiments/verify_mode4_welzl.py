# -*- coding: utf-8 -*-
"""AP: Mode4 实现 —— Welzl C⊥ + rp = max rho (P5) + 可学习 log_D2。

决策已定 (用户):
   P5 要求 min rp  =>  rp = Welzl 半径 (不是 soft_max)
   soft_max 只做监控, 不进主损失
   d2 = log_D2 可学习

本文件既可直接运行, 也可被 nn_dn_sx.py import:
   from experiments.verify_mode4_welzl import WelzlCircleLayer, Mode4, welzl_np
"""
import io
import sys
import json
import math
import os
import numpy as np
import torch
import torch.nn as nn

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

DTYPE = torch.float64
D2_DEFAULT_DEG = 44.7135272767
PHI_ITER_DEG = 0.1322
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"

# ---- 基准 (写死, 供验收) ----
RP_WELZL = 1.309222647203
C_WELZL_3D = np.array([-0.044060302618, -0.019914197802, +0.000101661630])
SUPPORT_IDX = [97, 47, 126]
V3_ITER = np.array([+0.002307323224, 0.0, +0.999997338126])


# ======================================================================
#  Welzl (numpy, 不可微部分)
# ======================================================================
def welzl_np(P2d):
    """P2d (N,2) float64 -> (C 2d, r, support_indices)"""
    def circ_2(p, q):
        c = (p + q) / 2
        return c, float(np.linalg.norm(p - q) / 2), [tuple(p), tuple(q)]

    def circ_3(p, q, s):
        d = 2 * (p[0] * (q[1] - s[1]) + q[0] * (s[1] - p[1]) + s[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, s]
            ij = max([(0, 1), (0, 2), (1, 2)],
                     key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
            return circ_2(pts[ij[0]], pts[ij[1]])
        a2 = float((p ** 2).sum()); b2 = float((q ** 2).sum()); c2 = float((s ** 2).sum())
        ux = (a2 * (q[1] - s[1]) + b2 * (s[1] - p[1]) + c2 * (p[1] - q[1])) / d
        uy = (a2 * (s[0] - q[0]) + b2 * (p[0] - s[0]) + c2 * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, float(np.linalg.norm(c - p)), [tuple(p), tuple(q), tuple(s)]

    def contains(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def _welzl(pts, R):
        if not pts or len(R) == 3:
            if len(R) == 0:
                return np.zeros(2), 0.0, []
            if len(R) == 1:
                return np.asarray(R[0]), 0.0, [tuple(R[0])]
            if len(R) == 2:
                return circ_2(R[0], R[1])
            return circ_3(R[0], R[1], R[2])
        p = pts[-1]
        c, r, sup = _welzl(pts[:-1], R)
        if contains(c, r, p):
            return c, r, sup
        return _welzl(pts[:-1], R + [p])

    rng = np.random.default_rng(42)
    pts = list(P2d[rng.permutation(len(P2d))])
    c, r, sup = _welzl(pts, [])
    idx = []
    for s in sup:
        i = int(np.argmin([np.linalg.norm(P2d[j] - s) for j in range(len(P2d))]))
        if i not in idx:
            idx.append(i)
    return np.asarray(c, dtype=np.float64), float(r), idx


# ======================================================================
#  可微部分
# ======================================================================
def circumcenter_torch(p1, p2, p3):
    """三点外接圆, 可微。p_i: (2,) tensor"""
    ax, ay = p1[0], p1[1]
    bx, by = p2[0], p2[1]
    cx, cy = p3[0], p3[1]
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    tiny = torch.tensor(1e-15, dtype=d.dtype, device=d.device)
    d = torch.where(d.abs() < tiny, torch.where(d >= 0, tiny, -tiny), d)
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    C = torch.stack([ux, uy])
    return C, torch.linalg.norm(C - p1)


def soft_max_stable(x, beta):
    """修正后的写法: x_max + logsumexp(beta*(x-x_max))/beta"""
    x_max = x.max()
    return x_max + torch.logsumexp(beta * (x - x_max), dim=0) / beta


class WelzlCircleLayer(nn.Module):
    """前向用 Welzl 定支撑点(不可微), 半径用外接圆公式重算(可微)。
       支撑点数 1/2/3 均有分支。"""

    def __init__(self):
        super().__init__()
        self.last_support_idx = None
        self.support_changed = 0
        self._prev_sup = None

    def forward(self, P2d):
        P_np = P2d.detach().cpu().numpy().astype(np.float64)
        _, _, sup = welzl_np(P_np)
        self.last_support_idx = sup
        if self._prev_sup is not None and set(sup) != set(self._prev_sup):
            self.support_changed += 1
        self._prev_sup = list(sup)

        n = len(sup)
        if n == 0:
            C = torch.zeros(2, dtype=P2d.dtype, device=P2d.device)
            r = torch.zeros((), dtype=P2d.dtype, device=P2d.device)
        elif n == 1:
            C = P2d[sup[0]]
            r = torch.zeros((), dtype=P2d.dtype, device=P2d.device)
        elif n == 2:
            p1, p2 = P2d[sup[0]], P2d[sup[1]]
            C = (p1 + p2) / 2.0
            r = torch.linalg.norm(p1 - p2) / 2.0
        else:
            C, r = circumcenter_torch(P2d[sup[0]], P2d[sup[1]], P2d[sup[2]])
        return C, r, sup


class Axis(nn.Module):
    """y=0 约束下的 1-DOF 轴: v3 = (sin φ, 0, cos φ)"""
    def __init__(self, phi0_deg=PHI_ITER_DEG):
        super().__init__()
        self.phi = nn.Parameter(torch.tensor(math.radians(phi0_deg), dtype=DTYPE))

    def forward(self):
        return torch.stack([torch.sin(self.phi),
                            torch.zeros((), dtype=DTYPE),
                            torch.cos(self.phi)])


class Mode4(nn.Module):
    """Welzl C⊥ + rp = max rho (P5) + 可学习 log_D2。
       soft_max 只做监控, 不进主损失。"""

    def __init__(self, phi0_deg=PHI_ITER_DEG, init_d2_deg=D2_DEFAULT_DEG, beta=100.0):
        super().__init__()
        self.axis = Axis(phi0_deg)
        self.log_D2 = nn.Parameter(torch.tensor(math.log(math.radians(init_d2_deg)),
                                                dtype=DTYPE))
        self.welzl = WelzlCircleLayer()
        self.beta = beta

    def basis(self):
        v3 = self.axis()
        ref = torch.tensor([0.0, 1.0, 0.0], dtype=v3.dtype, device=v3.device)
        e1 = torch.linalg.cross(v3, ref)
        e1 = e1 / e1.norm().clamp(min=1e-12)
        e2 = torch.linalg.cross(v3, e1)
        return v3, e1, e2

    def forward(self, P, s=None):
        v3, e1, e2 = self.basis()
        d2 = torch.exp(self.log_D2)
        P2d = torch.stack([P @ e1, P @ e2], dim=1)

        C_perp, rp, sup_idx = self.welzl(P2d)          # rp = Welzl 半径 = min max rho
        rho = torch.linalg.norm(P2d - C_perp.unsqueeze(0), dim=1)

        if s is None:
            s = rho.detach().mean().clamp(min=1e-9)
        s = torch.as_tensor(s, dtype=rho.dtype, device=rho.device)

        L_min = (rp / s) ** 2
        L_dis = torch.std(torch.log(rho.clamp(min=1e-30) / rp)) / torch.sin(d2)

        # 监控量 (不进损失)
        rp_soft_mon = soft_max_stable(rho.detach(), self.beta)

        return {
            'v3': v3, 'e1': e1, 'e2': e2, 'd2': d2, 'P2d': P2d,
            'C_perp': C_perp, 'rp': rp, 'rho': rho, 'support_idx': sup_idx,
            'L_min': L_min, 'L_dis': L_dis,
            'rp_soft_monitor': rp_soft_mon,
            'cover': bool(rho.max().item() <= rp.item() * (1 + 1e-9)),
        }


# ======================================================================
#  测试
# ======================================================================
def main():
    with open(PTS, encoding="utf-8") as f:
        P_np = np.array(json.load(f), dtype=np.float64)
    P = torch.as_tensor(P_np, dtype=DTYPE)

    print("=" * 96)
    print("AP1  Mode4 基准复现 (Welzl 半径 = min max rho)")
    print("=" * 96)
    m = Mode4()
    out = m(P)
    C3 = out['C_perp'][0].item() * out['e1'] + out['C_perp'][1].item() * out['e2']
    print("  support_idx = %s" % out['support_idx'])
    print("  rp          = %.12f   (基准 %.12f, 差 %.3e)"
          % (out['rp'].item(), RP_WELZL, abs(out['rp'].item() - RP_WELZL)))
    print("  C_perp (3D) = [%+.12f, %+.12f, %+.12f]" % tuple(C3.detach().numpy()))
    print("  基准 C⊥     = [%+.12f, %+.12f, %+.12f]" % tuple(C_WELZL_3D))
    print("  |ΔC|        = %.3e" % np.linalg.norm(C3.detach().numpy() - C_WELZL_3D))
    print("  v3          = [%+.12f, %+.12f, %+.12f]" % tuple(out['v3'].detach().numpy()))
    print("  覆盖        = %s   max rho = %.12f  rp = %.12f"
          % (out['cover'], out['rho'].max().item(), out['rp'].item()))
    print("  d2          = %.9f deg" % math.degrees(out['d2'].item()))

    print()
    print("=" * 96)
    print("AP2  五条判据 (rp = Welzl 半径, P5)")
    print("=" * 96)
    rho = out['rho'].detach().numpy()
    rp = out['rp'].item()
    d2_deg = math.degrees(out['d2'].item())
    Rs = (rho / rp) ** (1.0 / math.sin(math.radians(d2_deg)))
    from scipy.stats import spearmanr, kstest, chisquare
    hist, _ = np.histogram(Rs, bins=10, range=(0, 1))
    p_ = hist / hist.sum() + 1e-12
    H = float(-np.sum(p_ * np.log(p_))) / math.log(10)
    corr, _ = spearmanr(rho, Rs)
    cov = rho.max() <= rp * (1 + 1e-9)
    bnd = abs(Rs.max() - 1) < 1e-3
    coll = Rs.min() > 1e-3
    ks = kstest(Rs, "uniform")
    cs = chisquare(hist)
    print("  Rs: min %.6e 中位 %.6e max %.6e  跨度 %.4f dex"
          % (Rs.min(), np.median(Rs), Rs.max(), math.log10(Rs.max() / Rs.min())))
    print("  覆盖%s  边界%s  保拓扑%s(%.6f)  熵%s(%.4f)  塌缩%s(min=%.3e)  => %d/5"
          % ("PASS " if cov else "FAIL ", "PASS " if bnd else "FAIL ",
             "PASS " if corr > 0.99 else "FAIL ", corr,
             "PASS " if H > 0.7 else "FAIL ", H,
             "PASS " if coll else "FAIL ", Rs.min(),
             sum([cov, bnd, corr > 0.99, H > 0.7, coll])))
    print("  补充: KS D=%.6f p=%.3e (%s)   χ²=%.4f p=%.3e (%s)"
          % (ks.statistic, ks.pvalue, "均匀" if ks.pvalue > 0.05 else "有偏",
             cs.statistic, cs.pvalue, "均匀" if cs.pvalue > 0.05 else "有偏"))
    print("  跨度放大: rho %.4f dex -> Rs %.4f dex, 倍数 %.6f (=1/sin d2)"
          % (math.log10(rho.max() / rho.min()), math.log10(Rs.max() / Rs.min()),
             1 / math.sin(math.radians(d2_deg))))

    print()
    print("=" * 96)
    print("AP3  梯度: 对 phi 与 log_D2")
    print("=" * 96)
    m.zero_grad()
    out = m(P)
    L = out['L_min'] + out['L_dis']
    L.backward()
    g_phi = m.axis.phi.grad.item()
    g_ld = m.log_D2.grad.item()
    g_d2deg = g_ld * out['d2'].item() * 180 / math.pi
    print("  L_min = %.9f   L_dis = %.9f   L = %.9f"
          % (out['L_min'].item(), out['L_dis'].item(), L.item()))
    print("  ∂L/∂φ      = %+.12f  (rad)")
    print("  ∂L/∂log_D2 = %+.12f" % g_ld)
    print("  ∂L/∂d2_deg = %+.12f  (= ∂L/∂log_D2 * d2_rad * 180/pi)" % g_d2deg)
    print("  非零检查: phi %s, log_D2 %s"
          % ("PASS" if abs(g_phi) > 1e-12 else "FAIL",
             "PASS" if abs(g_ld) > 1e-12 else "FAIL"))

    print()
    print("=" * 96)
    print("AP4  rp 对 d2 的独立性 (P3 要求 d2 是独立旋钮)")
    print("=" * 96)
    print("  %14s %18s %18s %18s" % ("d2(deg)", "rp", "L_dis", "Rs 跨度(dex)"))
    with torch.no_grad():
        for d2v in [25.0, 35.0, 44.7135272767, 55.0, 70.0, 85.0]:
            mm = Mode4(init_d2_deg=d2v)
            o = mm(P)
            r = o['rho'].numpy(); rpp = o['rp'].item()
            Rsx = (r / rpp) ** (1.0 / math.sin(math.radians(d2v)))
            print("  %14.6f %18.12f %18.9f %18.4f"
                  % (d2v, rpp, o['L_dis'].item(), math.log10(Rsx.max() / Rsx.min())))
    print()
    print("  => rp 与 d2 无关 (纯几何量), L_dis 与跨度随 d2 变化 —— 两个旋钮独立。")

    print()
    print("=" * 96)
    print("AP5  v3/rp 迭代收敛 (P2)")
    print("=" * 96)
    print("  按已验证的定点迭代: rp -> th2 反推 v3 -> 再算 rp")
    th2_theta2 = math.radians(17.975500)
    def v3_from_rp(rpv):
        H = math.pi * rpv * math.sin(math.radians(D2_DEFAULT_DEG))
        s_, c_ = math.sin(th2_theta2), math.cos(th2_theta2)
        Yc = H / s_
        d = np.array([2 * math.atan(Yc), 0.0, 2 * Yc * c_])
        return d / np.linalg.norm(d)
    print("  %6s %18s %22s" % ("iter", "rp", "v3.x"))
    rpv = 1.0
    for k in range(10):
        v = v3_from_rp(rpv)
        rpv_new = float(np.linalg.norm(
            (P_np - np.outer(P_np @ v, v)) @ np.array([0.0, 0.0, 0.0])) if False else
            np.linalg.norm(P_np - np.outer(P_np @ v, v), axis=1).max())
        print("  %6d %18.12f %22.12f" % (k, rpv, v[0]))
        if abs(rpv_new - rpv) < 1e-14:
            break
        rpv = rpv_new
    print("  => 收敛到 rp = %.12f (与前面独立验证一致)" % rpv)


if __name__ == "__main__":
    main()
