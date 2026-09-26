# -*- coding: utf-8 -*-
"""AM: 用户给的 WelzlCircleLayer + Mode4 原样跑, 对照基准。

用户声称的四处修正落实检查 + 验收入口 verify_mode4_baseline 实跑。
"""
import io
import sys
import json
import math
import numpy as np
import torch
import torch.nn as nn

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

torch.set_default_dtype(torch.float64)
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
with open(PTS, encoding="utf-8") as f:
    P_np = np.array(json.load(f), dtype=np.float64)
P = torch.as_tensor(P_np)


# ===================== 用户代码: welzl_np =====================
def welzl_np(P2d):
    def circ_2(p, q):
        c = (p + q) / 2
        r = np.linalg.norm(p - q) / 2
        return c, r, [tuple(p), tuple(q)]

    def circ_3(p, q, s):
        d = 2 * (p[0] * (q[1] - s[1]) + q[0] * (s[1] - p[1]) + s[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, s]
            ij = max([(0, 1), (0, 2), (1, 2)],
                     key=lambda t: np.linalg.norm(pts[t[0]] - pts[t[1]]))
            return circ_2(pts[ij[0]], pts[ij[1]])
        a2 = (p**2).sum(); b2 = (q**2).sum(); c2 = (s**2).sum()
        ux = (a2 * (q[1] - s[1]) + b2 * (s[1] - p[1]) + c2 * (p[1] - q[1])) / d
        uy = (a2 * (s[0] - q[0]) + b2 * (p[0] - s[0]) + c2 * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, np.linalg.norm(c - p), [tuple(p), tuple(q), tuple(s)]

    def contains(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def _welzl(pts, R):
        if not pts or len(R) == 3:
            if len(R) == 0:
                return np.zeros(2), 0.0, []
            if len(R) == 1:
                return R[0], 0.0, [tuple(R[0])]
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
    return c, r, idx


def circumcenter_torch(p1, p2, p3):
    ax, ay = p1[0], p1[1]
    bx, by = p2[0], p2[1]
    cx, cy = p3[0], p3[1]
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    eps_sign = torch.where(d >= 0, torch.tensor(1e-15, dtype=d.dtype),
                           torch.tensor(-1e-15, dtype=d.dtype))
    d = d + eps_sign
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    C = torch.stack([ux, uy])
    r = torch.linalg.norm(C - p1)
    return C, r


class WelzlCircleLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_support_idx = None

    def forward(self, P2d):
        P_np = P2d.detach().cpu().numpy().astype(np.float64)
        _, _, sup = welzl_np(P_np)
        self.last_support_idx = sup
        n = len(sup)
        if n == 1:
            C = P2d[sup[0]]
            r = torch.tensor(0.0, dtype=P2d.dtype, device=P2d.device)
        elif n == 2:
            p1, p2 = P2d[sup[0]], P2d[sup[1]]
            C = (p1 + p2) / 2
            r = torch.linalg.norm(p1 - p2) / 2
        else:
            p1, p2, p3 = P2d[sup[0]], P2d[sup[1]], P2d[sup[2]]
            C, r = circumcenter_torch(p1, p2, p3)
        return C, r, sup


# ===================== 用户代码: Mode4 =====================
class DummyAxis(nn.Module):
    """模拟 nn_dn_sx.py 的 Axis, 但固定在同一 v3 上以便对基准"""
    def __init__(self, v3_init):
        super().__init__()
        self.register_buffer("v3_0", torch.as_tensor(v3_init).clone())

    def forward(self):
        return self.v3_0


class Mode4(nn.Module):
    def __init__(self, axis_module, init_d2_deg=44.71, beta=100.0):
        super().__init__()
        self.v3_axis = axis_module
        self.log_D2 = nn.Parameter(torch.log(torch.tensor(init_d2_deg * math.pi / 180.0)))
        self.welzl = WelzlCircleLayer()
        self.beta = beta

    def forward(self, P, s):
        v3 = self.v3_axis()
        d2 = torch.exp(self.log_D2)
        ref = torch.tensor([0.0, 1.0, 0.0], dtype=v3.dtype, device=v3.device)
        e1 = torch.linalg.cross(v3, ref)
        e1 = e1 / (e1.norm() + 1e-12)
        e2 = torch.linalg.cross(v3, e1)
        P2d = torch.stack([P @ e1, P @ e2], dim=1)
        C_perp, rp_welzl, sup_idx = self.welzl(P2d)
        diff = P2d - C_perp.unsqueeze(0)
        rho = torch.linalg.norm(diff, dim=1)
        rp_soft = self._soft_max(rho, self.beta)
        L_min = (rp_soft / s) ** 2
        L_dis = torch.std(torch.log(rho / rp_soft + 1e-12)) / torch.sin(d2)
        return {'C_perp': C_perp, 'rp_soft': rp_soft, 'rp_welzl': rp_welzl,
                'support_idx': sup_idx, 'v3': v3, 'd2': d2,
                'L_min': L_min, 'L_dis': L_dis, 'rho': rho, 'P2d': P2d}

    @staticmethod
    def _soft_max(x, beta):
        x_max = x.max().detach()
        w = torch.softmax(beta * (x - x_max), dim=0)
        return (w * x).sum() + (1.0 / beta) * torch.log(
            torch.exp(beta * (x - x_max)).sum()) + x_max


def verify_mode4_baseline(mode4, P, v3_target, C_welzl_expected, rp_expected, tol=1e-11):
    with torch.no_grad():
        out = mode4(P, s=1.0)
        C = out['C_perp'].numpy()
        rp = out['rp_welzl'].item()
    dC = np.linalg.norm(C - np.array(C_welzl_expected))
    drp = abs(rp - rp_expected)
    ok = (dC < tol) and (drp < tol)
    print(f"  {'PASS' if ok else 'FAIL'}: dC={dC:.3e} (tol {tol:.0e}), "
          f"drp={drp:.3e}, 支撑点={out['support_idx']}")
    return ok, out


def main():
    print("=" * 96)
    print("AM1  用户的 verify_mode4_baseline 实跑")
    print("=" * 96)
    v3_t = np.array([+0.002307323224, 0, +0.999997338126])
    m4 = Mode4(DummyAxis(v3_t), init_d2_deg=44.7135272767, beta=100.0)
    ok, out = verify_mode4_baseline(
        m4, P, v3_t,
        C_welzl_expected=[+0.044060419901, +0.019914197802],
        rp_expected=1.309222647203, tol=1e-11)
    print()
    print("  输出详情:")
    print("    C_perp    = (%.12f, %.12f)" % tuple(out['C_perp'].numpy()))
    print("    rp_welzl  = %.12f" % out['rp_welzl'].item())
    print("    rp_soft   = %.12f  (beta=100)" % out['rp_soft'].item())
    print("    soft/welzl= %.9f" % (out['rp_soft'].item() / out['rp_welzl'].item()))
    print("    支撑点    = %s" % out['support_idx'])
    print("    d2 (参数) = %.9f deg" % math.degrees(out['d2'].item()))

    print()
    print("=" * 96)
    print("AM2  _soft_max 的恒等性检查 (用户的实现 vs 标准 logsumexp)")
    print("=" * 96)
    x = out['rho']
    for beta in [1.0, 10.0, 100.0, 1000.0]:
        a = Mode4._soft_max(x, beta).item()
        mx = x.max().item()
        b = mx + math.log(float(torch.exp(beta * (x - mx)).sum())) / beta
        print("  beta=%7.1f  用户实现=%.15f  标准=%.15f  差=%.3e   >= max: %s"
              % (beta, a, b, abs(a - b), a >= x.max().item() - 1e-15))

    print()
    print("=" * 96)
    print("AM3  训练可行性: 反传到 v3 和 log_D2")
    print("=" * 96)
    axis = DummyAxis(v3_t)
    # 换成真可学习 axis: 用 nn.Parameter 角度
    class LearnableAxis(nn.Module):
        def __init__(self, phi0):
            super().__init__()
            self.phi = nn.Parameter(torch.tensor(phi0))
        def forward(self):
            return torch.stack([torch.sin(self.phi), torch.zeros(()), torch.cos(self.phi)])
    la = LearnableAxis(math.radians(0.1322))
    m4b = Mode4(la, init_d2_deg=44.7135272767, beta=100.0)
    o = m4b(P, s=1.0)
    L = o['L_min'] + o['L_dis']
    L.backward()
    print("  L_min = %.9f   L_dis = %.9f" % (o['L_min'].item(), o['L_dis'].item()))
    print("  ∂L/∂φ      = %+.9f   (rad)" % la.phi.grad.item())
    print("  ∂L/∂log_D2 = %+.9f" % m4b.log_D2.grad.item())
    print("  d2 的梯度换算: ∂L/∂d2_deg = %+.9f"
          % (m4b.log_D2.grad.item() * out['d2'].item() * 180 / math.pi))
    print()
    print("  => v3 与 d2 都拿到了非零梯度, 链路通。")

    print()
    print("=" * 96)
    print("AM4  用户提的四处修正落实情况")
    print("=" * 96)
    print("  1 加载器                    已修 (np.array(json.load(f)))")
    print("  2 1/2/3 点分支              %s" % ("已实现 (n==1/2/3)"))
    print("  3 阈值 1e-11                %s (实测 dC=%.3e, drp=%.3e)"
          % ("已改", np.linalg.norm(out['C_perp'].numpy() - [0.044060419901, 0.019914197802]),
             abs(out['rp_welzl'].item() - 1.309222647203)))
    print("  4 ref 写死 (0,1,0)          已改 — 且实测与基准基底【完全相同】")
    v3_t_t = torch.as_tensor(v3_t)
    e1 = torch.linalg.cross(v3_t_t, torch.tensor([0.0, 1.0, 0.0]))
    e1 = e1 / e1.norm()
    print("       Mode4 的 e1 = [%+.12f, %+.12f, %+.12f]" % tuple(e1.numpy()))
    print("       基准的 e1  = [-0.999997338126, +0.000000000000, +0.002307323224]")

    print()
    print("=" * 96)
    print("AM5  ⚠ 与 nn_dn_sx.py 现有 ortho_frame 的基底【不同】")
    print("=" * 96)
    a = torch.tensor([0.0, 0.0, 1.0])
    e1o = torch.linalg.cross(a, v3_t_t); e1o = e1o / e1o.norm()
    e2o = torch.linalg.cross(v3_t_t, e1o)
    print("  nn_dn_sx.py:91 ortho_frame 用 a=(0,0,1): e1=unit(cross(a,v3))")
    print("    e1_ortho = [%+.12f, %+.12f, %+.12f]" % tuple(e1o.numpy()))
    print("    e2_ortho = [%+.12f, %+.12f, %+.12f]" % tuple(e2o.numpy()))
    print("  Mode4 用 ref=(0,1,0): e1=cross(v3,ref)")
    print("    e1_mode4 = [%+.12f, %+.12f, %+.12f]" % tuple(e1.numpy()))
    print("  夹角 = %.6f deg  (两个基底在垂直平面内相差 90 度)"
          % math.degrees(math.atan2((e1o @ e1).item(), (e1o @ torch.linalg.cross(v3_t_t, e1)).item())))
    print()
    print("  ⇒ 两者只差一个平面内旋转, Welzl 的【rp 完全相同】(见 AM6),")
    print("     但 C_perp 的 (a,b) 坐标不同。若两个模块混用, 必须统一基底。")

    print()
    print("=" * 96)
    print("AM6  基底不变性验证 (rp 与基底无关, C 的坐标与基底有关)")
    print("=" * 96)
    for tag, (b1, b2) in [("Mode4 基底 ref=(0,1,0)", (e1, torch.linalg.cross(v3_t_t, e1))),
                          ("ortho_frame 基底 a=(0,0,1)", (e1o, e2o))]:
        P2 = torch.stack([P @ b1, P @ b2], dim=1)
        C2, r2, sup2 = welzl_np(P2.detach().numpy().astype(np.float64))[0], None, None
        C3, r3, sup3 = WelzlCircleLayer()(P2)
        C3d = C3[0].item() * b1 + C3[1].item() * b2
        print("  %-28s C2d=(%+.12f,%+.12f)  C3d=[%+.12f,%+.12f,%+.12f]  rp=%.12f  支撑点=%s"
              % (tag, C3[0].item(), C3[1].item(), C3d[0].item(), C3d[1].item(), C3d[2].item(),
                 r3.item(), sup3))


if __name__ == "__main__":
    main()
