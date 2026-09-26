# -*- coding: utf-8 -*-
"""AK: 用户的 verify_support_point_gradient.py —— 加载器修正后原样跑。

用户脚本的问题:
   第 8 行:  data['points']  ->  points.json 顶层是 list, 会 TypeError
修正: 直接用 np.array(json.load(f))
其余逻辑【原样保留】, 以便诚实报告哪些过、哪些不过。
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

# ============================================================
# 1. 加载数据  (← 修正处)
# ============================================================
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
with open(PTS, encoding="utf-8") as f:
    P = np.array(json.load(f), dtype=np.float64)      # (200, 3)   修正: 原为 data['points']

v3 = np.array([+0.002307323224, 0, +0.999997338126])

# 基准（Welzl）
C_welzl_2d = np.array([+0.044060419901, +0.019914197802])
rp_welzl = 1.309222647203
support_idx = [47, 97, 126]

# ============================================================
# 2. 基底（约定 B）
# ============================================================
ref = np.array([0, 1, 0]) if abs(v3[1]) < 0.9 else np.array([1, 0, 0])
e1 = np.cross(v3, ref); e1 /= np.linalg.norm(e1)
e2 = np.cross(v3, e1)


def project_2d(P):
    return np.stack([P @ e1, P @ e2], axis=1)


# ============================================================
# 3. Welzl（复现基准）
# ============================================================
def welzl(P2d):
    """返回 (C_2d, r, support_indices)"""
    def circle_from_2(p, q):
        c = (p + q) / 2
        r = np.linalg.norm(p - q) / 2
        return c, r, [tuple(p), tuple(q)]

    def circle_from_3(p, q, r):
        d = 2 * (p[0] * (q[1] - r[1]) + q[0] * (r[1] - p[1]) + r[0] * (p[1] - q[1]))
        if abs(d) < 1e-15:
            pts = [p, q, r]
            best = max([(0, 1), (0, 2), (1, 2)],
                       key=lambda ij: np.linalg.norm(pts[ij[0]] - pts[ij[1]]))
            return circle_from_2(pts[best[0]], pts[best[1]])
        ux = ((p**2).sum() * (q[1] - r[1]) + (q**2).sum() * (r[1] - p[1])
              + (r**2).sum() * (p[1] - q[1])) / d
        uy = ((p**2).sum() * (r[0] - q[0]) + (q**2).sum() * (p[0] - r[0])
              + (r**2).sum() * (q[0] - p[0])) / d
        c = np.array([ux, uy])
        return c, np.linalg.norm(c - p), [tuple(p), tuple(q), tuple(r)]

    def contains(c, r, p):
        return np.linalg.norm(c - p) <= r * (1 + 1e-9)

    def _welzl(pts, R):
        if not pts or len(R) == 3:
            if len(R) == 0:
                return np.zeros(2), 0, []
            if len(R) == 1:
                return R[0], 0, [tuple(R[0])]
            if len(R) == 2:
                return circle_from_2(R[0], R[1])
            return circle_from_3(R[0], R[1], R[2])
        p = pts[-1]
        c, r, sup = _welzl(pts[:-1], R)
        if contains(c, r, p):
            return c, r, sup
        return _welzl(pts[:-1], R + [p])

    rng = np.random.default_rng(42)
    pts = list(P2d[rng.permutation(len(P2d))])
    c, r, sup = _welzl(pts, [])
    idx = [int(np.argmin([np.linalg.norm(P2d[i] - s) for i in range(len(P2d))])) for s in sup]
    return c, r, idx


P2d = project_2d(P)
C_w, rp_w, sup_w = welzl(P2d)
print("=== Welzl 复现 ===")
print(f"C   = {C_w}")
print(f"rp  = {rp_w}")
print(f"支撑点 = {sup_w}")
dC_w = np.linalg.norm(C_w - C_welzl_2d)
drp_w = abs(rp_w - rp_welzl)
print(f"与基准差: dC={dC_w:.3e}, drp={drp_w:.3e}")


# ============================================================
# 4. 三点外接圆（PyTorch 可微版）
# ============================================================
def circumcenter_torch(p1, p2, p3):
    ax, ay = p1[0], p1[1]
    bx, by = p2[0], p2[1]
    cx, cy = p3[0], p3[1]
    d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    d = d + 1e-15 * (d >= 0).float() - 1e-15 * (d < 0).float()
    a2 = ax * ax + ay * ay
    b2 = bx * bx + by * by
    c2 = cx * cx + cy * cy
    ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d
    uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d
    C = torch.stack([ux, uy])
    r = torch.linalg.norm(C - p1)
    return C, r


p1 = torch.tensor(P2d[support_idx[0]], dtype=torch.float64, requires_grad=True)
p2 = torch.tensor(P2d[support_idx[1]], dtype=torch.float64, requires_grad=True)
p3 = torch.tensor(P2d[support_idx[2]], dtype=torch.float64, requires_grad=True)
C_t, r_t = circumcenter_torch(p1, p2, p3)
print("\n=== 三点外接圆 vs Welzl ===")
print(f"C   = {C_t.detach().numpy()}")
print(f"rp  = {r_t.item():.12f}")
dC_c = np.linalg.norm(C_t.detach().numpy() - C_w)
drp_c = abs(r_t.item() - rp_w)
print(f"与 Welzl 差: dC={dC_c:.3e}, drp={drp_c:.3e}")

# ============================================================
# 5. 解析梯度 vs 数值梯度
# ============================================================
print("\n=== 梯度检查：∂C/∂p1 ===")
loss = C_t.sum() + r_t
loss.backward()
g_auto_p1 = p1.grad.detach().numpy().copy()

eps = 1e-6
g_num_p1 = np.zeros(2)
for k in range(2):
    p1_ = P2d[support_idx[0]].copy(); p1_[k] += eps
    p2_ = P2d[support_idx[1]]; p3_ = P2d[support_idx[2]]
    p1t = torch.tensor(p1_, dtype=torch.float64)
    p2t = torch.tensor(p2_, dtype=torch.float64)
    p3t = torch.tensor(p3_, dtype=torch.float64)
    C_p, r_p = circumcenter_torch(p1t, p2t, p3t)
    val_p = C_p.sum().item() + r_p.item()

    p1_ = P2d[support_idx[0]].copy(); p1_[k] -= eps
    p1t = torch.tensor(p1_, dtype=torch.float64)
    C_m, r_m = circumcenter_torch(p1t, p2t, p3t)
    val_m = C_m.sum().item() + r_m.item()
    g_num_p1[k] = (val_p - val_m) / (2 * eps)

print(f"autograd: {g_auto_p1}")
print(f"numerical: {g_num_p1}")
grel = np.linalg.norm(g_auto_p1 - g_num_p1) / max(np.linalg.norm(g_num_p1), 1e-12)
print(f"相对误差: {grel:.3e}")

# ============================================================
# 6. 验收
# ============================================================
print("\n=== 验收 ===")
ok1 = abs(rp_w - rp_welzl) < 1e-12
ok2 = np.linalg.norm(C_w - C_welzl_2d) < 1e-12
ok3 = grel < 1e-6
print(f"Welzl 复现: {'PASS' if ok1 and ok2 else 'FAIL'}   (dC={dC_w:.3e}, drp={drp_w:.3e})")
print(f"三外接圆与 Welzl 一致: {'PASS' if dC_c < 1e-12 else 'FAIL'}  (dC={dC_c:.3e})")
print(f"梯度一致: {'PASS' if ok3 else 'FAIL'}   (rel={grel:.3e})")

# ============================================================
# 7. 附加: 支撑点是否真的只有 3 个 / 是否含 rp 最大点
# ============================================================
print("\n=== 附加检查 ===")
rr = np.linalg.norm(P2d - C_w, axis=1)
onb = np.where(np.abs(rr - rp_w) < 1e-9)[0]
print(f"落在包围圆上的点数 = {len(onb)}: {onb.tolist()}")
print(f"用户脚本写死的 support_idx = {support_idx}")
print(f"前三远点按 rho 排序 = {np.argsort(rr)[-6:][::-1].tolist()}")
print(f"最大 rho = {rr.max():.12f}, rp_welzl = {rp_w:.12f}")
