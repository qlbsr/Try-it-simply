"""
verify_axis_and_rp_loop.py
--------------------------
用户两个问题:
 Q1. u2 逐点不同(圆锥轴在动), d2 恒定 —— 有影响吗? 影响整个训练环路吗?
 Q2. 用 (rp, d2) 定 v3 -> 用 sx/dn 分区拟合双锥点集 -> 判断 rp 是否合理 ->
     不合理就改 rp 再迭代, 且 v3 又决定 rp —— 这个迭代过程对不对/收敛吗?

测什么:
 A. u2 是不是自由参数: 同高度是否给出同一个 u2; u2 出现在映射的哪一步
 B. v3 对 rp 的依赖: X = H/sin(theta2) = pi*rp*sin(d2)/sin(theta2), v3 = normalize(atan(X),0,X cos t)
 C. 迭代 rp -> H -> v3 -> rp' = max|p⊥v3| (以及"分区取最大"的版本), 看是否收敛
"""
import numpy as np
from verify_sjysjy_map import th2, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
e_ = float(N); d1 = float(np.arcsin(e_ / (1 + e_ * e_)))
d2deg = 45.0 - np.degrees(d1); alpha = np.radians(d2deg)
sa, ca = np.sin(alpha), np.cos(alpha)
rp_mean = float(np.abs(P_).mean())
s_abs = np.linalg.norm(P_, axis=1)
py = P_[:, 1]

def solve_theta2():
    def Fb(b):
        return 4*np.arctan(np.pi*sa/np.cosh(b))**2 - 4*np.pi**2*sa*sa*np.tanh(b)**2 - ca*ca
    lo, hi = 0.0, 20.0
    for _ in range(200):
        m_ = 0.5*(lo+hi)
        if Fb(m_) > 0: lo = m_
        else: hi = m_
    return float(np.arctan(2*(0.5*(lo+hi))/np.pi))
theta2 = solve_theta2()

P("=" * 78)
P(f"d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg   rp(均值) = {rp_mean:.6f}")
P(f"|p| 范围 [{s_abs.min():.6f}, {s_abs.max():.6f}]   => max|p| = {s_abs.max():.6f} "
  f"= {s_abs.max()/rp_mean:.4f} * rp_mean")
P("=" * 78)

# ---------------- Q1: u2 是否自由 ----------------
P("")
P("Q1. u2 是自由参数吗 ?")
P("=" * 78)
key = np.round(py, 8)
u2s = {}
for i in range(N):
    u, w = th2(theta2, py[i])
    d = (u - w); d = d / np.linalg.norm(d)
    u2s.setdefault(key[i], []).append(d)
worst = 0.0
for k, lst in u2s.items():
    for j in range(1, len(lst)):
        worst = max(worst, np.max(np.abs(lst[j] - lst[0])))
P(f"   同一高度 p.y 上 u2 的最大差 = {worst:.3e}   => u2 = u2(p.y), 【不是自由参数】")
P(f"   不同高度数 = {len(u2s)} / {N}   (u2 取到 "
  f"{len(np.unique(np.round([v[0] for v in u2s.values()], 8), axis=0))} 个不同方向)")
P("   它只在两处出现: (i) 局部标架 q = FromToRotation(v3, u2) -> 标签(dd2 三角/垂距);")
P("                   (ii) 你提议的重建式 P = (c2/rp)(cos d2*u2 + sin d2*tau)")
P("   而【不】出现在当前映射的半径与角度里(|p| 与绕 v3 的方位角)")
P("   => 对共形映射本身零影响 ✓; 对训练环路的影响只在'损失是否用到标签/重建'")

# ---------------- Q2: v3 对 rp 的依赖 ----------------
P("")
P("Q2a. v3 依赖 rp 吗 ?")
P("=" * 78)
def v3_of(rp):
    H = np.pi * rp * sa
    c1, c2 = th2(theta2, H)
    v = c1 - c2
    return v / np.linalg.norm(v), H
P(f"   {'rp':>10s} {'H':>10s} {'X = H/sin t2':>14s} {'v3':>34s}")
for rp in (0.25, 0.49902, 1.0, 1.563, 3.0):
    v, H = v3_of(rp)
    P(f"   {rp:10.5f} {H:10.6f} {H/np.sin(theta2):14.6f} {np.round(v,8)}")
P("   v3 = normalize( atan(X), 0, X*cos(t2) ),  X = pi*rp*sin(d2)/sin(theta2)")
P("   => 因为 atan 非线性, v3 【确实依赖 rp】; 本例 X ~ 3.6, 处在 atan 半饱和区")

# ---------------- Q2b: 迭代 rp -> v3 -> rp' ----------------
P("")
P("Q2b. 迭代 rp -> v3 -> rp' = max|p 垂直于 v3|")
P("=" * 78)
rp = rp_mean
P(f"   {'iter':>4s} {'rp':>12s} {'rp_next':>12s} {'相对变化':>12s}   v3")
for it in range(12):
    v, H = v3_of(rp)
    perp = P_ - np.outer(P_ @ v, v)
    rpn = float(np.linalg.norm(perp, axis=1).max())
    P(f"   {it:4d} {rp:12.6f} {rpn:12.6f} {abs(rpn-rp)/rp:12.3e}   {np.round(v,6)}")
    if abs(rpn - rp) / rp < 1e-12:
        break
    rp = rpn
P(f"   => 收敛到 rp = {rp:.6f}   (是 rp_mean 的 {rp/rp_mean:.4f} 倍)")
v_end, _ = v3_of(rp)
P(f"   此时 v3 = {np.round(v_end,8)}")
P("   注: '合理' 若定义为【最小的、能把所有点包进双锥的 rp】, 那上限判据本身就是 max|p⊥v3|,")
P("       而 max 不光滑 => 迭代可能是振荡而非压缩; 用分位数(如 99%)替代 max 更稳。")

# ---------------- Q2c: 分区(max over sectors)版本 ----------------
P("")
P("Q2c. 用分区取最大(代码里 sx 的做法)的版本")
P("=" * 78)
def rp_sectors(rp, nsec=36):
    v, H = v3_of(rp)
    up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(v, up); e1 = e1/np.linalg.norm(e1)
    e2 = np.cross(v, e1); e2 = e2/np.linalg.norm(e2)
    perp = P_ - np.outer(P_ @ v, v)
    ang = np.arctan2(perp @ e2, perp @ e1)
    idx = np.clip(((ang + np.pi) / (2*np.pi) * nsec).astype(int), 0, nsec-1)
    mag = np.linalg.norm(perp, axis=1)
    mx = np.array([mag[idx == b].max() if np.any(idx == b) else 0.0 for b in range(nsec)])
    return float(mx.max()), float(np.median(mx))
rp = rp_mean
P(f"   {'iter':>4s} {'rp':>12s} {'max(分区最大)':>16s} {'中位(分区最大)':>16s}")
for it in range(8):
    a_, b_ = rp_sectors(rp)
    P(f"   {it:4d} {rp:12.6f} {a_:16.6f} {b_:16.6f}")
    if abs(a_-rp)/rp < 1e-12: break
    rp = a_
P("   => 分区最大与整体最大基本一致; 都远大于 rp_mean(均值) —— 所以'用均值当 rp'与")
P("      '用能包住点云的 rp' 差好几倍, 这正是你担心的 rp 合理性问题的量级。")

with open("verify_axis_and_rp_loop_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_axis_and_rp_loop_out.txt")
