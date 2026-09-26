"""
verify_orthogonality_gate.py
----------------------------
用户的主张: 用 (rho = c2/rp, tau = 椭圆积分给出的切向相位 Phi) 还原锥面 3D 点, 满足共形。
其中 §3 的论证 = 可展曲面的【等距展开】:  ds^2 = drho^2 + rho^2 sin^2(t2) dphi^2,
    取 dPhi = sin(t2) dphi  =>  ds^2 = drho^2 + rho^2 dPhi^2  (平面极坐标度规) => 等距 => 共形 ✓

这一步是对的。但要把"径向量 + 椭圆积分角度"做成共形映射, 有一个【几何前提】必须先查:

    共形要求 (rho, Phi) 网格在曲面上【正交】, 即环与子午线处处垂直。
    • 环是圆锥自己的圆(⊥母线) => 正交 ✓
    • 环是【斜切出来的椭圆】    => 一般不垂直 ✗  => 无论 Phi 怎么算都不共形

本脚本在锥面上直接量: 体积比 q 的等值线(环) 与母线(子午线) 的夹角。
    grad q 与母线方向的夹角 = theta_g
       theta_g = 0 度  => 环 ⊥ 母线 (正交, 共形可行)
       theta_g != 0    => 有交叉项 g_rt, 任何 t 重参数化都消不掉 => 不共形
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_); rp = float(np.abs(P_).mean())
e_ = float(N); d1 = float(np.arcsin(e_ / (1 + e_ * e_)))
d2deg = 45.0 - np.degrees(d1); alpha = np.radians(d2deg)
h = rp * np.cos(alpha); R = rp * np.sin(alpha); H = np.pi * R
sa, ca = np.sin(alpha), np.cos(alpha)
def Fb(b):
    return 4 * np.arctan(np.pi * sa / np.cosh(b)) ** 2 \
        - 4 * np.pi ** 2 * sa * sa * np.tanh(b) ** 2 - ca * ca
lo, hi = 0.0, 20.0
for _ in range(200):
    m_ = 0.5 * (lo + hi)
    if Fb(m_) > 0: lo = m_
    else: hi = m_
theta2 = float(np.arctan(2 * (0.5 * (lo + hi)) / np.pi))
c1, c2p = th2(theta2, H)
v3 = (c1 - c2p) / np.linalg.norm(c1 - c2p)
up = np.array([0.0, 1.0, 0.0])
ax1 = np.cross(v3, up); ax1 = ax1 / np.linalg.norm(ax1)
ax2 = np.cross(v3, ax1); ax2 = ax2 / np.linalg.norm(ax2)

def chain_q(p):
    u, w = th2(theta2, p[1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    qq = q_from_to(v3, u2); v_ = q_rot(qq, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2v) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 1e-12:
        return np.nan
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    return np.pi * cax * cax * c3 / Vc

P("=" * 78)
P(f"d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg   "
  f"|p|/rp 范围 (数据) [{np.min(np.linalg.norm(P_,axis=1))/rp:.4f}, "
  f"{np.max(np.linalg.norm(P_,axis=1))/rp:.4f}]")
P("=" * 78)

# 锥面网格 (s, t): 点 = s*sin(t2)*(cos t ax1 + sin t ax2) + s*cos(t2)*v3
smax = float(np.max(np.linalg.norm(P_, axis=1)))
S = np.linspace(0.20 * smax, smax, 161)
T = np.linspace(0.0, 2 * np.pi, 241)
Q = np.full((len(S), len(T)), np.nan)
for i, ss in enumerate(S):
    for j, tt in enumerate(T):
        p = ss * sa * (np.cos(tt) * ax1 + np.sin(tt) * ax2) + ss * ca * v3
        Q[i, j] = chain_q(p)
bad = int(np.sum(~np.isfinite(Q)))
ds = S[1] - S[0]; dt = T[1] - T[0]
# 曲面上正交标架: e_s = d/ds, e_t = (1/(s sin t2)) d/dt
qs_ = np.gradient(np.log(np.abs(Q)), ds, axis=0)
qt_ = (np.roll(np.log(np.abs(Q)), -1, axis=1) - np.roll(np.log(np.abs(Q)), 1, axis=1)) / (2 * dt)
ii = slice(2, -2); jj = slice(2, -2)
g_s = qs_[ii, jj]
g_t = qt_[ii, jj] / (S[ii][:, None] * sa)        # 换成正交标架分量
ang = np.degrees(np.abs(np.arctan2(np.abs(g_t), np.abs(g_s))))   # grad q 与母线方向的夹角
ok = np.isfinite(ang)
P(f"网格 {len(S)}x{len(T)}, 链失效 {bad} 点")
P(f"")
P("grad q (环法向) 与【母线方向】的夹角 theta_g :")
P(f"   中位 {np.median(ang[ok]):.4f} deg   5%/95% "
  f"[{np.percentile(ang[ok],5):.4f}, {np.percentile(ang[ok],95):.4f}]")
P(f"   |theta_g| < 1 度的点占比 = {100*np.mean(ang[ok]<1):.2f}%")
# 交叉项: 环切向与母线切向的夹角余弦 = -sin(theta_g)
P(f"   环切向·母线切向 = -sin(theta_g): 中位 {-np.median(np.sin(np.radians(ang[ok]))):+.4f}")
P("")
P("判定:")
if np.median(ang[ok]) < 1.0:
    P("   环与母线处处垂直 => (rho, Phi) 网格正交 => 等距/共形展开可行 ✅")
else:
    P(f"   环与母线【不垂直】(中位偏 {np.median(ang[ok]):.2f} 度) => 度量有交叉项 g_rt != 0")
    P("   => 任何角度重参数化 Phi(t) 都消不掉它 => 这个 (rho, Phi) 映射不共形 ✗")
    P("   => 想让椭圆积分那条路共形, 必须换【环族】: 用与母线正交的环(圆锥自己的圆),")
    P("      或者换域(环族与子午线正交的那个面)。")

with open("verify_orthogonality_gate_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_orthogonality_gate_out.txt")
