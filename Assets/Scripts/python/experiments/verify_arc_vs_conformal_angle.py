"""
verify_arc_vs_conformal_angle.py
--------------------------------
用户给出:  v(t)/vabc = s(t)/c3 = E(t,k)/(4E(k)) = u(t), 部分体积比 = 归一化弧长 = 切向位置
           于是主张 Phi = 2*pi*u(t)

要查三件事:
  1. 圆柱模型自洽吗?  圆柱要 c3 = 2*pi*cAxis; 实测 c3/(2*pi*cAxis) = ?
  2. 弧长坐标 u(t) 是不是【椭圆的共形角】?
     椭圆的共形参数是 Joukowski 参数 t  (z = ((a+b)/2)w + ((a-b)/2)/w 全纯),
     所以共形角 ∝ t, 而不是 ∝ 弧长 u(t)。
     量一下两者差多少度。
  3. 圆环族(closing circle)下共形角必须线性(方位角);
     任何非线性 Phi(t) 都会把角度扭转 => 不共形。
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points
try:
    from scipy.special import ellipe, ellipeinc
    OK = True
except Exception:
    OK = False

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

c3s = np.full(N, np.nan); aa = np.full(N, np.nan); bb = np.full(N, np.nan)
cax = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    u2 = (u - w) / h1
    qq = q_from_to(v3, u2); v_ = q_rot(qq, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    f = dd2(np.zeros(3), C, v_)
    c3s[i] = f[0]; aa[i] = f[1]; bb[i] = f[2]
    c2v = np.linalg.norm(v_)
    t1 = (f[0] / c2v) ** 2 - 1; t2 = (f[0] / h1) ** 2 - 1
    if t1 >= 0 and t2 >= 0:
        cax[i] = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)

ok = np.isfinite(cax) & np.isfinite(c3s) & (aa > 1e-9)
P("=" * 78)
P(f"d2 = {d2deg:.6f} deg  theta2 = {np.degrees(theta2):.6f} deg   有效点 {int(ok.sum())}/{N}")
P("=" * 78)

P("")
P("1. 圆柱模型自洽性:  圆柱要求 c3 = 2*pi*cAxis")
P("=" * 78)
r_ax = c3s[ok] / (2 * np.pi * cax[ok])
r_a = c3s[ok] / (2 * np.pi * aa[ok])
P(f"   c3 / (2*pi*cAxis): 中位 {np.median(r_ax):.6f}   5%/95% "
  f"[{np.percentile(r_ax,5):.4f}, {np.percentile(r_ax,95):.4f}]")
P(f"   |比值 - 1| < 1% 的点占比 = {100*np.mean(np.abs(r_ax-1)<0.01):.2f}%")
P(f"   c3 / (2*pi*a)      : 中位 {np.median(r_a):.6f}   (a = 长半轴)")
P(f"   => {'圆柱模型自洽' if np.median(np.abs(r_ax-1))<0.01 else '❌ c3 与 2*pi*cAxis 不匹配 => 这不是一个真实圆柱, 只是拿两个不同来源的量拼出来的'}")
ecc = np.sqrt(np.maximum(0.0, 1.0 - (bb[ok]/aa[ok])**2))
P(f"   椭圆偏心率 e = sqrt(1-(b/a)^2): 中位 {np.median(ecc):.6f}  "
  f"5%/95% [{np.percentile(ecc,5):.4f}, {np.percentile(ecc,95):.4f}]")
P(f"   => {'接近圆' if np.median(ecc)<0.05 else '确实是椭圆, 不能当圆处理'}")

P("")
P("2. 弧长坐标 u(t) 与【椭圆的共形角】(Joukowski 参数 t) 差多少 ?")
P("=" * 78)
if OK:
    P(f"   {'a':>9s} {'b':>9s} {'e':>8s} {'max|u(t)-t/2pi| (度)':>22s} {'u 与 t 的最大角偏差':>20s}")
    for (a_, b_) in ((1.0, 1.0), (1.0, 0.9), (1.0, 0.7), (1.0, 0.5), (1.0, 0.2)):
        e_v = np.sqrt(1 - (b_/a_)**2)
        tt = np.linspace(1e-9, 2*np.pi - 1e-9, 20001)
        # 椭圆 z(t) = a cos t + i b sin t 的弧长: s(t) = a*(E(e) - E(pi/2 - t, e))
        s_t = a_ * (ellipe(e_v) - ellipeinc(np.pi/2 - tt, e_v))
        s_t = np.mod(s_t, 4*a_*ellipe(e_v))          # 回到 [0, c3)
        u_t = s_t / (4*a_*ellipe(e_v))
        dev = np.degrees(2*np.pi*np.max(np.abs(u_t - tt/(2*np.pi))))
        P(f"   {a_:9.4f} {b_:9.4f} {e_v:8.4f} {dev:22.4f}")
    P("   => 若 e 不小, 弧长坐标与共形角(参数 t)能差几十度 => 用 u(t) 会把角度扭转")
else:
    P("   (没有 scipy, 跳过)")

P("")
P("3. 圆环族下共形角必须线性")
P("=" * 78)
P("   回转面度量: ds^2 = drho^2 + r(rho)^2 dphi^2  (phi = 方位角, t 无关)")
P("   => 共形映射只能是 (rho, phi) -> (R(rho), +-phi + c)  (角度线性)")
P("   => 任何非线性 Phi(t)(例如弧长 u(t)) 都会让 rho=const 的环被扭成非圆, 直接破坏共形")
P("   反之若环不是圆(椭圆族), 才允许 Phi(t) 非线性 —— 但那时必须先满足【环⊥子午线】")
P("   (上一轮已实测: 中位偏 6.56 度 => 不满足)")

with open("verify_arc_vs_conformal_angle_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_arc_vs_conformal_angle_out.txt")
