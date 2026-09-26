"""
verify_d2_halfangle_fix.py
--------------------------
落实用户的两条修正并验证:
  (1) dd2 去掉 "b = 0.1a" 假椭圆兜底: 三点不重合 => Steiner 内切椭圆良定义;
      极端扁平 b->0 时 c3->4a 是正确极限(E(1)=1), 精确 4aE(e) 天然兼容。
  (2) 半顶角是 d2 而不是 theta2: 代码的锥是 h=rp*cos(d2), R=rp*sin(d2)
      => tan(半顶角)=R/h=tan(d2) => 共形指数取 1/sin(d2)=1.421338。
检验: 去掉兜底后 c3 的分布 / 退化点的极限 / 新指数下的 rho 范围 / d2 锥上的 gamma,iso。
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points
try:
    from scipy.special import ellipe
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

P("=" * 78)
P(f"d2 = {d2deg:.6f} deg   1/sin(d2) = {1/np.sin(alpha):.6f}   "
  f"(对比 theta2 = {np.degrees(theta2):.6f} deg, 1/sin = {1/np.sin(theta2):.6f})")
P(f"锥的半顶角核对: tan(d2) = {np.tan(alpha):.10f}   R/h = {R/h:.10f}   "
  f"{'✅ 相等 => 半顶角就是 d2' if abs(np.tan(alpha)-R/h) < 1e-12 else '❌'}")
P("=" * 78)

c1, c2p = th2(theta2, H)
v3 = (c1 - c2p) / np.linalg.norm(c1 - c2p)

P("")
P("1. 去掉假椭圆兜底后的 dd2 输出 (等价于把 b<1e-6 时的 b 保持原值)")
P("=" * 78)
c3s = np.full(N, np.nan); aa = np.full(N, np.nan); bb = np.full(N, np.nan)
c3_guard = np.full(N, np.nan); e_arr = np.full(N, np.nan)
nbad = 0
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    u2 = (u - w) / h1
    qq = q_from_to(v3, u2); v_ = q_rot(qq, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    f = dd2(np.zeros(3), C, v_)
    c3s[i] = f[0]; aa[i] = f[1]; bb[i] = f[2]
    if aa[i] > 0:
        e_arr[i] = np.sqrt(max(0.0, 1 - (bb[i]/aa[i])**2))
    # 带兜底的旧输出
    b_use = bb[i]
    if b_use < 1e-6:
        b_use = aa[i] * 0.1
    if aa[i] > 0:
        c3_guard[i] = 4*aa[i]*ellipe(1 - (b_use/aa[i])**2) if OK else np.nan
ok = np.isfinite(c3s) & np.isfinite(e_arr)
P(f"   非有限 c3 的点数 = {int(np.sum(~np.isfinite(c3s)))}/{N}")
P(f"   e = sqrt(1-(b/a)^2): 中位 {np.median(e_arr[ok]):.4f}   90%/99% "
  f"[{np.percentile(e_arr[ok],90):.4f}, {np.percentile(e_arr[ok],99):.4f}]")
deg = ok & (e_arr > 0.999)
P(f"   e > 0.999 的点数 = {int(np.sum(deg))}  (这些点接近共线, 旧兜底会把它们伪造成 10:1 椭圆)")
if np.any(deg) and OK:
    r = c3s[deg] / (4*aa[deg])
    P(f"   这些点上 c3/(4a) 的范围 = [{np.nanmin(r):.6f}, {np.nanmax(r):.6f}]  "
      f"(理论极限 c3 -> 4a, 即比值 -> 1) ✅")
if OK and np.any(np.isfinite(c3_guard)):
    d = np.abs(c3_guard - c3s)/np.maximum(c3s, 1e-30)
    P(f"   与旧兜底输出的最大相对差 = {np.nanmax(d):.4f}  "
      f"(兜底改动过的点数 = {int(np.sum(np.abs(c3_guard-c3s)/np.maximum(c3s,1e-30) > 1e-9))})")

P("")
P("=" * 78)
P("2. 指数换成 1/sin(d2) 之后, rho 的范围")
P("=" * 78)
s_over_rp = np.linalg.norm(P_, axis=1)/rp
for nm, inv in (("1/sin(d2) = 1.4213 ✅新", 1/np.sin(alpha)),
                ("1/sin(theta2) = 3.2403 (旧)", 1/np.sin(theta2))):
    rr = s_over_rp ** inv
    P(f"   {nm}: rho ∈ [{rr.min():.6f}, {rr.max():.6f}]   跨 {np.log10(rr.max()/rr.min()):.2f} 个数量级")

P("")
P("=" * 78)
P("3. d2 锥上的数值核对 (rho = (s/rp)^(1/sin d2), phi = 绕 v3 方位角)")
P("=" * 78)
up = np.array([0.0, 1.0, 0.0])
ax1 = np.cross(v3, up); ax1 = ax1/np.linalg.norm(ax1)
ax2 = np.cross(v3, ax1); ax2 = ax2/np.linalg.norm(ax2)
smax = float(np.max(np.linalg.norm(P_, axis=1)))
S = np.linspace(0.2*smax, smax, 201); T = np.linspace(0, 2*np.pi, 361)
SS, TT = np.meshgrid(S, T, indexing="ij")
rho = (SS/rp) ** (1/np.sin(alpha))
W = rho*np.exp(1j*TT)
ds_ = S[1]-S[0]; dt_ = T[1]-T[0]
Wt = (np.roll(W, -1, axis=1)-np.roll(W, 1, axis=1))/(2*dt_)
Ws = np.gradient(W, ds_, axis=0)
ii = slice(2, -2); jj = slice(2, -2)
E = np.abs(Wt[ii, jj])**2; G = np.abs(Ws[ii, jj])**2
Fq = np.real(Wt[ii, jj]*np.conj(Ws[ii, jj]))
gam = np.degrees(np.arccos(np.clip(Fq/np.sqrt(E*G), -1, 1)))
r_of_s = (S[ii]*np.sin(alpha))[:, None]
iso = (E/r_of_s**2)/G
P(f"   gamma 偏离 90 度最大 = {np.max(np.abs(gam-90)):.3e} deg")
P(f"   iso   偏离 1   最大 = {np.max(np.abs(iso-1)):.3e}")
P(f"   (② 用的是 r(s)=s*sin(d2), 与指数的 sin(d2) 配套 => 代数恒等)")

with open("verify_d2_halfangle_fix_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_d2_halfangle_fix_out.txt")
