"""
verify_cond12_corrected_d2.py
-----------------------------
用【正确的 d2】重做 ① ② 的验证, 半径只用体积比 (vabc/Vc), 不用母线比。

正确参数 (N = 200):
    e = N (= a1 = 1, 见 sjy11.jh(1));  d1 = asin(e/(1+e^2));  d2 = 45 - d1 = 44.713527 deg
    theta2 = |Phase(复根)| = atan(2b/pi) = 17.975500 deg   (b 由实方程解出)
    h = rp cos(d2),  R = rp sin(d2),  H = pi R
    rho = (vabc/Vc)^(1/sin theta2)      <-- 体积比当底数, 指数用 Option B
然后:
    ① 判据: rho 必须与方位角无关 (rho_theta = 0 / 像平面两方向正交 gamma = 90 deg)
    ② 判据: E/G = r(s)^2, 锥域下 <=> rho 是 |p| 的纯幂且指数 = 1/sin(theta2)
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, find_solutions, eq, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
rp = float(np.abs(P_).mean())

# ---------- 正确 d2 ----------
e_ = float(N); d1 = float(np.arcsin(e_ / (1 + e_ * e_)))
d2deg = 45.0 - np.degrees(d1)
alpha = np.radians(d2deg)
h = rp * np.cos(alpha); R = rp * np.sin(alpha); H = np.pi * R

# ---------- theta2 (闭式: 解 b, 再取相位) ----------
sa, ca = np.sin(alpha), np.cos(alpha)
def Fb(b):
    return 4 * np.arctan(np.pi * sa / np.cosh(b)) ** 2 \
        - 4 * np.pi ** 2 * sa * sa * np.tanh(b) ** 2 - ca * ca
if Fb(0.0) <= 0:
    b = 0.0
else:
    lo, hi = 0.0, 20.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if Fb(mid) > 0: lo = mid
        else: hi = mid
    b = 0.5 * (lo + hi)
theta2 = float(np.arctan(2 * b / np.pi))
inv_s = 1.0 / np.sin(theta2)

P("=" * 78)
P(f"N = {N}   a1 = 1 (唯一调用 sjy11.jh(1))")
P(f"d2 = {d2deg:.6f} deg   (= 45 - asin(N/(1+N^2)))   d1 = {np.degrees(d1):.6f} deg")
P(f"b = {b:.10f}   theta2 = {np.degrees(theta2):.6f} deg = {theta2:.10f} rad")
P(f"1/sin(theta2) = {inv_s:.8f}")
P(f"rp = {rp:.6f}   h = {h:.6f}   R = {R:.6f}   H = {H:.6f}")
P(f"(旧版用错 d2 = 63.8793: h = 0.219700, R = 0.448054, H = 1.407604  ✗)")
P("=" * 78)

# ---------- 逐点链 (与 C# 相同, 半径只用体积比) ----------
c1, c2_ = th2(theta2, H)
v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])
e1v = np.cross(v3, up); e1v = e1v / np.linalg.norm(e1v)
e2v = np.cross(v3, e1v); e2v = e2v / np.linalg.norm(e2v)

h1a = np.full(N, np.nan); ya = np.full(N, np.nan); Vca = np.full(N, np.nan)
ratio = np.full(N, np.nan); th_i = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2)
    v_ = q_rot(q, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2v) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    h1a[i] = h1; ya[i] = y; Vca[i] = Vc
    perp = P_[i] - np.dot(P_[i], v3) * v3
    th_i[i] = np.arctan2(np.dot(perp, e2v), np.dot(perp, e1v))
    if t1 < 0 or t2 < 0 or Vc <= 0:
        continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    ratio[i] = np.pi * cax * cax * c3 / Vc

rho = ratio ** inv_s
s = np.linalg.norm(P_, axis=1)
P("")
P("0. 体积比与半径")
P("=" * 78)
P(f"   y = h1/h 范围 [{np.nanmin(ya):.4f}, {np.nanmax(ya):.4f}]")
P(f"   ratio = vabc/Vc : [{np.nanmin(ratio):.4f}, {np.nanmax(ratio):.4f}]  "
  f"中位 {np.nanmedian(ratio):.4f}   有效 {int(np.isfinite(ratio).sum())}/{N}")
P(f"   rho = ratio^(1/sin t2) = ratio^{inv_s:.4f} : "
  f"[{np.nanmin(rho):.4e}, {np.nanmax(rho):.4e}]")

P("")
P("=" * 78)
P("① 判据: rho 与方位角无关 ?   (在 (|p|, p.y) 不变的纤维上)")
P("=" * 78)
sc = np.column_stack([s / np.std(s), P_[:, 1] / np.std(P_[:, 1])])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
K = 12
nb = np.argsort(dm, axis=1)[:, :K]
lr = np.log(np.abs(rho)); bs = []
for i in range(N):
    jj = nb[i]
    X = np.column_stack([np.ones(K), np.log(s[jj]) - np.log(s[i]),
                         P_[jj, 1] - P_[i, 1],
                         (th_i[jj] - th_i[i] + np.pi) % (2 * np.pi) - np.pi])
    c, *_ = np.linalg.lstsq(X, lr[jj] - lr[i], rcond=None)
    bs.append(c[3])
bs = np.array(bs)
P(f"   dlog rho/dtheta (12 邻居, 扣掉 dlog|p| 与 dp.y): 中位 {np.nanmedian(bs):+.3e}  "
  f"mean|.| {np.nanmean(np.abs(bs)):.3e}")
# 整圈检验: 绕 y 轴转 (只动方位角)
i0 = int(np.argmax(s)); p0 = P_[i0].copy()
def rot_y(p, psi):
    cc, ss = np.cos(psi), np.sin(psi)
    Rm = np.array([[cc, 0, ss], [0, 1.0, 0], [-ss, 0, cc]])
    return Rm @ p
def chain_ratio(p):
    u, w = th2(theta2, p[1]); h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2v) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0: return np.nan
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    return np.pi * cax * cax * c3 / Vc
vals = np.array([chain_ratio(rot_y(p0, psi)) for psi in np.linspace(0, 2 * np.pi, 721)])
P(f"   绕 y 轴转一整圈: ratio 相对极差 = {(np.nanmax(vals)-np.nanmin(vals))/np.nanmedian(vals):.3e}"
  f"   {'✅ rho 在方位角纤维上恒定 => ① 成立' if (np.nanmax(vals)-np.nanmin(vals))/np.nanmedian(vals) < 1e-9 else '❌'}")
# 绕 v3 轴转一圈 (真正的锥面方位角)
def rot_ax(p, ax, psi):
    ax = ax / np.linalg.norm(ax)
    Kk = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return (np.eye(3) + np.sin(psi) * Kk + (1 - np.cos(psi)) * (Kk @ Kk)) @ p
vals2 = np.array([chain_ratio(rot_ax(p0, v3, psi)) for psi in np.linspace(0, 2 * np.pi, 721)])
P(f"   绕 v3 轴转一整圈: ratio 相对极差 = "
  f"{(np.nanmax(vals2)-np.nanmin(vals2))/np.nanmedian(vals2):.3e}"
  f"   {'❌ rho 沿锥面方位角变化 => 锥域下 ① 破' if (np.nanmax(vals2)-np.nanmin(vals2))/np.nanmedian(vals2) > 1e-6 else ''}")

P("")
P("=" * 78)
P("② 判据: 锥域下 E/G = r(s)^2  <=>  rho = C*|p|^(1/sin theta2)  (纯幂)")
P("=" * 78)
m = np.isfinite(rho) & (rho > 0)
ls = np.log(s[m]); lrr = np.log(rho[m])
V1 = np.vander(ls, 2); c1f, *_ = np.linalg.lstsq(V1, lrr, rcond=None)
r1 = lrr - V1 @ c1f
R1 = 1 - np.sum(r1 ** 2) / np.sum((lrr - lrr.mean()) ** 2)
V6 = np.vander(ls, 7); c6f, *_ = np.linalg.lstsq(V6, lrr, rcond=None)
r6 = lrr - V6 @ c6f
R6 = 1 - np.sum(r6 ** 2) / np.sum((lrr - lrr.mean()) ** 2)
P(f"   log rho ~ poly1(log|p|): 斜率 {c1f[0]:.6f}   R^2 = {R1:.6f}   "
  f"残差 std = {np.std(r1):.4e}")
P(f"   log rho ~ poly6(log|p|):                     R^2 = {R6:.6f}   "
  f"残差 std = {np.std(r6):.4e}")
P(f"   ② 要求: 斜率 = 1/sin(theta2) = {inv_s:.6f}  且 R^2 = 1")
P(f"   => 斜率差 {c1f[0]-inv_s:+.6f} ({(c1f[0]/inv_s-1)*100:+.3f}%); "
  f"线性度差 {1-R1:.6f}; 幂律残差 std {np.std(r1):.4f}")
P(f"   等价说法: rho/(C|p|^({inv_s:.4f})) 的散布 = "
  f"{np.std(r1):.4f} (log 尺度) => 半径要乘/除 e^{np.std(r1):.2f} = "
  f"{np.exp(np.std(r1)):.3f} 倍才能压平")

P("")
P("=" * 78)
P("③ 锥域网格上的直接度量 (gamma 与 iso, 用修正后的参数)")
P("=" * 78)
smax = float(np.max(s))
S = np.linspace(0.15 * smax, smax, 61)
T = np.linspace(0.0, 2 * np.pi, 121)
half = theta2                      # 域的"半顶角"取 theta2 (th2 的那个角)
sh_, ch_ = np.sin(half), np.cos(half)
def cone_pt(ss, tt):
    return ss * sh_ * (np.cos(tt) * e1v + np.sin(tt) * e2v) + ss * ch_ * v3
RR = np.full((len(S), len(T)), np.nan)
for i, ss in enumerate(S):
    for j, tt in enumerate(T):
        RR[i, j] = chain_ratio(cone_pt(ss, tt))
bad = int(np.sum(~np.isfinite(RR)))
RHO = RR ** inv_s
W = RHO * np.exp(1j * np.tile(T[None, :], (len(S), 1)))
ds = S[1] - S[0]; dt = T[1] - T[0]
Wt = (np.roll(W, -1, axis=1) - np.roll(W, 1, axis=1)) / (2 * dt)
Ws = np.gradient(W, ds, axis=0)
ii = slice(2, -2); jj = slice(2, -2)
Wt_ = Wt[ii, jj]; Ws_ = Ws[ii, jj]
E = np.abs(Wt_) ** 2; G = np.abs(Ws_) ** 2; Fq = np.real(Wt_ * np.conj(Ws_))
gam = np.degrees(np.arccos(np.clip(Fq / np.maximum(np.sqrt(E * G), 1e-300), -1, 1)))
r_of_s = S[ii][:, None] * sh_
iso = (E / r_of_s ** 2) / np.maximum(G, 1e-300)
ok = np.isfinite(gam) & np.isfinite(iso)
gr = gam[ok]; isv = iso[ok]
P(f"   网格 {len(S)}x{len(T)}, 链失效 {bad} 点, 域半顶角 = {np.degrees(half):.6f} deg")
P(f"   gamma (像平面夹角, 要 90): 中位 {np.median(gr):8.4f}   "
  f"5%/95% [{np.percentile(gr,5):.3f}, {np.percentile(gr,95):.3f}]")
P(f"   iso   (E/r^2/G, 要 1):    中位 {np.median(isv):12.6f}   "
  f"5%/95% [{np.percentile(isv,5):.4e}, {np.percentile(isv,95):.4e}]")
P(f"   => ① 偏离: gamma 与 90 度的偏差 中位 {np.median(np.abs(gr-90)):.4f} deg, "
  f"95% 分位 {np.percentile(np.abs(gr-90),95):.3f} deg")
P(f"   => ② 偏离: |log iso| 中位 {np.median(np.abs(np.log(isv))):.4f} "
  f"(= {np.exp(np.median(np.abs(np.log(isv)))):.3f} 倍), 95% {np.percentile(np.abs(np.log(isv)),95):.3f}")

with open("verify_cond12_corrected_d2_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_cond12_corrected_d2_out.txt")
