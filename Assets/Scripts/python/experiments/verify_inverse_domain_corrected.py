"""
verify_inverse_domain_corrected.py
----------------------------------
回答"之前求的那个域是什么", 并用【正确的 d2】重算。

之前的设定 (不是锥域):
    域 = 绕 y 轴的旋转面, 子午线活在 (r_y, y) 半平面里, s = 弧长, r(s) = r_y
    ① phi = theta (角度照抄), rho_theta = 0
    ② E/G = r(s)^2   <=>   d ln rho / ds = +-1/r(s)
    反解:  r(s) = 1 / (d ln rho / ds)
    所以"那个域"不是随便挑的 —— 它是【唯一】能让链的 rho 充当共形展平半径的旋转面
    (差一个缩放): rho = C*exp(+-∫ds/r)。

    判断"这个域到底存不存在" <=> 反解出来的 r(s) 能不能写成【只是 s 的函数】(旋转面)
                        <=> log r_req 对 s 的单变量拟合能不能压平。

修正后的参数 (N = 200):  d2 = 44.713527 deg, theta2 = 17.975500 deg, 1/sin = 3.24033266
"""
import numpy as np
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
rp = float(np.abs(P_).mean())
e_ = float(N); d1 = float(np.arcsin(e_ / (1 + e_ * e_)))
d2deg = 45.0 - np.degrees(d1)
alpha = np.radians(d2deg)
h = rp * np.cos(alpha); R = rp * np.sin(alpha); H = np.pi * R
sa, ca = np.sin(alpha), np.cos(alpha)
def Fb(b):
    return 4 * np.arctan(np.pi * sa / np.cosh(b)) ** 2 \
        - 4 * np.pi ** 2 * sa * sa * np.tanh(b) ** 2 - ca * ca
lo, hi = 0.0, 20.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if Fb(mid) > 0: lo = mid
    else: hi = mid
theta2 = float(np.arctan(2 * (0.5 * (lo + hi)) / np.pi))
inv_s = 1.0 / np.sin(theta2)

P("=" * 78)
P(f"修正参数: d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg   "
  f"1/sin = {inv_s:.8f}")
P(f"          rp = {rp:.6f}   h = {h:.6f}   R = {R:.6f}   H = {H:.6f}")
P("=" * 78)

c1, c2_ = th2(theta2, H)
v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
ratio = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2v) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0:
        continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    ratio[i] = np.pi * cax * cax * c3 / Vc
rho = ratio ** inv_s

ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)
py = P_[:, 1]
s_abs = np.linalg.norm(P_, axis=1)

P("")
P("0. 那个域的定位 (不是锥域!)")
P("=" * 78)
P("   域 = 绕 y 轴的旋转面;  坐标 (theta, s);  s = 子午线弧长;  r(s) = r_y")
P("   ① 已按 phi = theta, rho_theta = 0 处理")
P("   ② E/G = r(s)^2  =>  d ln rho/ds = +-1/r(s)  =>  r(s) = 1/(d ln rho/ds)")
P("   => 这个域被 rho 唯一确定(差缩放): rho = C*exp(+-∫ds/r)")
P("      所以问题不是'选哪个域', 而是'反解出来的 r(s) 是不是一个合法的旋转面'")
P("      也就是: log r_req 能不能只写成 s 的函数。")

# ---- 半平面 (r_y, y) 里的局部梯度
sc = np.column_stack([ry / np.std(ry), py / np.std(py)])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
K = 16
nb = np.argsort(dm, axis=1)[:, :K]
lrho = np.log(np.abs(rho)); g = np.full((N, 2), np.nan)
for i in range(N):
    jj = nb[i]
    X = np.column_stack([np.ones(K), ry[jj] - ry[i], py[jj] - py[i]])
    c, *_ = np.linalg.lstsq(X, lrho[jj] - lrho[i], rcond=None)
    g[i] = c[1:]
gm = np.linalg.norm(g, axis=1)

P("")
P("=" * 78)
P("1. 反解 r_req = 1/|grad ln rho|")
P("=" * 78)
q_ = ry * gm
P(f"   判据量 q = r_y * |grad ln rho|  (子午线取梯度方向时要求恒为 1):")
P(f"      min {np.nanmin(q_):.4f}   中位 {np.nanmedian(q_):.4f}   max {np.nanmax(q_):.4f}"
  f"   跨度 {np.nanmax(q_)/np.nanmin(q_):.2f} 倍")
r_req = 1.0 / gm
m = np.isfinite(r_req) & np.isfinite(rho) & (rho > 0)
P(f"   r_req 范围 [{np.nanmin(r_req):.4f}, {np.nanmax(r_req):.4f}]   "
  f"数据 r_y 范围 [{ry.min():.4f}, {ry.max():.4f}]")
P(f"   r_req / r_y : 中位 {np.nanmedian((r_req/ry)[m]):.4f}   "
  f"5%/95% [{np.percentile((r_req/ry)[m],5):.4f}, {np.percentile((r_req/ry)[m],95):.4f}]")

P("")
P("=" * 78)
P("2. 这个域到底存不存在: log r_req 能不能只写成 s 的函数 ?")
P("=" * 78)
s_par = np.log(np.abs(rho))
for deg in (1, 3, 6):
    V = np.vander(s_par[m], deg + 1)
    c, *_ = np.linalg.lstsq(V, np.log(r_req[m]), rcond=None)
    r = np.log(r_req[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(r_req[m]) - np.log(r_req[m]).mean()) ** 2)
    P(f"   log r_req ~ poly{deg}(s = log rho):   R^2 = {R2:.6f}   残差 std = {np.std(r):.4e}")
    g_ = [R2]
for deg in (2, 4):
    u1 = (s_par[m] - s_par[m].mean()) / np.std(s_par[m])
    u2 = (ry[m] - ry[m].mean()) / np.std(ry[m])
    cols = [u1 ** a * u2 ** b for a in range(deg + 1) for b in range(deg + 1 - a)]
    V = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(V, np.log(r_req[m]), rcond=None)
    r = np.log(r_req[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(r_req[m]) - np.log(r_req[m]).mean()) ** 2)
    P(f"   log r_req ~ poly{deg}(s, r_y):        R^2 = {R2:.6f}   残差 std = {np.std(r):.4e}")
P("   (1D 拟合上不去 => 反解出来的不是旋转面; 必须加上 r_y 才能拟合 => 域被 ② 扭曲)")

P("")
P("=" * 78)
P("3. 另一个问法: 若坚持域是该数据的旋转面, ② 要求的 rho_2 与链的 rho 差多少 ?")
P("=" * 78)
edges = np.linspace(py.min(), py.max(), 21)
idx = np.clip(np.digitize(py, edges) - 1, 0, 19)
ys = []; rs = []
for b_ in range(20):
    mm = idx == b_
    if mm.sum() < 3:
        continue
    ys.append(0.5 * (edges[b_] + edges[b_ + 1])); rs.append(np.median(ry[mm]))
ys = np.array(ys); rs = np.array(rs)
cf = np.polyfit(ys, rs, 4); gy = np.poly1d(cf); dgy = gy.deriv()
yg = np.linspace(py.min(), py.max(), 4001); rg = gy(yg)
dsdy = np.sqrt(1.0 + dgy(yg) ** 2)
integ = dsdy / np.maximum(rg, 1e-9)
I = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(yg))])
rho2 = np.exp(-I); rho2 = rho2 / rho2.max()
P(f"   中位子午线 r_y(y) = poly4: 范围 [{rg.min():.4f}, {rg.max():.4f}], "
  f"∫ds/r_y = [{I.min():.4f}, {I.max():.4f}]")
P(f"   ② 的解 rho_2(y) = exp(-∫ds/r_y) ∈ [{rho2.min():.4e}, {rho2.max():.4e}]")
i2 = np.interp(py, yg, rho2)
mm = np.isfinite(rho) & np.isfinite(i2) & (rho > 0) & (i2 > 0)
lc = np.log(rho[mm]); l2 = np.log(i2[mm])
P(f"   corr(log rho_链, log rho_2) = {np.corrcoef(lc, l2)[0,1]:+.6f}")
V = np.column_stack([np.ones(mm.sum()), l2])
c, *_ = np.linalg.lstsq(V, lc, rcond=None)
r = lc - V @ c
P(f"   拟合 log rho_链 = {c[0]:+.4f} + {c[1]:+.4f}*log rho_2   残差 std = {np.std(r):.4f}")
P(f"   => 斜率 {c[1]:+.4f} (= 链的 rho 是 rho_2 的几次幂), 残差 {np.std(r):.4f} "
  f"= 半径要乘/除 e^{np.std(r):.2f} = {np.exp(np.std(r)):.2f} 倍")

with open("verify_inverse_domain_corrected_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_inverse_domain_corrected_out.txt")
