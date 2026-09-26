"""
verify_ring_foliation.py
------------------------
用户的模型: 双圆锥 = 一层层"圆环"叠起来; 体积比决定【切面】= 哪一个圆环;
切面可能是斜着切/横着切, 但一定切中这个点; 再由点在该环上的位置唯一定位。
问题: "怎么写成共形映射? 我不知道切面的向量。"

回答: 切面的法向不是未知量 —— 它就是体积比 q 的梯度:
        环 = q 的等值面(把半平面里的等值线绕 y 轴转一圈)
        切面法向 n = grad q / |grad q|
    而且【法向的向量本身根本不用出现】, 它只通过一个标量进入度量:
        在环坐标 (q, theta) 下,  g_qq = 1/|grad q|^2,  g_ttheta = r_y^2
        (q 与 theta 无关 => 度量自动正交, g_qtheta = 0)
    取 phi = theta, rho = rho(q)  =>  ① 自动成立
    ② E/G = g_ttheta/g_qq = r_y^2 |grad q|^2
      =>  d ln rho / dq = +- 1 / ( r_y * |grad q| )        <-- 一条 ODE
      =>  rho(q) = C * exp( +- ∫ dq / (r_y |grad q|) )
    所以只需要标量 A(q) := r_y*|grad q|, 不需要切面的向量。
    判据: A 必须只是 q 的函数(否则那个"环"不是同一条环, 展平不成立)。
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
inv_s = 1.0 / np.sin(theta2)

c1, c2_ = th2(theta2, H); v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
q = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    qq = q_from_to(v3, u2); v_ = q_rot(qq, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3v = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3v / c2v) ** 2 - 1; t2 = (c3v / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0: continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    q[i] = np.pi * cax * cax * c3v / Vc

ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)
py = P_[:, 1]
s_abs = np.linalg.norm(P_, axis=1)

P("=" * 78)
P(f"参数: d2 = {d2deg:.6f} deg  theta2 = {np.degrees(theta2):.6f} deg  "
  f"1/sin = {inv_s:.6f}")
P(f"体积比 q = vabc/Vc : [{np.nanmin(q):.4f}, {np.nanmax(q):.4f}]  中位 {np.nanmedian(q):.4f}")
P("=" * 78)

# ---- 半平面 (r_y, y) 里的梯度 (q 与 theta 无关, 所以环是等值线的旋转面)
sc = np.column_stack([ry / np.std(ry), py / np.std(py)])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
K = 16
nb = np.argsort(dm, axis=1)[:, :K]
lq = np.log(np.abs(q)); g = np.full((N, 2), np.nan)
for i in range(N):
    jj = nb[i]
    X = np.column_stack([np.ones(K), ry[jj] - ry[i], py[jj] - py[i]])
    c, *_ = np.linalg.lstsq(X, lq[jj] - lq[i], rcond=None)
    g[i] = c[1:]
gm = np.linalg.norm(g, axis=1)
# 用 dq/ds = |grad q| (q 本身, 不是 log q):  |grad q| = q * |grad ln q|
gq = np.abs(q) * gm

P("")
P("1. 切面的法向 (不需要显式知道, 但先看一下它朝哪)")
P("=" * 78)
ang_r = np.degrees(np.arctan2(g[:, 1], g[:, 0]))       # 相对 r_y 轴的倾角
P(f"   法向 = grad q / |grad q|, 在 (r_y, y) 半平面里的方向 (相对 r_y 轴):")
P(f"      中位 {np.nanmedian(ang_r):+8.3f} deg   5%/95% "
  f"[{np.percentile(ang_r[np.isfinite(ang_r)],5):+.3f}, "
  f"{np.percentile(ang_r[np.isfinite(ang_r)],95):+.3f}]")
P(f"      |倾角| 中位 {np.nanmedian(np.abs(ang_r)):.3f} deg")
P(f"   => {'切面基本是"横切"(法向沿 r_y)' if np.nanmedian(np.abs(ang_r)) < 45 else '切面偏斜较明显'}")
P(f"   注: 这个向量【不进公式】, 下面只用它的模 |grad q|。")

P("")
P("2. 共形展平需要的那个标量:  A := r_y * |grad q|")
P("=" * 78)
A = ry * gq
m = np.isfinite(A) & np.isfinite(q) & (q > 0) & (A > 0)
P(f"   A = r_y*|grad q| 范围 [{np.nanmin(A):.6f}, {np.nanmax(A):.6f}]  "
  f"中位 {np.nanmedian(A):.6f}")
P(f"   (② 的 ODE: d ln rho/dq = +-1/(r_y|grad q|) = +-1/A)")

P("")
P("=" * 78)
P("3. 判据: A 是不是只是 q 的函数 ?  (不是 -> 那些'环'不是同一条环)")
P("=" * 78)
nbin = 24
edges = np.linspace(np.log(q[m].min()), np.log(q[m].max()), nbin + 1)
idx = np.clip(np.digitize(lq[m], edges) - 1, 0, nbin - 1)
spread = []
for b in range(nbin):
    mm = idx == b
    if mm.sum() < 3: continue
    a_ = A[m][mm]
    spread.append((np.percentile(a_, 75) - np.percentile(a_, 25)) / np.median(a_))
spread = np.array(spread)
P(f"   按 log q 分 {nbin} 档, 每档内 A 的相对 IQR: 中位 {np.median(spread):.4f}  "
  f"最大 {np.max(spread):.4f}")
P(f"   => {'A 基本只依赖 q (展平可行)' if np.median(spread) < 0.15 else 'A 在同一个 q 上还在变 -> 环不唯一, 展平不成立'}")
# 全局拟合: log A ~ poly(log q)
for deg in (1, 3, 6):
    V = np.vander(lq[m], deg + 1)
    c, *_ = np.linalg.lstsq(V, np.log(A[m]), rcond=None)
    r = np.log(A[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(A[m]) - np.log(A[m]).mean()) ** 2)
    P(f"   log A ~ poly{deg}(log q):  R^2 = {R2:.6f}   残差 std = {np.std(r):.4e}")

P("")
P("=" * 78)
P("4. 于是 ② 的解:  rho(q) = C*exp(+-∫ dq/A(q))   vs  你现在用的 rho = q^(1/sin t2)")
P("=" * 78)
qs = np.exp(0.5 * (edges[1:] + edges[:-1]))
As = np.array([np.median(A[m][idx == b]) if (idx == b).sum() >= 3 else np.nan
               for b in range(nbin)])
ok = np.isfinite(As)
qq = qs[ok]; AA = As[ok]
I = np.concatenate([[0.0], np.cumsum(0.5 * (1 / AA[1:] + 1 / AA[:-1]) * np.diff(qq))])
rho2 = np.exp(-I); rho2 = rho2 / rho2.max()
P(f"   Q 范围 [{qq.min():.4f}, {qq.max():.4f}]   ∫dq/A ∈ [{I.min():.4f}, {I.max():.4f}]")
P(f"   ② 的解 rho_2(q) = exp(-∫dq/A) ∈ [{rho2.min():.4e}, {rho2.max():.4e}]")
iq = np.interp(q[m], qq, rho2)
ch = q[m] ** inv_s
mm = (iq > 0) & (ch > 0)
lc = np.log(ch[mm]); l2 = np.log(iq[mm])
P(f"   corr(log 现在的 rho, log rho_2) = {np.corrcoef(lc, l2)[0,1]:+.6f}")
V = np.column_stack([np.ones(mm.sum()), l2])
c, *_ = np.linalg.lstsq(V, lc, rcond=None)
r = lc - V @ c
P(f"   拟合 log(现在的 rho) = {c[0]:+.4f} + {c[1]:+.4f}*log rho_2   残差 std = {np.std(r):.4f}")
P(f"   => 斜率 {c[1]:+.4f};  残差 {np.std(r):.4f} => 半径要乘/除 e^{np.std(r):.2f} = "
  f"{np.exp(np.std(r)):.2f} 倍")
# 最佳单指数
V = np.vander(lq[m], 2); c, *_ = np.linalg.lstsq(V, l2, rcond=None)
P(f"   rho_2 本身对 q 的等效指数 = {c[0]:+.4f}   (你现在用的指数是 {inv_s:.4f})")

with open("verify_ring_foliation_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_ring_foliation_out.txt")
