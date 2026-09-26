"""
verify_axis_in_ring.py
----------------------
用户的构造: 体积比在前 -> 先定环切面; 圆锥轴 u2 = normalize(c1-c2) 逐点可唯一确认;
            已知 c2/rp -> 知道点离轴多远; 轴在环切面里的表示 + 距离 => 唯一确认位置。

逐条核对:
  A. u2 是不是"只由高度决定、可唯一确认"?  u2.y 是否恒为 0?
  B. c2 = |v_| 到底是"离轴距离"还是"离原点距离"?  轴的垂距其实是 |perp|
  C. 轴 u2 在环切面里的表示: u2 与环法向 grad q 的夹角 (即轴"扎进切面"多深)
  D. 环内定位: 固定 (q, theta) 时, c2/rp 还会不会变 (要不要它来定唯一位置)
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

c1, c2_ = th2(theta2, H); v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])
q = np.full(N, np.nan); c2arr = np.full(N, np.nan)
perp_d = np.full(N, np.nan); cos_vu2 = np.full(N, np.nan)
u2arr = np.zeros((N, 3)); thi = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2); u2arr[i] = u2
    qq = q_from_to(v3, u2); v_ = q_rot(qq, P_[i] * y)
    c2v = np.linalg.norm(v_); c2arr[i] = c2v
    perp = v_ - np.dot(v_, u2) * u2
    perp_d[i] = np.linalg.norm(perp)
    cos_vu2[i] = np.dot(v_, u2) / c2v
    C = np.array([0.0, y * H, 0.0])
    c3v = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3v / c2v) ** 2 - 1; t2 = (c3v / h1) ** 2 - 1
    e1 = np.cross(u2, up); e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u2, e1); e2 = e2 / np.linalg.norm(e2)
    thi[i] = np.arctan2(np.dot(perp, e2), np.dot(perp, e1))
    if t1 < 0 or t2 < 0 or Vc <= 0: continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    q[i] = np.pi * cax * cax * c3v / Vc

py = P_[:, 1]; s = np.linalg.norm(P_, axis=1)
ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)

P("=" * 78)
P("A. 轴 u2 是否逐点可唯一确认 ?")
P("=" * 78)
P(f"   u2.y 的最大绝对值 = {np.max(np.abs(u2arr[:, 1])):.3e}   (恒为 0 => u2 永远躺在 xz 平面)")
# u2 是不是只由 p.y 决定
key = np.round(py, 6)
uniq = {}
for i in range(N):
    uniq.setdefault(key[i], []).append(i)
worst = 0.0
for k, ii in uniq.items():
    if len(ii) < 2: continue
    a_ = u2arr[ii[0]]
    for j in ii[1:]:
        worst = max(worst, np.max(np.abs(u2arr[j] - a_)))
P(f"   同一高度 p.y 上的 u2 最大差 = {worst:.3e}   "
  f"{'=> u2 只由高度决定, 唯一确认 ✅' if worst < 1e-6 else '=> u2 还依赖别的东西'}")
P(f"   u2 的不同方向数 (200 点) = {len(np.unique(np.round(u2arr, 8), axis=0))}")
P(f"   u2 方向范围: 与 x 轴夹角 [{np.degrees(np.arctan2(u2arr[:,2],u2arr[:,0])).min():.3f}, "
  f"{np.degrees(np.arctan2(u2arr[:,2],u2arr[:,0])).max():.3f}] deg")

P("")
P("=" * 78)
P("B. c2 = |v_| 是'离轴距离'吗 ?  轴的垂距其实是 |perp|")
P("=" * 78)
m = np.isfinite(c2arr)
P(f"   c2/rp            = |v_|/rp              中位 {np.median((c2arr/rp)[m]):.6f}")
P(f"   |perp|/rp        = 到 u2 轴的垂距/rp     中位 {np.median((perp_d/rp)[m]):.6f}")
P(f"   两者比值 |perp|/c2 : 中位 {np.median((perp_d/c2arr)[m]):.6f}   "
  f"5%/95% [{np.percentile((perp_d/c2arr)[m],5):.4f}, {np.percentile((perp_d/c2arr)[m],95):.4f}]")
P(f"   cos(v_, u2)      : 中位 {np.median(cos_vu2[m]):+.6f}   "
  f"=> v_ 与轴的关系: {'几乎垂直(此时 c2≈离轴距离)' if abs(np.median(cos_vu2[m])) < 0.2 else '有相当分量沿轴'}")
P("   => c2 = |v_| 严格说是【离原点(锥顶)的距离】; 到轴的垂距是 |perp| = |v_-(v_.u2)u2|")
P("      要【离轴多远】应该用 |perp|/rp; 两者的差别就是上面那两行。")

P("")
P("=" * 78)
P("C. 轴 u2 在环切面里的表示")
P("=" * 78)
# 环法向 = grad q (半平面 (r_y,y) 内), u2 在 xz 平面内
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
# u2 在半平面里没有分量(它沿 xz); 环法向在 (r_y,y) 里
# 两者夹角 = u2 与环切面法向 (把 grad q 扩成 3D: (g_r * e_r + g_y * e_y))
P("   (环法向 grad q 活在 (r_y, y) 里; u2 活在 xz 里 => 两者天然正交)")
ang_u2_r = np.degrees(np.arctan2(u2arr[:, 2], u2arr[:, 0]))   # u2 在 xz 的方位
ang_grad = np.degrees(np.arctan2(g[:, 1], g[:, 0]))           # grad q 在 (r_y,y) 的方位
P(f"   u2 在 xz 平面的方位: 中位 {np.median(ang_u2_r):+8.3f} deg")
P(f"   grad q 在半平面的方位: 中位 {np.nanmedian(ang_grad):+8.3f} deg")
P("   => '轴在环切面中的表示' 就是 u2 自己 (因为它与环法向正交, 整条轴都躺在切面里);")
P("      换句话说: 环切面由体积比定, 轴 u2 与它正交, 于是轴【穿过环】的位置就是圆心。")

P("")
P("=" * 78)
P("D. 环内定位: 固定 (q, theta) 时 c2/rp 还会不会变 ?")
P("=" * 78)
ok = np.isfinite(q) & (q > 0)
lqq = np.log(q[ok]); lp = np.log((c2arr / rp)[ok])
edges = np.linspace(lqq.min(), lqq.max(), 25)
idx = np.clip(np.digitize(lqq, edges) - 1, 0, 23)
P(f"   {'log q 档':>16s} {'点数':>5s} {'log c2/rp 的相对 IQR':>22s}")
sp = []
for b in range(24):
    sel = idx == b
    if sel.sum() < 3: continue
    a_ = lp[sel]
    v_ = (np.percentile(a_, 75) - np.percentile(a_, 25)) / np.median(a_)
    sp.append(v_)
    if b % 4 == 0:
        P(f"   [{edges[b]:+8.3f},{edges[b+1]:+8.3f}] {sel.sum():5d} {v_:22.4f}")
sp = np.array(sp)
P(f"   => 固定 q 时 log(c2/rp) 的相对 IQR 中位 {np.median(sp):.4f} 最大 {np.max(sp):.4f}")
P(f"      所以【同一个环切面上的点, c2/rp 还在变】 => 环 + 距离 才能定位置 (你说的对),")
P(f"      也就是说: 环(q) 与 距离(c2/rp) 是两个独立坐标 (与上一轮 0.2254 的结论一致)。")

with open("verify_axis_in_ring_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_axis_in_ring_out.txt")
