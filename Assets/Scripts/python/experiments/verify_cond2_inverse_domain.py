"""
verify_cond2_inverse_domain.py
------------------------------
反解 ② :  d ln rho / ds = 1/r(s)   =>   r(s) = 1 / (d ln rho / ds)

约定(上一轮说好的): 域 = 绕 y 的旋转面, 子午线在半平面 (r_y, y) 里, s = 弧长, r(s) = r_y。

两种做法:
  (A) 子午线取 rho 的【梯度方向】(最自然)
      => d ln rho/ds = |grad ln rho|, ② 要求 |grad ln rho| = 1/r_y
      => 判据量 q := r_y * |grad ln rho| 必须恒等于 1
  (B) 子午线取【真正满足 ② 的方向】(与梯度成 arccos(1/q) 角)
      => ② 按构造成立, 但域半径被反解成 r_req = 1/|grad ln rho|
      => 关键问题: r_req 能不能只写成 s 的函数? (能 => 域真的是一个旋转面)
         用 s = ln rho 当参数检验 (沿梯度流, ds = d ln rho / 1 ... 见下)
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
rp = float(np.abs(P_).mean())
al = np.radians(d2)
h = rp * np.cos(al); R = rp * np.sin(al); H = np.pi * R
th = np.radians(30.0)
a1, b1 = th2(th, H); v3 = a1 - b1; v3 = v3 / np.linalg.norm(v3)

ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)
py = P_[:, 1]
s_abs = np.linalg.norm(P_, axis=1)

ratio = np.full(N, np.nan)
for i in range(N):
    a, b = th2(th, P_[i][1]); h1 = np.linalg.norm(a - b); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (a - b); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y); C = np.array([0.0, y * H, 0.0])
    c2 = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    if t1 < 0 or t2 < 0:
        continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    ratio[i] = np.pi * cax * cax * c3 / Vc

# ---- 半平面 (r_y, y) 里的局部梯度 (kNN 线性回归)
sc = np.column_stack([ry / np.std(ry), py / np.std(py)])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
K = 16
nb = np.argsort(dm, axis=1)[:, :K]

def grad_log(f):
    lf = np.log(f); g = np.full((N, 2), np.nan)
    for i in range(N):
        jj = nb[i]
        X = np.column_stack([np.ones(K), ry[jj] - ry[i], py[jj] - py[i]])
        c, *_ = np.linalg.lstsq(X, lf[jj] - lf[i], rcond=None)
        g[i] = c[1:]
    return g

P("=" * 78)
P("0. 反解公式")
P("=" * 78)
P("   ②: d ln rho/ds = 1/r(s)   =>   r(s) = 1 / (d ln rho/ds)")
P("   (s = 子午线弧长, r(s) = 该处离轴半径 r_y)")

P("")
P("=" * 78)
P("(A) 子午线 = rho 的梯度方向 => 判据量 q := r_y * |grad ln rho| 必须恒为 1")
P("=" * 78)
P(f"   {'rho 的指数 k':>14s} {'q min':>10s} {'q 中位':>10s} {'q max':>10s} "
  f"{'q>=1 点数':>12s} {'跨度 max/min':>14s}")
for k in (1.0, 2.0, 3.0, 9.14):
    f = ratio ** k
    if not np.all(np.isfinite(f)):
        continue
    g = grad_log(f)
    gm = np.linalg.norm(g, axis=1)
    qv = ry * gm
    P(f"   {k:14.4f} {np.nanmin(qv):10.4f} {np.nanmedian(qv):10.4f} {np.nanmax(qv):10.4f} "
      f"{int(np.sum(qv >= 1)):>7d}/{N}   {np.nanmax(qv)/np.nanmin(qv):14.2f}")
P("   => q 的跨度 ~25 倍, 没有任何 k 能让 q 恒等于 1 (k 只能整体缩放 q)")
P("      所以 '梯度方向当子午线' 这条最自然的取法下, ② 不可能成立。")

P("")
P("=" * 78)
P("(B) 子午线 = 真正满足 ② 的方向 (与梯度成 arccos(1/q) 角)")
P("=" * 78)
P("   ② 按构造成立; 于是域半径被反解成 r_req = 1/|grad ln rho|")
P("   关键: r_req 必须能只写成 s 的函数, 否则这个域不是旋转面")
P("   参数: 沿子午线 ds = d ln rho * r_y  =>  取 s = ln rho 当参数(差一个从 r_y 来的缩放)")
k0 = 2.0
f = ratio ** k0
g = grad_log(f)
gm = np.linalg.norm(g, axis=1)
r_req = 1.0 / gm
s_par = np.log(f)
m = np.isfinite(r_req) & np.isfinite(s_par) & np.isfinite(ry)
P("")
P(f"   rho = ratio^{k0:g}   (当前代码的取法)")
P(f"   r_req 范围 = [{r_req[m].min():.4f}, {r_req[m].max():.4f}]   "
  f"r_y 范围 = [{ry[m].min():.4f}, {ry[m].max():.4f}]")
P(f"   r_req / r_y : 中位 {np.median((r_req/ry)[m]):.4f}  "
  f"min {np.min((r_req/ry)[m]):.4f}  max {np.max((r_req/ry)[m]):.4f}")
# r_req 是不是 s 的函数?
for deg in (1, 3, 6):
    V = np.vander(s_par[m], deg + 1)
    c, *_ = np.linalg.lstsq(V, np.log(r_req[m]), rcond=None)
    r = np.log(r_req[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(r_req[m]) - np.log(r_req[m]).mean()) ** 2)
    P(f"   log r_req ~ poly{deg}(s=log rho):  R^2 = {R2:.6f}   残差 std = {np.std(r):.4e}")
# 对照: 让 r_req 同时依赖 (s, r_y) 会好多少
for deg in (2, 4):
    u1 = (s_par[m] - s_par[m].mean()) / np.std(s_par[m])
    u2 = (ry[m] - ry[m].mean()) / np.std(ry[m])
    cols = [u1 ** a * u2 ** b for a in range(deg + 1) for b in range(deg + 1 - a)]
    V = np.column_stack(cols)
    c, *_ = np.linalg.lstsq(V, np.log(r_req[m]), rcond=None)
    r = np.log(r_req[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(r_req[m]) - np.log(r_req[m]).mean()) ** 2)
    P(f"   log r_req ~ poly{deg}(s, r_y):      R^2 = {R2:.6f}   残差 std = {np.std(r):.4e}")
P("   => 若 1D 拟合的 R^2 就接近 1, 说明域确实是一个旋转面(反解成功);")
P("      若必须加上 r_y 才能拟合, 说明反解出来的不是旋转面 —— 域本身被 ② 扭曲了。")

P("")
P("=" * 78)
P("(C) 再换一个问法: 需要多大的 r_y 才能让 '梯度方向' 也满足 ② ?")
P("=" * 78)
P("   即给定 rho, ② 允许的离轴半径是 r_need = 1/|grad ln rho| (逐点),")
P("   而实际数据点是 r_y。比较 r_need 与 r_y 就是在问: ")
P("   '要把这批点搬到一个什么形状的旋转面上, ② 才成立'")
ratio_need = (r_req / ry)[m]
P(f"   r_need/r_y: 中位 {np.median(ratio_need):.4f}   "
  f"5%/95% 分位 [{np.percentile(ratio_need,5):.4f}, {np.percentile(ratio_need,95):.4f}]")
P(f"   => 若想让 ② 成立, 这批点在径向上要整体乘上约 {np.median(ratio_need):.3f} 倍,")
P(f"      并且不同点还要各自修正到 {np.percentile(ratio_need,5):.3f}~{np.percentile(ratio_need,95):.3f} 倍")
P(f"      (即域不是这批点的旋转面, 而是一个被 ② 重新定义过的面)")

with open("verify_cond2_inverse_domain_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_cond2_inverse_domain_out.txt")
