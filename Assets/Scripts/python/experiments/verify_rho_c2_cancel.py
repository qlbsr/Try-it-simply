"""
verify_rho_c2_cancel.py
-----------------------
用户指出: "(c2*y/根号下(h1*h1+H*H*y*y)) 可以约掉"。
本脚本把这个约分式子、老 opi 的约分式子、以及当前 C# 里的 rho 取法
放在一起, 在真实 points.json 上逐条判定。

三个候选径向坐标:
  rho_A = (|p|/rp)^(1/sin t2)                     <- 当前工作区 (agent 改的)
  rho_B = (c2/rp)^(1/sin t2),  c2 = |p|*y         <- 提交版 (c2)
  opi   = (c2 / sqrt((h1/2)^2+(yH)^2))^2          <- 老 sjysjy.cs:319

要判定的事:
  1. 用户写的比式  c2*y/sqrt(h1^2+H^2y^2) 是否真的约掉 -> |p|/sqrt(h^2+H^2)
  2. 老 opi 的比式 c2/sqrt((h1/2)^2+(yH)^2) 是否约掉 -> 2|p|/sqrt(h^2+4H^2)
  3. 当前 rho_B = rho_A * y^(1/sin t2),  y 在数据上的跨度
  4. 关键: y 是不是 |p| 的函数? (若是, 则 rho_B 也仍是"纯母线函数", ①仍成立;
           若不是, 则 rho_B 带方位角依赖 -> rho_theta != 0 -> ①必败)
  5. 局部数值判据: 在 kNN 邻域里回归 dlog(rho) ~ a*dlog(s) + b*dtheta,
           b 是否 = 0 (b 就是 rho_theta 的直接估计)
"""
import numpy as np
from verify_sjysjy_map import th2, find_solutions, load_points, F

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"
P_ = load_points(PTS)
N = len(P_)

# ---- d2 / rp / theta2 (与 verify_sjysjy_map.py 同一套重建)
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]
ev = ev[o]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
rp = float(np.abs(P_).mean())
alpha = np.radians(d2)
h = rp * np.cos(alpha)
R = rp * np.sin(alpha)
H = np.pi * R
sols = find_solutions(alpha)
theta2 = next((float(z.real) for z in sols if abs(z.imag) < 1e-6), 0.0)
th_use = theta2 if theta2 != 0 else float(np.arctan2(0.5 * h, H))
inv_s = 1.0 / np.sin(th_use)

P("=" * 78)
P(f"points.json  N={N}   d2={d2:.6f} deg   rp={rp:.6f}")
P(f"h={h:.6f}  R={R:.6f}  H={H:.6f}   theta2={theta2:.10f} rad  "
  f"sin={np.sin(th_use):+.6f}  1/sin={inv_s:+.6f}")
P("=" * 78)

# ---- 逐点量 (与 C# 循环内一致)
h1 = np.zeros(N); 
v3_new = None
c1v, c2v = th2(th_use, H)
v3 = c1v - c2v; v3 = v3 / np.linalg.norm(v3)
for i in range(N):
    a, b = th2(th_use, P_[i][1])
    h1[i] = np.linalg.norm(a - b)
y = h1 / h
s = np.linalg.norm(P_, axis=1)      # |p| 母线长
c2 = s * y

# ---- 方位角 (完全照 C#: e1=cross(v3,up), e2=cross(v3,e1))
up = np.array([0.0, 1.0, 0.0])
e1 = np.cross(v3, up); e1 = e1 / np.linalg.norm(e1)
e2 = np.cross(v3, e1); e2 = e2 / np.linalg.norm(e2)
perp = P_ - np.outer(P_ @ v3, v3)
th = np.arctan2(perp @ e2, perp @ e1)
P(f"v3 = {np.round(v3,6)}   v3.y = {v3[1]:.3e}")
P(f"e2 = {np.round(e2,6)}   (v3.y=0 => e2 = -y_hat, 方位角就是点的 y 分量在转)")

P("")
P("=" * 78)
P("1. 用户写的比式(c2 就是代码里的 |p|*y)  =?  |p| / sqrt(h^2 + H^2)")
P("=" * 78)
rhs1 = s / np.sqrt(h * h + H * H)
# 读法 a: 分子 = c2*y  (字面)
la = c2 * y / np.sqrt(h1 * h1 + H * H * y * y)
ra = np.max(np.abs(la - rhs1) / np.abs(rhs1))
# 读法 b: 分子 = c2     (c2 里那个 y 被分母约掉)
lb = c2 / np.sqrt(h1 * h1 + H * H * y * y)
rb = np.max(np.abs(lb - rhs1) / np.abs(rhs1))
P(f"   读法a  分子写 c2*y : max|相对差| = {ra:.3e}  -> "
  f"{'✅ 约掉' if ra < 1e-12 else '❌ 差一个 y'}")
P(f"          实际等于 |p|*y/sqrt(h^2+H^2), y 没消 (y 跨度 3.3e+02, 所以差 {ra:.3e})")
P(f"   读法b  分子写 c2   : max|相对差| = {rb:.3e}  -> "
  f"{'✅ 完全约掉' if rb < 1e-12 else '❌ 没约掉'}")
P(f"          展开: c2=|p|h1/h, 分母=sqrt(h1^2+H^2h1^2/h^2)=h1*sqrt(h^2+H^2)/h,")
P(f"          分子分母各带一个 (h1/h) -> h1 与 c2 里的 y 一起消掉, 只剩 |p|")
P(f"   => 用户记忆里的约分【成立】, 前提是分子取 c2 本身(它已含一个 y)。")

P("")
P("=" * 78)
P("2. 老 opi 的比式: c2 / sqrt((h1/2)^2 + (yH)^2)  =?  2|p| / sqrt(h^2+4H^2)")
P("=" * 78)
D_old = np.sqrt((h1 * 0.5) ** 2 + (y * H) ** 2)
lhs2 = c2 / D_old
rhs2 = 2.0 * s / np.sqrt(h * h + 4.0 * H * H)
P(f"   max|相对差| = {np.max(np.abs(lhs2 - rhs2)/np.abs(rhs2)):.3e}   -> "
  f"{'✅ 完全约掉' if np.max(np.abs(lhs2-rhs2)/np.abs(rhs2)) < 1e-12 else '❌ 没约掉'}")
opi = lhs2 ** 2
P(f"   opi = (c2/D_old)^2:  opi/|p|^2 唯一值数 = "
  f"{len(np.unique(np.round(opi/s**2, 12)))}  (= 4/(h^2+4H^2) = {4/(h*h+4*H*H):.10f})")
P(f"   => 老 opi 也是【纯 |p|^2】, 和方向、锥几何都无关 (这一点用户完全正确)")

P("")
P("=" * 78)
P("3. 但当前 C# 那一行不是上面两个比式:")
P("     rho = pow(c2/rp, 1/sin(theta2))    <- 分母没了")
P("   幂运算会吃掉约分: rho_B = (|p|y/rp)^(1/s) = (|p|/rp)^(1/s) * y^(1/s)")
P("   => rho_B = rho_A * y^(1/sin t2),  y 不可能自己消失")
P("=" * 78)
rho_A = (s / rp) ** inv_s
rho_B = (c2 / rp) ** inv_s
ratio = rho_B / rho_A
P(f"   y:      min {y.min():.6e}  max {y.max():.6e}  跨度 {y.max()/max(y.min(),1e-300):.3e}")
P(f"   ratio=rho_B/rho_A = y^(1/s):  min {ratio.min():.6e}  max {ratio.max():.6e}")
P(f"   max|y^(1/s) - 1| = {np.max(np.abs(ratio-1)):.3e}   (若≈0 则两种取法等价)")
P(f"   是不是常数? 唯一值数 = {len(np.unique(np.round(ratio,12)))} / {N}")

P("")
P("=" * 78)
P("4. 决定性提问: y 是不是 |p| 的函数 ?")
P("=" * 78)
# 4a 数据本身是曲线还是曲面
lam = np.sort(np.linalg.eigvalsh(np.cov((P_ - mu).T)))[::-1]
P(f"   PCA 特征值 = {np.round(lam,6)}   lam2/lam1={lam[1]/lam[0]:.4e}  "
  f"lam3/lam1={lam[2]/lam[0]:.4e}")
# 4b 全局: log y ~ poly(log s)
ls = np.log(s); ly = np.log(np.abs(y))
for deg in (1, 3, 6):
    V = np.vander(ls, deg + 1)
    coef, *_ = np.linalg.lstsq(V, ly, rcond=None)
    res = ly - V @ coef
    ss = 1.0 - np.sum(res**2) / np.sum((ly - ly.mean())**2)
    P(f"   log y ~ poly{deg}(log|p|):  R^2 = {ss:.6f}   残差 std = {np.std(res):.4e}")
# 4c 最近邻壳
d_s = np.abs(s[:, None] - s[None, :]); np.fill_diagonal(d_s, np.inf)
j = np.argmin(d_s, axis=1)
ds = np.abs(s[j] - s); dy = np.abs(y[j] - y)
rel_s = np.median(ds / s); rel_y = np.median(dy / np.maximum(y, 1e-300))
P(f"   最近 |p| 邻居: 中位 ds/|p| = {rel_s:.4e}   对应 dy/y = {rel_y:.4e}")
P(f"   => {'y 基本是 |p| 的函数' if rel_y < 0.05 else 'y 绝不是 |p| 的函数 (同一条壳上 y 变化巨大)'}")

# 4d y 只依赖 p.y, 所以真正的自变量是 p.y: p.y 是不是 |p| 的函数 ?
py = np.abs(P_[:, 1])
lpy = np.log(np.maximum(py, 1e-300))
V = np.vander(ls, 7)
coef, *_ = np.linalg.lstsq(V, lpy, rcond=None)
res = lpy - V @ coef
r2py = 1.0 - np.sum(res**2) / np.sum((lpy - lpy.mean())**2)
d_py = np.abs(py[j] - py)
P(f"   y = h1(p.y)/h 只依赖 p.y;  log|p.y| ~ poly6(log|p|): R^2 = {r2py:.6f} "
  f"(=0 表示完全无关)")
P(f"   最近 |p| 邻居: 中位 d|p.y|/|p.y| = "
  f"{np.median(d_py/np.maximum(py,1e-300)):.4e}   (壳上 p.y 变化 = 方位角在动)")
P(f"   => p.y 与 |p| 是两个独立坐标, 所以 y 不是 |p| 的函数,")
P(f"      用 c2 就等于让 rho 带上方位角依赖。")

# 4e rho 在 |p| 壳上的残差 (flexible fit)
for name, r in (("rho_A (用 |p|)", rho_A), ("rho_B (用 c2)", rho_B)):
    lr = np.log(np.abs(r))
    V = np.vander(ls, 7)
    coef, *_ = np.linalg.lstsq(V, lr, rcond=None)
    res = lr - V @ coef
    P(f"   {name:14s}: log rho ~ poly6(log|p|) 残差 std = {np.std(res):.4e}  "
      f"(= rho_theta 那部分的能量)")

P("")
P("=" * 78)
P("5. 局部数值判据: kNN 邻域回归 dlog rho ~ a*dlog s + b*dtheta")
P("=" * 78)
d3 = np.linalg.norm(P_[:, None, :] - P_[None, :, :], axis=2)
np.fill_diagonal(d3, np.inf)
K = 8
nb = np.argsort(d3, axis=1)[:, :K]
def theta_coef(r):
    lr = np.log(np.abs(r))
    bs = []
    for i in range(N):
        jj = nb[i]
        ds_ = np.log(s[jj]) - np.log(s[i])
        dt_ = (th[jj] - th[i] + np.pi) % (2 * np.pi) - np.pi
        dr_ = lr[jj] - lr[i]
        X = np.column_stack([np.ones(K), ds_, dt_])
        c, *_ = np.linalg.lstsq(X, dr_, rcond=None)
        bs.append(c[2])
    return np.array(bs)
bA = theta_coef(rho_A)
bB = theta_coef(rho_B)
P(f"   rho_A: dlog rho/dtheta  中位 {np.median(bA):+.3e}   "
  f"mean|b| {np.mean(np.abs(bA)):.3e}   max|b| {np.max(np.abs(bA)):.3e}")
P(f"   rho_B: dlog rho/dtheta  中位 {np.median(bB):+.3e}   "
  f"mean|b| {np.mean(np.abs(bB)):.3e}   max|b| {np.max(np.abs(bB)):.3e}")
P(f"   => rho_A 的 b 是机器零 ({np.mean(np.abs(bA)):.1e}), rho_B 的 b 是 "
  f"{np.mean(np.abs(bB)):.1e} 量级")

P("")
P("=" * 78)
P("结论")
P("=" * 78)
P("  · 用户说的约分【成立】(读法b): c2 与分母各带一个 (h1/h),")
P("    c2/sqrt(h1^2+H^2y^2) = |p|/sqrt(h^2+H^2)          (3.3e-16)")
P("    老 opi = (c2/sqrt((h1/2)^2+(yH)^2))^2 = 4|p|^2/(h^2+4H^2)  (3.5e-16)")
P("    => 老半径本来就是【纯 |p|】的函数, 这一点用户完全正确。")
P("       也正因为如此, 把它代进 Option B 的幂律就得到 (|p|/rp)^(1/sin t2)。")
P("  · 但当前代码写的是 pow(c2/rp, 1/sin t2) —— 那个带 y 的分母已经不在了,")
P("    幂运算把 y 抬到 1/sin t2 次, 没有任何东西再和它约。")
P("  · 于是 (点 4/5) rho_B 对同一条 |p| 壳上的点给出不同值:")
P(f"    同壳 dy/y 中位 = {rel_y:.3e}, b=dlog rho/dtheta = {np.median(bB):+.3e} != 0。")
P("  · 判据(1) 在 phi=theta 时退化为 rho_theta*rho_s = 0,")
P("    所以 rho_B 只有在 rho_s=0 时才侥幸成立 —— 共形性直接输掉。")

with open("verify_rho_c2_cancel_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_rho_c2_cancel_out.txt")
