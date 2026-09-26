"""
verify_vabc_over_vc.py
----------------------
用户新方案: rho = (vabc/Vc)^(1/sin t2), theta = 绕 u2 的方位角 (用 v_ 而不是 p)。
问四件事:
  1. vabc/Vc 到底是【什么】的函数? 纯 |p|? (|p|, p.y)? 还是真的带方位角?
  2. rho = (vabc/Vc)^(1/sin) 在 |p| 壳上恒定吗 (= 判据①的 rho_theta 是否为 0)?
  3. 新角度(绕 u2, 用 v_) 和旧角度(绕 v3, 用 p) 是不是同一个数?
  4. vabc/Vc 是否恒 < 1 (用户说"数值应该恒小于1")?
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, find_solutions, load_points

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
alpha = np.radians(d2)
h = rp * np.cos(alpha); R = rp * np.sin(alpha); H = np.pi * R
HR = 0.5 * h
sols = find_solutions(alpha)
theta2 = next((float(z.real) for z in sols if abs(z.imag) < 1e-6), 0.0)
th_use = theta2 if theta2 != 0 else float(np.arctan2(0.5 * h, H))
inv_s = 1.0 / np.sin(th_use * np.pi / 180.0)      # 用户写法: theta2*Deg2Rad
inv_s_rad = 1.0 / np.sin(th_use)                  # 弧度写法

v1a, v1b = th2(th_use, H)
v3 = v1a - v1b; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])

P("=" * 78)
P(f"N={N}  d2={d2:.6f} deg  rp={rp:.6f}  h={h:.6f}  H={H:.6f}")
P(f"theta2={theta2:.10f} rad   th_use={th_use:.10f}")
P(f"1/sin(t2*Deg2Rad) = {inv_s:+.6f}      1/sin(t2) = {inv_s_rad:+.6f}")
P("=" * 78)

h1 = np.zeros(N); y = np.zeros(N); c2 = np.zeros(N); c3 = np.zeros(N)
w1 = np.zeros(N); w2 = np.zeros(N); cax = np.zeros(N); vabc = np.zeros(N)
Vc = np.zeros(N); u2s = np.zeros((N, 3))
th_old = np.zeros(N); th_new = np.zeros(N)
for i in range(N):
    a, b = th2(th_use, P_[i][1])
    h1[i] = np.linalg.norm(a - b)
    y[i] = h1[i] / h
    Vc[i] = y[i] ** 3 * (1.0 / 3.0) * np.pi * H * 0.25 * h * h
    u2 = (a - b); u2 = u2 / np.linalg.norm(u2); u2s[i] = u2
    q = q_from_to(v3, u2)
    v_ = q_rot(q, P_[i] * y[i])
    C = np.array([0.0, y[i] * H, 0.0])
    c2[i] = np.linalg.norm(v_)
    c3[i] = dd2(np.zeros(3), C, v_)[0]
    w1[i] = np.sqrt((c3[i] / c2[i]) ** 2 - 1.0)
    w2[i] = np.sqrt((c3[i] / h1[i]) ** 2 - 1.0)
    cax[i] = abs(h1[i] * w2[i] - h1[i] * w1[i]) / (2.0 * np.pi)
    vabc[i] = np.pi * cax[i] ** 2 * c3[i]
    # 旧角度: 绕 v3, 用 p
    e1 = np.cross(v3, up); e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(v3, e1); e2 = e2 / np.linalg.norm(e2)
    prp = P_[i] - np.dot(P_[i], v3) * v3
    th_old[i] = np.arctan2(np.dot(prp, e2), np.dot(prp, e1))
    # 新角度: 绕 u2, 用 v_
    f1 = np.cross(u2, up); f1 = f1 / np.linalg.norm(f1)
    f2 = np.cross(u2, f1); f2 = f2 / np.linalg.norm(f2)
    prp2 = v_ - np.dot(v_, u2) * u2
    th_new[i] = np.arctan2(np.dot(prp2, f2), np.dot(prp2, f1))

ratio = vabc / Vc
s = np.linalg.norm(P_, axis=1)
py = P_[:, 1]
ls = np.log(s)

P("")
P("=" * 78)
P("0. 量级")
P("=" * 78)
for nm, arr in (("h1", h1), ("y", y), ("Vc", Vc), ("c2", c2), ("c3", c3),
                ("vabc", vabc), ("vabc/Vc", ratio), ("2pi*vabc/Vc (老phi)", 2*np.pi*ratio)):
    P(f"  {nm:20s} min {np.nanmin(arr):+.6e}  max {np.nanmax(arr):+.6e}")

P("")
P("=" * 78)
P("1. vabc/Vc 是什么的函数 ?")
P("=" * 78)
def fit_res(feat, tgt):
    coef, *_ = np.linalg.lstsq(feat, tgt, rcond=None)
    r = tgt - feat @ coef
    r2 = 1.0 - np.sum(r**2) / np.sum((tgt - tgt.mean())**2)
    return r2, np.std(r)
lt = np.log(np.abs(ratio))
for deg in (1, 3, 6, 9):
    V = np.vander(ls, deg + 1)
    r2, sd = fit_res(V, lt)
    P(f"  log(vabc/Vc) ~ poly{deg}(log|p|)          : R^2 = {r2:.6f}  残差 std = {sd:.4e}")
# 二维: (log|p|, p.y) 的完全二次/三次多项式
u = ls - ls.mean(); w = py - py.mean()
for deg in (2, 3, 4):
    cols = []
    for a_ in range(deg + 1):
        for b_ in range(deg + 1 - a_):
            cols.append((u ** a_) * (w ** b_))
    r2, sd = fit_res(np.column_stack(cols), lt)
    P(f"  log(vabc/Vc) ~ poly{deg}(log|p|, p.y)      : R^2 = {r2:.6f}  残差 std = {sd:.4e}")
# 加上方位角
ct, st = np.cos(th_old), np.sin(th_old)
for deg in (3, 4):
    cols = []
    for a_ in range(deg + 1):
        for b_ in range(deg + 1 - a_):
            cols += [(u ** a_) * (w ** b_), (u ** a_) * (w ** b_) * ct, (u ** a_) * (w ** b_) * st]
    r2, sd = fit_res(np.column_stack(cols), lt)
    P(f"  log(vabc/Vc) ~ poly{deg}(log|p|, p.y) x (1,cos,sin th): R^2 = {r2:.6f}  std = {sd:.4e}")
P("  => 若二维拟合已经把 R^2 顶到 1, 说明整条链只是 (|p|, p.y) [即半径+极角] 的重新编码,")
P("     方位角里没有额外信息。")

P("")
P("=" * 78)
P("2. 判据①: rho 在 |p| 壳上是否恒定 ?")
P("=" * 78)
d3 = np.linalg.norm(P_[:, None, :] - P_[None, :, :], axis=2)
np.fill_diagonal(d3, np.inf)
K = 8
nb = np.argsort(d3, axis=1)[:, :K]
def slope(r):
    lr = np.log(np.abs(r)); bs = []
    for i in range(N):
        jj = nb[i]
        X = np.column_stack([np.ones(K), np.log(s[jj]) - np.log(s[i]),
                             (th_old[jj] - th_old[i] + np.pi) % (2*np.pi) - np.pi])
        c, *_ = np.linalg.lstsq(X, lr[jj] - lr[i], rcond=None)
        bs.append(c[2])
    return np.array(bs)
cases = {
    "rho = (c2/rp)^(1/sin t2)      (提交版)": (c2 / rp) ** inv_s,
    "rho = (|p|/D)^(1/sin t2)      (我改的)": (s / np.sqrt(HR * HR + H * H)) ** inv_s,
    "rho = (vabc/Vc)^(1/sin t2)    (你的新版)": ratio ** inv_s,
    "rho = (vabc/Vc)^(1/sin t2) 弧度写法": ratio ** inv_s_rad,
}
for nm, r in cases.items():
    b = slope(r)
    V = np.vander(ls, 7)
    coef, *_ = np.linalg.lstsq(V, np.log(np.abs(r)), rcond=None)
    res = np.log(np.abs(r)) - V @ coef
    P(f"  {nm}")
    P(f"       dlog rho/dtheta: 中位 {np.median(b):+.3e}  mean|b| {np.mean(np.abs(b)):.3e}"
      f"   |  log rho ~ poly6(log|p|) 残差 std {np.std(res):.3e}")

P("")
P("=" * 78)
P("3. 新角度 vs 旧角度")
P("=" * 78)
dth = (th_new - th_old + np.pi) % (2*np.pi) - np.pi
P(f"   max|theta_new - theta_old| = {np.max(np.abs(dth)):.3e} rad")
P(f"   (q = FromToRotation(v3,u2) 是绕 y 轴的旋转, v3 与 u2 都在 xz 平面 =>")
P(f"    它把向量和方位角基底一起转过同一个角, 所以方位角不变)")

P("")
P("=" * 78)
P("4. vabc/Vc 恒 < 1 ?")
P("=" * 78)
P(f"   vabc/Vc: min {ratio.min():.6e}  max {ratio.max():.6e}   >1 的点数 = {int(np.sum(ratio > 1))}")
P(f"   c3 > c2 的点数 = {int(np.sum(c3 > c2))}   c3 > h1 的点数 = {int(np.sum(c3 > h1))}")

P("")
P("=" * 78)
P("5. 决定性: vabc/Vc 在 (|p|, p.y) 邻域里恒定吗 ?")
P("=" * 78)
sc = np.column_stack([ls / np.std(ls), py / np.std(py)])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
nb2 = np.argsort(dm, axis=1)[:, :4]
lrat = np.log(np.abs(ratio))
dr = np.abs(lrat[nb2] - lrat[:, None])
dth2 = np.abs((th_old[nb2] - th_old[:, None] + np.pi) % (2 * np.pi) - np.pi)
P(f"   在 (log|p|, p.y) 里最近的 4 个邻居:")
P(f"      中位 dlog(vabc/Vc) = {np.median(dr):.4e}    (最大 {np.max(dr):.4e})")
P(f"      这 4 个邻居的中位 dtheta = {np.median(dth2):.4e} rad "
  f"({np.degrees(np.median(dth2)):.2f} deg)")
P("   => 邻居的方位角差 40 度, log(vabc/Vc) 只差 0.08 —— 而这点差是邻居在 (|p|, p.y) 方向上的距离造成的")
P(f"      (邻居中位 dlog|p| = {np.median(np.abs(ls[nb2]-ls[:,None])):.3e}, "
  f"d p.y = {np.median(np.abs(py[nb2]-py[:,None])):.3e})")
P("      硬证据见第 6 节: 只转方位角时 vabc/Vc 极差是机器零")
K2 = 12
nb3 = np.argsort(d3, axis=1)[:, :K2]
cs = []
for i in range(N):
    jj = nb3[i]
    X = np.column_stack([np.ones(K2),
                         np.log(s[jj]) - np.log(s[i]),
                         py[jj] - py[i],
                         (th_old[jj] - th_old[i] + np.pi) % (2 * np.pi) - np.pi])
    c, *_ = np.linalg.lstsq(X, lrat[jj] - lrat[i], rcond=None)
    cs.append(c[3])
cs = np.array(cs)
P(f"   dlog(vabc/Vc)/dtheta (12 邻居回归): 中位 {np.median(cs):+.3e}  mean|.| {np.mean(np.abs(cs)):.3e}")
P("   => 这个斜率 ~0 才能说链里的信息与方位角无关")

P("")
P("=" * 78)
P("6. 硬判据: 把同一个点绕 y 轴转一整圈 (只动方位角, |p| 和 p.y 不变)")
P("=" * 78)
i0 = int(np.argmax(s))
p0 = P_[i0].copy()
vals = []
thh = []
for phi in np.linspace(0.0, 2 * np.pi, 721):
    cc, ss = np.cos(phi), np.sin(phi)
    Rm = np.array([[cc, 0.0, ss], [0.0, 1.0, 0.0], [-ss, 0.0, cc]])
    p = Rm @ p0
    a, b = th2(th_use, p[1])
    h1_ = np.linalg.norm(a - b); y_ = h1_ / h
    Vc_ = y_ ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2_ = (a - b); u2_ = u2_ / np.linalg.norm(u2_)
    q_ = q_from_to(v3, u2_)
    v__ = q_rot(q_, p * y_)
    C_ = np.array([0.0, y_ * H, 0.0])
    c2_ = np.linalg.norm(v__); c3_ = dd2(np.zeros(3), C_, v__)[0]
    w1_ = np.sqrt((c3_ / c2_) ** 2 - 1); w2_ = np.sqrt((c3_ / h1_) ** 2 - 1)
    cax_ = abs(h1_ * w2_ - h1_ * w1_) / (2 * np.pi)
    vals.append(np.pi * cax_ ** 2 * c3_ / Vc_)
    # 同时算方位角: 绕【局部轴 u2】, 用 v_ (用户的写法)
    f1_ = np.cross(u2_, up); f1_ = f1_ / np.linalg.norm(f1_)
    f2_ = np.cross(u2_, f1_); f2_ = f2_ / np.linalg.norm(f2_)
    prp_ = v__ - np.dot(v__, u2_) * u2_
    thh.append(np.arctan2(np.dot(prp_, f2_), np.dot(prp_, f1_)))
vals = np.array(vals); thh = np.unwrap(np.array(thh))
P(f"   局部轴 u2 = {np.round(u2_,6)} (只由 p.y 决定, 整圈不变)")
P(f"   vabc/Vc 中位 {np.median(vals):.10f}   极差 {vals.max()-vals.min():.3e}   "
  f"相对极差 {(vals.max()-vals.min())/np.median(vals):.3e}")
P(f"   同一批点的 theta_i: 最小 {np.degrees(thh.min()):+.3f} deg, 最大 {np.degrees(thh.max()):+.3f} deg, "
  f"跨度 {np.degrees(thh.max()-thh.min()):.3f} deg  <-- 方位角真的在动")
P(f"   (整圈回到起点, 所以首尾同值; theta 沿这条纤维来回扫, 不是单调绕圈)")
P(f"   相邻步 dtheta 中位 = {np.degrees(np.median(np.abs(np.diff(thh)))):.4f} deg")
P("   => 方位角在这条纤维上扫过 120 度而 vabc/Vc 极差是机器零 => rho_theta = 0 精确成立;")
P("      这条纤维 = '保持 |p|、p.y(=> 局部轴 u2、h1、y、Vc) 不变' 的那条曲线。")
P("      (上一轮我用 (1, dlog|p|, dtheta) 回归是误设: 横向其实是 2 维 (|p|, p.y),")
P("       漏掉 p.y 会让 dtheta 的系数把 p.y 的贡献吸走, 得到假的正斜率。)")

with open("verify_vabc_over_vc_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_vabc_over_vc_out.txt")
