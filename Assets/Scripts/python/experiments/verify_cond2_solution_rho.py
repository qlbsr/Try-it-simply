"""
verify_cond2_solution_rho.py
----------------------------
② 的唯一解 (域 = 绕 y 的旋转面):   rho(s) = C * exp(± int ds / r_y(s))
这条已经是"结构式"了。现在把它在这批数据上真正算出来, 回答三件事:

 1. 这批点离"旋转面"有多远? (同一 y 上 r_y 的散布 = 域的厚度)
 2. ② 的解 rho_2(y) 长什么样? 它的等效幂次 (log rho_2 vs log|p|) 是多少?
    => 如果等效幂次接近 2, 那"指数 2"和 ② 其实是相容的, 只是底数不该用 vabc/Vc
 3. 链的 rho = ratio^2 与 rho_2 差多少? (能不能当"修正项")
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

P("=" * 78)
P("1. 这批点离'旋转面'有多远 ?  (同一 y 上 r_y 的散布)")
P("=" * 78)
edges = np.linspace(py.min(), py.max(), 21)
idx = np.clip(np.digitize(py, edges) - 1, 0, 19)
P(f"   {'y 区间':>18s} {'点数':>6s} {'r_y 中位':>10s} {'r_y IQR':>10s} {'IQR/中位':>10s}")
rows = []
for b in range(20):
    m = idx == b
    if m.sum() < 3:
        continue
    q1, q2, q3 = np.percentile(ry[m], [25, 50, 75])
    rows.append((0.5 * (edges[b] + edges[b + 1]), m.sum(), q2, q3 - q1))
    P(f"   [{edges[b]:+7.3f},{edges[b+1]:+7.3f}] {m.sum():6d} {q2:10.4f} {q3-q1:10.4f} "
      f"{((q3-q1)/q2 if q2>0 else np.nan):10.4f}")
med_frac = np.median([r[3] / r[2] for r in rows if r[2] > 0])
P(f"   => 同一 y 上 r_y 的中位相对散布 = {med_frac:.4f}  "
  f"({'点云基本是一个旋转面' if med_frac < 0.1 else '点云【不是】旋转面, 有实质厚度'})")

P("")
P("=" * 78)
P("2. 用中位子午线拟合 r_y = g(y), 算 ② 的解 rho_2")
P("=" * 78)
yc = np.array([r[0] for r in rows]); rc = np.array([r[2] for r in rows])
deg = 4
cf = np.polyfit(yc, rc, deg)
g = np.poly1d(cf); dg = g.deriv()
yg = np.linspace(py.min(), py.max(), 4001)
rg = g(yg)
dsdy = np.sqrt(1.0 + dg(yg) ** 2)
s_curve = np.concatenate([[0.0], np.cumsum(0.5 * (dsdy[1:] + dsdy[:-1]) * np.diff(yg))])
integrand = dsdy / np.maximum(rg, 1e-9)
I = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(yg))])
P(f"   子午线 r_y(y) = poly{deg} 拟合,  y 范围 [{py.min():.4f}, {py.max():.4f}]")
P(f"   r_y(y) 范围 = [{rg.min():.4f}, {rg.max():.4f}]   弧长 s 总长 = {s_curve[-1]:.6f}")
P(f"   ∫ds/r_y 范围 = [{I.min():.6f}, {I.max():.6f}]")
for sign, nm in ((-1.0, "rho_2 = exp(-∫ds/r_y)"), (+1.0, "rho_2 = exp(+∫ds/r_y)")):
    r2 = np.exp(sign * I)
    r2 = r2 / np.max(np.abs(r2))
    P(f"   {nm}: 范围 [{r2.min():.6e}, {r2.max():.6e}]")
# 取单调的一支 (r_y 随 y 单调减的话, -∫ 会给出递增的 rho)
r2m = np.exp(-I); r2m = r2m / r2m.max()
P("")
P("   ② 的解的等效幂次: 沿子午线 |p| = sqrt(g(y)^2+y^2)")
p_abs = np.sqrt(rg ** 2 + yg ** 2)
m = (r2m > 0) & np.isfinite(r2m)
for dg_ in (1, 2, 3):
    V = np.vander(np.log(p_abs[m]), dg_ + 1)
    c, *_ = np.linalg.lstsq(V, np.log(r2m[m]), rcond=None)
    r = np.log(r2m[m]) - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((np.log(r2m[m]) - np.log(r2m[m]).mean()) ** 2)
    P(f"   log rho_2 ~ poly{dg_}(log|p|): 最高次系数 {c[0]:+.4f}   R^2 = {R2:.6f}")
V = np.vander(np.log(p_abs[m]), 2)
c, *_ = np.linalg.lstsq(V, np.log(r2m[m]), rcond=None)
P(f"   => 线性斜率 = {c[0]:+.6f}  (若接近 2, 说明'指数 2'对这条域是【对的】)")

P("")
P("=" * 78)
P("3. 链的 rho = ratio^2 与 rho_2 的关系")
P("=" * 78)
i2 = np.interp(py, yg, r2m)
chain_rho = ratio ** 2
mm = np.isfinite(chain_rho) & np.isfinite(i2) & (chain_rho > 0) & (i2 > 0)
lc = np.log(chain_rho[mm]); l2 = np.log(i2[mm])
P(f"   corr(log chain_rho, log rho_2) = {np.corrcoef(lc, l2)[0,1]:+.6f}")
P(f"   log(chain_rho / rho_2): 中位 {np.median(lc-l2):+.4f}  std {np.std(lc-l2):.4f}")
V = np.column_stack([np.ones(mm.sum()), l2])
c, *_ = np.linalg.lstsq(V, lc, rcond=None)
r = lc - V @ c
P(f"   拟合 log chain_rho = {c[0]:+.4f} + {c[1]:+.4f}*log rho_2   "
  f"残差 std = {np.std(r):.4f}")
P(f"   => 斜率 {c[1]:+.4f}: 若接近 1, 链的 rho 就基本是 rho_2 的一个幂, 可以当它的调制")

with open("verify_cond2_solution_rho_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_cond2_solution_rho_out.txt")
