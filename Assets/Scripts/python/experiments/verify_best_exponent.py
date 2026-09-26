"""
verify_best_exponent.py
-----------------------
既然 ② 要求 rho 是某个"一维剖面"的函数, 而底数 ratio = vabc/Vc 是给定的,
那就问: 【指数 k 取多少, rho = ratio^k 才最接近 ② 的解 ?】

两种域各自的最佳 k:
  (锥域)      rho = C*|p|^(1/sin a)              => k = (1/sin a) / slope(log ratio ~ log|p|)
  (y 旋转面)  rho_2 = exp(-∫ds/r_y)              => k = 回归系数 log rho_2 ~ log ratio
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
    if t1 < 0 or t2 < 0 or Vc <= 0: continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    ratio[i] = np.pi * cax * cax * c3 / Vc

s = np.linalg.norm(P_, axis=1); py = P_[:, 1]
ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)
m = np.isfinite(ratio) & (ratio > 0)
lr = np.log(ratio[m]); ls = np.log(s[m])
V1 = np.vander(ls, 2); c, *_ = np.linalg.lstsq(V1, lr, rcond=None)
slope_r = c[0]      # log ratio ~ log|p| 的斜率

P("=" * 78)
P(f"d2 = {d2deg:.6f} deg  theta2 = {np.degrees(theta2):.6f} deg  "
  f"1/sin(theta2) = {1/np.sin(theta2):.6f}  1/sin(d2) = {1/np.sin(alpha):.6f}")
P(f"log ratio ~ log|p| 的斜率 = {slope_r:.6f}   (ratio = vabc/Vc, 与指数无关)")
P("=" * 78)

P("")
P("A. 锥域: ② 要求 rho = C*|p|^(1/sin a)  =>  k = (1/sin a)/斜率")
P("=" * 78)
for nm, inv in (("半顶角取 theta2", 1 / np.sin(theta2)), ("半顶角取 d2", 1 / np.sin(alpha))):
    k = inv / slope_r
    rho = ratio[m] ** k; lrho = np.log(rho)
    Vv = np.vander(np.log(s[m]), 2); cc, *_ = np.linalg.lstsq(Vv, lrho, rcond=None)
    r = lrho - Vv @ cc
    R2 = 1 - np.sum(r ** 2) / np.sum((lrho - lrho.mean()) ** 2)
    P(f"   {nm}:  1/sin a = {inv:.6f}  =>  k_best = {k:.6f}")
    P(f"      此时 log rho ~ log|p| 斜率 = {cc[0]:.6f} (要求 {inv:.6f})  R^2 = {R2:.6f}  "
      f"残差 std = {np.std(r):.4f}")

P("")
P("B. y 旋转面: rho_2 = exp(-∫ds/r_y)  =>  k = 回归 log rho_2 ~ log ratio")
P("=" * 78)
edges = np.linspace(py.min(), py.max(), 21)
idx = np.clip(np.digitize(py, edges) - 1, 0, 19)
ys = []; rs = []
for b_ in range(20):
    mm = idx == b_
    if mm.sum() < 3: continue
    ys.append(0.5 * (edges[b_] + edges[b_ + 1])); rs.append(np.median(ry[mm]))
ys = np.array(ys); rs = np.array(rs)
gy = np.poly1d(np.polyfit(ys, rs, 4)); dgy = gy.deriv()
yg = np.linspace(py.min(), py.max(), 4001); rg = gy(yg)
dsdy = np.sqrt(1.0 + dgy(yg) ** 2)
integ = dsdy / np.maximum(rg, 1e-9)
I = np.concatenate([[0.0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(yg))])
rho2 = np.exp(-I); rho2 = rho2 / rho2.max()
l2 = np.log(np.interp(py, yg, rho2))[m]
V = np.column_stack([np.ones(m.sum()), lr])
c2b, *_ = np.linalg.lstsq(V, l2, rcond=None)
res = l2 - V @ c2b
R2 = 1 - np.sum(res ** 2) / np.sum((l2 - l2.mean()) ** 2)
P(f"   回归: log rho_2 = {c2b[0]:+.4f} + {c2b[1]:+.6f} * log ratio")
P(f"   => k_best = {c2b[1]:.6f}     R^2 = {R2:.6f}    残差 std = {np.std(res):.4f}")
P(f"      (残差 {np.std(res):.3f} => 半径还要乘/除 e^{np.std(res):.2f} = "
  f"{np.exp(np.std(res)):.2f} 倍)")
P(f"   对照: 现在代码用的 k = 1/sin(theta2) = {1/np.sin(theta2):.4f}")

P("")
P("=" * 78)
P("C. 汇总: 体积比当半径时, 各域下'最合适'的指数")
P("=" * 78)
P(f"   锥域(半顶角 theta2):  k = {(1/np.sin(theta2))/slope_r:.4f}")
P(f"   锥域(半顶角 d2):     k = {(1/np.sin(alpha))/slope_r:.4f}")
P(f"   y 旋转面:            k = {c2b[1]:.4f}")
P(f"   现在代码:            k = {1/np.sin(theta2):.4f}  (Option B, 只对锥域有意义)")
P(f"   1 (纯体积比):        k = 1")

with open("verify_best_exponent_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_best_exponent_out.txt")
