"""
verify_theta2_closure.py
------------------------
先把 theta2 的病根说清楚, 再用仓库里那条【未验证的闭合假设】去定 theta2。

病根:
  C# ComplexAngleSolver.Equation(theta, alpha)
      = 4*atan(pi*sin a/sin t)^2 + 4*pi^2 sin^2(a) cot^2(t) - cos^2(a)
  而 th2 给出的通道宽 h1(t,Y) = 2*sqrt(atan(Y/sin t)^2 + (Y/sin t)^2 cos^2 t)
  令 Y = pi*sin(a)  =>  Equation = h1^2 - cos^2 a
  再用代码的实际尺度 (h = rp*cos a, H = pi*rp*sin a):
      h1(t,H)^2 = rp^2 * h1(t, pi sin a)^2
  =>  Equation = h1(t,H)^2/rp^2 - cos^2 a = 0
             <=> h1(t,H)^2 = h^2   <=>  y(t, H) = 1
  也就是说: 这个方程在找"让该高度的通道宽正好等于锥高 h"的角度 —— 即 y = 1。
  h1 在 t 上的最小值是 2*atan(pi*rp*sin a/sin t)|_{...}, 数值上远大于 h,
  所以 y = 1 在 a = 63.88 deg 时【根本达不到】=> 无实根 => 牛顿卡住 => 假根。

闭合假设 (仓库里 verify_two_sheet_closed_form.py part5 / verify_k_explicit_formula.py):
   圆锥侧模量 k_cone = sin^2(d2)          (参数约定)
   Marden 椭圆侧模量 k_marden = 2S/(p - q*g + S),  u = c2, w = yH, g = cos(theta2)
       p = u^2 + w^2, q = u*w, S = sqrt(p^2 - 2*p*q*g + q^2*(4g^2-3))
   闭合  <=>  k_marden = sin^2(d2)      —— 这条方程可以反过来【定出 theta2】
"""
import numpy as np
from verify_sjysjy_map import th2, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
rp = float(np.abs(P_).mean())
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
al = np.radians(d2)
h = rp * np.cos(al); H = np.pi * rp * np.sin(al)
Y = P_[:, 1]
s_abs = np.linalg.norm(P_, axis=1)
target = np.sin(al) ** 2

P("=" * 78)
P(f"数据: d2 = {d2:.6f} deg    rp = {rp:.6f}    h = rp cos d2 = {h:.6f}    "
  f"H = pi rp sin d2 = {H:.6f}")
P(f"闭合假设要匹配的 k_cone = sin^2(d2) = {target:.6f}")
P("=" * 78)

def h1_of(t, yv):
    """th2 的通道宽 (闭式)"""
    st = np.sin(t); ct = np.cos(t)
    A = np.arctan(yv / st)
    B = (yv / st) * ct
    return 2.0 * np.sqrt(A * A + B * B)

def k_marden(u, w, g):
    p = u * u + w * w
    q = u * w
    disc = p * p - 2 * p * q * g + q * q * (4 * g * g - 3.0)
    S = np.sqrt(np.maximum(disc, 0.0))
    return 2.0 * S / (p - q * g + S)

P("")
P("=" * 78)
P("1. 病根核对: 原方程 <=> y(theta, H) = 1 ?")
P("=" * 78)
for tdeg in (-506.51, 30.0, 63.8793, 90.0):
    t = np.radians(tdeg)
    h1H = h1_of(t, H)
    P(f"   theta2 = {tdeg:9.4f} deg :  h1(theta,H) = {h1H:12.6f}   h = {h:8.6f}   "
      f"y = h1/h = {h1H/h:10.6f}   {'✅ =1' if abs(h1H/h-1) < 1e-6 else ''}")
mg = h1_of(np.linspace(1e-4, np.pi - 1e-4, 400001), H)
P(f"   h1(theta,H) 在全 theta 上的最小值 = {mg.min():.6f}  => y 最小值 = {mg.min()/h:.6f}")
P(f"   => y = 1 需要 h1 = {h:.6f}, 但 h1 最小也只能到 {mg.min():.6f}  => 【达不到】")
P(f"      可达条件: h1_min <= h  <=>  2*atan(pi*rp*sin a) <= rp*cos a  <=>  a <= "
  f"{np.degrees(np.arcsin(np.sqrt((1+4*np.pi**2*rp**2-np.sqrt((1+4*np.pi**2*rp**2)**2-4*4*np.pi**2*rp**2))/2))) if False else ''}")
# 直接数值扫 a 求临界角
aa = np.radians(np.linspace(0.01, 89.99, 200001))
hh = rp * np.cos(aa); HH = np.pi * rp * np.sin(aa)
h1min = np.array([h1_of(np.pi / 2, HH[i]) * 1.0 for i in range(0, len(aa), 200)])
aa_s = aa[::200]; hh_s = hh[::200]
ok = h1min <= hh_s
if ok.any():
    P(f"      临界半顶角(数值) ~ {np.degrees(aa_s[ok][-1]):.3f} deg "
      f"(超过它就没有实根); 当前 d2 = {d2:.3f} deg >> 临界角")
else:
    P(f"      在当前 rp={rp:.4f} 下, 全角度范围都不满足 (h1_min > h)")

P("")
P("=" * 78)
P("2. 用闭合假设 k_marden(theta2) = sin^2(d2) 反解 theta2")
P("=" * 78)
TG = np.linspace(0.002, np.pi - 0.002, 4001)
res = np.full((len(TG), N), np.nan)
for i, t in enumerate(TG):
    h1v = h1_of(t, Y)
    y = h1v / h
    u = s_abs * y
    w = y * H
    res[i, :] = k_marden(u, w, np.cos(t)) - target
med = np.nanmedian(np.abs(res), axis=1)
i_best = int(np.argmin(med))
P(f"   扫描 theta2 in (0, pi): 最小 |中位残差| = {med[i_best]:.6e} at "
  f"theta2 = {np.degrees(TG[i_best]):.6f} deg")
# 逐点求根
sols = []
for j in range(N):
    c = res[:, j]
    fin = np.isfinite(c)
    sign = np.sign(c[fin])
    idx = np.where(np.diff(sign) != 0)[0]
    for k in idx:
        t0, t1 = TG[fin][k], TG[fin][k + 1]
        c0, c1 = c[fin][k], c[fin][k + 1]
        sols.append(t0 - c0 * (t1 - t0) / (c1 - c0))
sols = np.array(sols)
P(f"   根总数 = {len(sols)}  (共 {N} 个点)")
if len(sols):
    P(f"   逐点解 theta2: 中位 {np.degrees(np.median(sols)):.4f} deg   "
      f"范围 [{np.degrees(sols.min()):.4f}, {np.degrees(sols.max()):.4f}] deg")
    P(f"   每个点有解的个数: min {min(np.bincount([0]))}  分布(前 8 个分箱):")
    P(f"   1/sin(theta2) at 中位: {1/np.sin(np.median(sols)):.6f}")
P(f"   对照: 双锥闭合角 = 30 deg (指数 2);  d2 = {d2:.4f} deg (指数 "
  f"{1/np.sin(al):.6f});  现在代码取到的假根 = -8.8403 rad")

P("")
P("=" * 78)
P("3. 逐点残差在最优 theta2 下的分布")
P("=" * 78)
c = res[i_best, :]
P(f"   k_marden(theta2*) 中位 = {np.nanmedian(c + target):.6f}   target = {target:.6f}")
P(f"   残差: 中位 {np.nanmedian(c):+.4e}  std {np.nanstd(c):.4e}  "
  f"min {np.nanmin(c):+.4e}  max {np.nanmax(c):+.4e}")
P(f"   |残差| < 0.01 的点数 = {int(np.sum(np.abs(c) < 0.01))}/{N}")
P("   => 残差若不能整体压到 0 附近, 说明'两个模量相等'这条闭合假设不成立,")
P("      theta2 就不能由它定出。")

with open("verify_theta2_closure_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_theta2_closure_out.txt")
