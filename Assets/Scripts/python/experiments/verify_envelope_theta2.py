"""
verify_envelope_theta2.py
-------------------------
用户: ComplexAngleSolver 实际是"造一个包络体把双锥包进去, 再输出一个角度"。

把 th2 的曲面拆开看 (这是关键):
    c1(Y) = ( atan(Y/sin t),  Y,  (Y/sin t)*cos t )
          = ( atan(Y/sin t),  Y,  Y*cot t )
    也就是:  z 分量【严格线性】 = Y*cot t ;   x 分量【饱和】, Y->inf 时 x -> pi/2

原方程 F(t) = h1(t, pi sin a)^2 - cos^2 a = 0
    <=>  sqrt( atan(X)^2 + (X cos t)^2 ) = cos a / 2 ,  X = pi sin a / sin t
    <=>  半通道宽 = h/2, 也就是 【sqrt(x^2 + z^2) = h/2】  —— 把饱和的 x 也算进去了

问题就在这: x = atan(Y/sin t) 最大只能到 pi/2 = 1.5708, 而 h/2 = 0.1099 (本例),
所以要求 sqrt(x^2+z^2) = 0.1099 时 x 已经超标 => 永远无解 (最小 y = 8.676)。

包络条件应该只用【线性那一项】:
    让曲面在高度 H 处的 z 坐标等于锥的半径 h/2   <=>   H*cot t = h/2
    =>  cot t = h/(2H)   =>   t_env = atan2(2H, h) = 90deg - fzj
这永远有解, 而且正是"以 y 轴为轴、在高度 H 处半径 h/2 的包络柱面与双锥相切"。
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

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
fzj = float(np.arctan2(0.5 * h, H))

P("=" * 78)
P(f"d2 = {d2:.6f} deg   rp = {rp:.6f}   h = {h:.6f}   H = {H:.6f}   h/2 = {h/2:.6f}")
P("=" * 78)

P("")
P("1. th2 曲面拆解 (x 饱和, z 线性)")
P("=" * 78)
for tdeg in (30.0, 60.0, 85.5377):
    t = np.radians(tdeg)
    Ys = np.array([0.1, 1.0, 10.0, 1000.0]) * H
    x = np.arctan(Ys / np.sin(t)); z = Ys / np.tan(t)
    P(f"   t = {tdeg:8.4f} deg :  x = atan(Y/sin t) -> {np.round(x,4)}   (上限 pi/2 = "
      f"{np.pi/2:.4f})")
    P(f"   {'':17s}  z = Y*cot t      -> {np.round(z,4)}")
P(f"   本例需要 sqrt(x^2+z^2) = h/2 = {h/2:.6f}, 但 x 单独就有 sat 上限 pi/2 = {np.pi/2:.4f}")
P(f"   (注意: 在单位化(rp=1)的方程里, 对应量是 cos a/2 = {np.cos(al)/2:.6f})")

P("")
P("2. 修正后的包络条件: 只用线性项  H*cot t = h/2")
P("=" * 78)
t_env = float(np.arctan2(2.0 * H, h))
P(f"   t_env = atan2(2H, h) = {t_env:.10f} rad = {np.degrees(t_env):.6f} deg")
P(f"   与 fzj 的关系: fzj = atan2(h/2, H) = {np.degrees(fzj):.6f} deg  =>  "
  f"t_env = 90 - fzj = {90-np.degrees(fzj):.6f} deg   "
  f"差 {abs(np.degrees(t_env)-(90-np.degrees(fzj))):.2e} deg")
P(f"   校验: H*cot(t_env) = {H/np.tan(t_env):.10f}   h/2 = {h/2:.10f}   "
  f"相对差 {abs(H/np.tan(t_env)-h/2)/(h/2):.3e}")
P(f"   共形指数 1/sin(t_env) = {1/np.sin(t_env):.6f}")
P(f"   原方程在该角度下的残差 F = h1^2 - h^2 = "
  f"{(2*np.sqrt(np.arctan(H/np.sin(t_env))**2+(H/np.tan(t_env))**2))**2 - h*h:+.6f}")
P(f"   (残差全部来自饱和的 x 项: x = atan(H/sin t_e) = {np.arctan(H/np.sin(t_env)):.6f})")

P("")
P("3. 这个包络条件对任意 d2 都有解吗 ?")
P("=" * 78)
P(f"   {'d2(deg)':>9s} {'h':>9s} {'H':>9s} {'t_env(deg)':>11s} {'1/sin':>9s} {'cos(t_env)':>11s}")
for dd in (5.0, 16.0, 30.0, 45.0, 63.8793, 75.0, 85.0):
    ad = np.radians(dd)
    hh = rp * np.cos(ad); HH = np.pi * rp * np.sin(ad)
    te = float(np.arctan2(2 * HH, hh))
    P(f"   {dd:9.4f} {hh:9.6f} {HH:9.6f} {np.degrees(te):11.6f} {1/np.sin(te):9.6f} "
      f"{np.cos(te):11.6f}")
P("   => 全程有解, 且 t_env 随 d2 单调变化 (不是常数) —— 这正是'角度由数据定出'该有的样子。")

P("")
P("=" * 78)
P("4. theta2 = t_env 时的实际表现")
P("=" * 78)
def chain(th):
    up = np.array([0.0, 1.0, 0.0])
    c1, c2 = th2(th, H); v3 = (c1 - c2); v3 = v3 / np.linalg.norm(v3)
    rat = np.full(N, np.nan); u2s = np.zeros((N, 3)); fb = 0
    for i in range(N):
        u, w = th2(th, P_[i][1])
        h1 = np.linalg.norm(u - w); y = h1 / h
        Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
        u2 = (u - w); u2 = u2 / np.linalg.norm(u2); u2s[i] = u2
        if np.linalg.norm(np.cross(v3, u2)) < 1e-12:
            fb += 1
        q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y)
        C = np.array([0.0, y * H, 0.0])
        c2_ = np.linalg.norm(v_); c3_ = dd2(np.zeros(3), C, v_)[0]
        t1 = (c3_ / c2_) ** 2 - 1; t2 = (c3_ / h1) ** 2 - 1
        if t1 < 0 or t2 < 0 or Vc <= 0:
            continue
        cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
        rat[i] = np.pi * cax * cax * c3_ / Vc
    return rat, v3, u2s, fb
for nm, th in (("t_env = 85.5377deg", t_env), ("30deg (双锥闭合)", np.radians(30.0)),
               ("-8.8403rad (旧的假根)", -8.8402679430)):
    rat, v3, u2s, fb = chain(th)
    nu2 = len(np.unique(np.round(u2s, 8), axis=0))
    P(f"   theta2 = {nm:22s}: v3 = {np.round(v3,6)}   u2 方向数 {nu2}   兜底点数 {fb}")
    P(f"   {'':32s} ratio 范围 [{np.nanmin(rat):.4f}, {np.nanmax(rat):.4f}]  "
      f"中位 {np.nanmedian(rat):.4f}   有效 {int(np.isfinite(rat).sum())}/{N}")

with open("verify_envelope_theta2_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_envelope_theta2_out.txt")
