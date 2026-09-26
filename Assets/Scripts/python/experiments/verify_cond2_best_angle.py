"""
verify_cond2_best_angle.py
--------------------------
问: 有没有一个角度能让判据②  E/G = r^2(s) 成立 ?

域 = 双锥(轴 v3, 半顶角 theta2):  r(s) = s*sin(theta2),  s = |p| (母线长)
②  <=>  rho = C*|p|^(1/sin theta2)     (严格恒等, 不是"平均斜率")

两种用法:
  (耦合)  rho = ratio^(1/sin theta2)   <-- Option B 原意
        => 1/sin theta2 两边约掉 => ② 退化成  ratio ∝ |p| (斜率恰好 1), 与角度无关
  (解耦)  rho = ratio^k,  theta2 另选
        => 只能配平均斜率: sin theta2 = 1/(k * slope)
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
th = np.radians(30.0)                      # ratio 与 theta2 无关, 取哪个都行(非退化即可)
a1, b1 = th2(th, H); v3 = a1 - b1; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])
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
m = np.isfinite(ratio)
u = np.log(np.linalg.norm(P_, axis=1)); L = np.log(ratio)

P("=" * 78)
P("0. 先把 ratio 的性质量清楚  (ratio = vabc/Vc, 与 theta2 无关)")
P("=" * 78)
V1 = np.vander(u[m], 2)
c1, *_ = np.linalg.lstsq(V1, L[m], rcond=None)
res1 = L[m] - V1 @ c1
r2_1 = 1 - np.sum(res1 ** 2) / np.sum((L[m] - L[m].mean()) ** 2)
V6 = np.vander(u[m], 7)
c6, *_ = np.linalg.lstsq(V6, L[m], rcond=None)
res6 = L[m] - V6 @ c6
r2_6 = 1 - np.sum(res6 ** 2) / np.sum((L[m] - L[m].mean()) ** 2)
P(f"  log(ratio) ~ poly1(log|p|): 斜率 a = {c1[0]:.6f}   R^2 = {r2_1:.6f}   "
  f"残差 std = {np.std(res1):.4e}")
P(f"  log(ratio) ~ poly6(log|p|):                          R^2 = {r2_6:.6f}   "
  f"残差 std = {np.std(res6):.4e}")
P(f"  => 第一道门: ratio 连 |p| 的纯函数都不是 (poly6 也只到 {r2_6:.3f})")

Q = L - u
P(f"  Q := log(ratio) - log|p| :  mean {Q[m].mean():+.4f}  std {Q[m].std():.4f}  "
  f"min {Q[m].min():+.4f}  max {Q[m].max():+.4f}")
P(f"  (② 在耦合写法下要求 Q == const, 实际跨度 {Q[m].max()-Q[m].min():.4f})")

P("")
P("=" * 78)
P("1. 耦合写法  rho = ratio^(1/sin theta2)  —— 有没有角度能救 ?")
P("=" * 78)
P("   ② 要求 rho = C*|p|^(1/sin t2). 代入 rho = ratio^(1/sin t2):")
P("      (1/sin t2)*log ratio = (1/sin t2)*log|p| + C")
P("   => 两边 (1/sin t2) 直接约掉  =>  条件与 theta2 完全无关, 只能是  log ratio = log|p| + C")
P(f"   实测: 斜率 {c1[0]:.6f} (要求 1.000000), R^2 {r2_1:.6f}, 残差 std {np.std(res1):.4e}")
P(f"   => 【不存在这样的角度】。θ2 在这个条件里被约掉了, 改角度改不动它。")
P(f"      等价说法: 映射的实际径向幂次是 |p|^({c1[0]:.4f}/sin t2), 比要求的 |p|^(1/sin t2) 大了 "
  f"{c1[0]:.4f} 倍, 而且带 {np.std(res1):.3f} 的散布。")

P("")
P("=" * 78)
P("2. 解耦写法  rho = ratio^k (theta2 另选)  —— 只能配平均斜率")
P("=" * 78)
P("   要求 k*a = 1/sin t2  =>  sin t2 = 1/(k*a)")
P(f"   {'k':>8s} {'要求 1/sin t2':>14s} {'theta2 (deg)':>14s} {'孪生角(180-t)':>14s} "
  f"{'rho 范围':>22s} {'残差 std(k*sigma)':>16s}")
for k in (1.0, 1.3798, 2.0, 3.0, 5.0, 12.8528):
    want = k * c1[0]
    sn = 1.0 / want
    if sn > 1:
        P(f"   {k:8.4f} {want:14.4f}   {'无解 (1/sin>1)':>14s}")
        continue
    t = np.degrees(np.arcsin(sn))
    rho = ratio[m] ** k
    P(f"   {k:8.4f} {want:14.4f} {t:14.4f} {180-t:14.4f} "
      f"[{rho.min():.4e},{rho.max():.4e}] {k*np.std(res1):16.4e}")
P("   => 平均斜率能配上, 但曲线形状配不上: 残差 std 随 k 线性放大,")
P(f"      因为 log ratio 对 log|p| 根本不是直线 (R^2 = {r2_1:.4f})。")

P("")
P("=" * 78)
P("3. 结构结论")
P("=" * 78)
P("   · ② (双锥域) 要求 rho 是 |p| 的【纯幂】—— 一个单项式, 只有 1 个自由度(系数)")
P("   · 所以 ② 与 '让 vabc/Vc 这条椭圆满链携带信息' 在双锥域下【互斥】:")
P("     满足 ② 就等于把 rho 换回 |p|^(1/sin t2), 也就是你已经发现的'退化'。")
P("   · 想两者都要, 只能换域: 绕 y 的旋转面读法下 ② 是 d ln rho/ds = 1/r_y(s),")
P("     不要求幂律 (那条 ODE 的解是 rho = C*exp(±∫ds/r_y)), 链还有机会当修正项。")

with open("verify_cond2_best_angle_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_cond2_best_angle_out.txt")
