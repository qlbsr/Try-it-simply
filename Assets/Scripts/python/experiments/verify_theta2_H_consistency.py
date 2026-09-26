"""
verify_theta2_H_consistency.py
------------------------------
用户的问题: 取 theta2 = 30° 之后, H 就不相等了。

要分清楚三件事:
  (1) 代码里 H = pi*rp*sin(d2) —— 由 d2 生成, 与 theta2 无关 => 改 theta2 不动 H 的值。
  (2) 但"锥参数 (h,R,H) 应当由半顶角生成"这句话要求 h=rp cos(t), R=rp sin(t), H=pi*R
      —— 也就是 (h,R,H) 与 theta2 必须用同一个角。现在一个来自 d2, 一个来自求解器 => 不自洽。
  (3) 本来想用那条方程把这个不自洽锁死, 但它有没有解? 两个版本都查:
        (a) 代码原式 :  h1(theta, pi*sin(a)) = cos(a)   (a = d2)
        (b) 自洽版本 :  h1(theta, pi*sin(t)) = cos(t)   (两边同一个角 t)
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

def h1_of(t, yv):
    st = np.sin(t); ct = np.cos(t)
    return 2.0 * np.sqrt(np.arctan(yv / st) ** 2 + (yv / st * ct) ** 2)

P("=" * 78)
P(f"d2 = {d2:.6f} deg   rp = {rp:.6f}")
P("=" * 78)

P("")
P("(a) 代码原式 (a = d2 固定): h1(theta, pi*sin(d2)) = cos(d2) ?")
P("=" * 78)
h_ = rp * np.cos(al); H_ = np.pi * rp * np.sin(al); hh = h_
ts = np.linspace(1e-4, np.pi - 1e-4, 200001)
v = h1_of(ts, np.pi * rp * np.sin(al)) - rp * np.cos(al)
P(f"   h = {h_:.6f}   H = {H_:.6f}")
P(f"   左边 h1 范围 [{h1_of(ts, H_).min():.6f}, +inf), 右边 = {h_:.6f}")
P(f"   => 最小比值 y = {h1_of(ts, H_).min()/h_:.6f}  (要 1)  => 无解")

P("")
P("=" * 78)
P("(b) 自洽版本: h1(t, pi*sin t) = cos t ?   化简后左边 = 2*sqrt(atan(pi)^2 + pi^2 cos^2 t)")
P("=" * 78)
lhs = 2 * np.sqrt(np.arctan(np.pi) ** 2 + np.pi ** 2 * np.cos(ts) ** 2)
rhs = np.cos(ts)
P(f"   左边最小值 = {lhs.min():.6f}  (在 t = 90 deg)")
P(f"   右边最大值 = 1.000000")
P(f"   => 左边 > 右边 恒成立, 最小余量 = {lhs.min()-1:.6f}  => 自洽版本【也无解】")
P(f"   (注: 2*atan(pi) = {2*np.arctan(np.pi):.6f} 就是左边的下界)")

P("")
P("=" * 78)
P("(A)/(B) 两种锥定义下, 各量怎么变  (theta2 = 30 deg)")
P("=" * 78)
t30 = np.radians(30.0)
# (A) 锥由 d2 生成 (现状)
hA = rp * np.cos(al); HA = np.pi * rp * np.sin(al)
# (B) 锥由 theta2 生成
hB = rp * np.cos(t30); HB = np.pi * rp * np.sin(t30)
for nm, hh_, HH_ in (("(A) h,R,H <- d2", hA, HA), ("(B) h,R,H <- theta2=30", hB, HB)):
    c1, c2 = th2(t30, HH_)
    v3 = (c1 - c2); v3 = v3 / np.linalg.norm(v3)
    P(f"   {nm}:  h = {hh_:.6f}   R = {HH_/np.pi:.6f}   H = {HH_:.6f}")
    P(f"        参考通道 h1(30deg, H) = {h1_of(t30, HH_):.6f}   y_ref = h1/h = "
      f"{h1_of(t30, HH_)/hh_:.6f}")
    P(f"        v3 = {np.round(v3,6)}   (v3.y = {v3[1]:.1e})")
    ang = np.degrees(np.arccos(np.clip(np.abs(P_ @ v3) / np.linalg.norm(P_, axis=1), -1, 1)))
    P(f"        点与 v3 轴夹角: 中位 {np.median(ang):.3f} deg  范围 [{ang.min():.3f}, {ang.max():.3f}]")

P("")
P("=" * 78)
P("(B) 下逐点的 ratio = vabc/Vc 会不会变 ?")
P("=" * 78)
def chain_ratio(th, HH_, hh_):
    up = np.array([0.0, 1.0, 0.0])
    c1, c2 = th2(th, HH_); v3 = (c1 - c2); v3 = v3 / np.linalg.norm(v3)
    out = np.full(N, np.nan)
    for i in range(N):
        u, w = th2(th, P_[i][1])
        h1 = np.linalg.norm(u - w); y = h1 / hh_
        Vc = y ** 3 * (1 / 3) * np.pi * HH_ * 0.25 * hh_ * hh_
        u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
        q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y)
        C = np.array([0.0, y * HH_, 0.0])
        c2_ = np.linalg.norm(v_); c3_ = dd2(np.zeros(3), C, v_)[0]
        t1 = (c3_ / c2_) ** 2 - 1; t2 = (c3_ / h1) ** 2 - 1
        if t1 < 0 or t2 < 0 or Vc <= 0:
            continue
        cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
        out[i] = np.pi * cax * cax * c3_ / Vc
    return out
rA = chain_ratio(t30, HA, hA)
rB = chain_ratio(t30, HB, hB)
P(f"   (A) ratio 范围 [{np.nanmin(rA):.4f}, {np.nanmax(rA):.4f}]  中位 {np.nanmedian(rA):.4f}")
P(f"   (B) ratio 范围 [{np.nanmin(rB):.4f}, {np.nanmax(rB):.4f}]  中位 {np.nanmedian(rB):.4f}")
ok = np.isfinite(rA) & np.isfinite(rB)
P(f"   两种定义下 ratio 的相对差: 中位 {np.median(np.abs(rA[ok]-rB[ok])/rA[ok]):.4f}  "
  f"max {np.max(np.abs(rA[ok]-rB[ok])/rA[ok]):.4f}")
P(f"   有效点数 A {int(np.isfinite(rA).sum())} / B {int(np.isfinite(rB).sum())} (共 {N})")
P("")
P("   注: 之前证明的 'ratio 与 theta2 无关' 是【在 H 固定(=由 d2 生成)的前提下】成立:")
P("       H 一变, ratio 就变。所以 (A)->(B) 会真的改掉整张映射, 不只是改角度。")

with open("verify_theta2_H_consistency_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_theta2_H_consistency_out.txt")
