"""
verify_c2rp_role.py
-------------------
用户追问: 那 c2/rp 呢? 不用吗? 不用怎么确认"准确位置"?

要点: 体积比 q 与 c2/rp (即 |p|/rp) 是"卡住位置"与"准确位置"——它们到底独立不独立?
      如果固定 q 时 |p|/rp 还在变, 那 c2/rp 就是 q 给不了的那一维 => 必须用。

再核对一件事: 若把 rho 取成 c2/rp 这一支(|p| 的单调函数), ② 能不能成立?
  ②: d ln rho/ds = +-1/r(s)。锥上 r(s)=s*sin a, rho ∝ s
      => 1/s = 1/(s sin a)  =>  sin a = 1  (只有域是"平"的才行)
  所以 |p|/rp 这一支天生只适配平域 —— 这是它"退化"的准确含义。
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
Dloc_const = float(np.sqrt((h / 2) ** 2 + H * H))

c1, c2_ = th2(theta2, H); v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
q = np.full(N, np.nan); c2v_arr = np.full(N, np.nan); Dloc = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    qq = q_from_to(v3, u2); v_ = q_rot(qq, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3v = dd2(np.zeros(3), C, v_)[0]
    c2v_arr[i] = c2v
    Dloc[i] = np.sqrt((h1 / 2) ** 2 + (y * H) ** 2)
    t1 = (c3v / c2v) ** 2 - 1; t2 = (c3v / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0: continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    q[i] = np.pi * cax * cax * c3v / Vc

s = np.linalg.norm(P_, axis=1)
pos = s / rp                       # c2/rp 的常数倍 = 全局母线比  (准确位置)
acc = c2v_arr / Dloc               # = |p| / sqrt((h/2)^2+H^2)  (同一个东西)
P("=" * 78)
P(f"d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg")
P(f"sqrt((h/2)^2+H^2) = {Dloc_const:.8f}   rp = {rp:.8f}")
P("=" * 78)

P("")
P("0. 先确认 '准确位置' 这个量就是 c2/D_local = |p|/D (常数倍)")
P("=" * 78)
mm = np.isfinite(acc) & np.isfinite(pos)
P(f"   max| acc/(pos) - rp/D | = "
  f"{np.max(np.abs(acc[mm]/pos[mm] - rp/Dloc_const)):.3e}   "
  f"(rp/D = {rp/Dloc_const:.8f})")

P("")
P("=" * 78)
P("1. 关键: 固定【卡住位置 q】时, 【准确位置 |p|/rp】还在不在变 ?")
P("=" * 78)
m = np.isfinite(q) & (q > 0) & np.isfinite(pos)
lq = np.log(q[m]); lp = np.log(pos[m])
nb_ = 24
edges = np.linspace(lq.min(), lq.max(), nb_ + 1)
idx = np.clip(np.digitize(lq, edges) - 1, 0, nb_ - 1)
spr = []
for b in range(nb_):
    sel = idx == b
    if sel.sum() < 3: continue
    a_ = lp[sel]
    spr.append((np.percentile(a_, 75) - np.percentile(a_, 25)) / np.median(a_))
spr = np.array(spr)
P(f"   按 log q 分 {nb_} 档, 档内 log(|p|/rp) 的相对 IQR:")
P(f"      中位 {np.median(spr):.4f}   最大 {np.max(spr):.4f}   "
  f"=> {'c2/rp 在同一个 q 上变化明显, 它确实带 q 没有的信息' if np.median(spr) > 0.05 else '基本被 q 决定'}")
# 反向: 固定 |p|/rp 时 q 的散布
edges2 = np.linspace(lp.min(), lp.max(), nb_ + 1)
idx2 = np.clip(np.digitize(lp, edges2) - 1, 0, nb_ - 1)
spr2 = []
for b in range(nb_):
    sel = idx2 == b
    if sel.sum() < 3: continue
    a_ = lq[sel]
    spr2.append((np.percentile(a_, 75) - np.percentile(a_, 25)) / np.median(a_))
spr2 = np.array(spr2)
P(f"   反方向: 固定 log(|p|/rp) 时, 档内 log q 的相对 IQR:")
P(f"      中位 {np.median(spr2):.4f}   最大 {np.max(spr2):.4f}")

P("")
P("=" * 78)
P("2. 两者的整体关系")
P("=" * 78)
P(f"   corr(log q, log(|p|/rp)) = {np.corrcoef(lq, lp)[0,1]:+.6f}")
for deg in (1, 6):
    V = np.vander(lp, deg + 1)
    c, *_ = np.linalg.lstsq(V, lq, rcond=None)
    r = lq - V @ c
    R2 = 1 - np.sum(r ** 2) / np.sum((lq - lq.mean()) ** 2)
    P(f"   log q ~ poly{deg}(log|p|/rp):  R^2 = {R2:.6f}   残差 std = {np.std(r):.4f}")
P("   => 残差就是'同样的准确位置, 卡住位置不同'的那部分 —— 也就是两个坐标各自的信息")

P("")
P("=" * 78)
P("3. 若把 rho 取成 c2/rp 这一支, ② 能成立吗 ?")
P("=" * 78)
P("   ② (锥域):  rho = C*|p|^(1/sin a), 而 c2/rp 一支给的是 rho ∝ |p|^1")
P(f"   需要的指数 1/sin(d2) = {1/np.sin(alpha):.4f},  1/sin(theta2) = {1/np.sin(theta2):.4f}")
P("   => 只有指数 = 1 才成立, 即 sin a = 1 (a = 90 deg): 域退化成平面。")
P("   => 这就是'|p|/rp 这一支天生只适配平域'的意思; 非平域里 ② 必然不成立。")
P("   (在 y 旋转面读法里同样: d ln rho/ds = 1/r_y, 而 rho ∝ |p| 只在直线母线上才是解)")

P("")
P("=" * 78)
P("4. 于是三个数怎么分配")
P("=" * 78)
P("   方位 theta      -> 叶平面的角 phi          (① 靠它精确成立, 实测 1.9e-15)")
P("   卡住位置 q      -> 叶平面的半径 rho        (② 靠它成立: rho = C*exp(+-∫dq/A))")
P("   准确位置 c2/rp  -> 第三条通道 (双叶 n± / z2 / 权重)")
P("   理由: (q, c2/rp) 在点云上是【两个独立坐标】(见第 1 节的档内散布),")
P("         而叶平面只有二维 —— 第三个必须外挂。")
P("   反过来: 若坚持 rho 用 c2/rp(准确位置), 那 ② 就不成立(第 3 节),")
P("         除非把域定成平面, 或把 q 外挂。")

with open("verify_c2rp_role_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_c2rp_role_out.txt")
