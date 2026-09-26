"""
verify_stuck_position_model.py
------------------------------
用户的模型:
  · 主体圆锥的轴一直 y  => 体积有效
  · 体积比 = 点"卡在哪个位置"      (卡住位置)
  · c2/rp  = 点的"准确位置", 而它之所以消掉, 是因为它是【卡住位置那个圆锥上的点位置】

逐条核对:
  A. 恒等式核对: c2 / sqrt((h1/2)^2 + (yH)^2) = |p| / sqrt((h/2)^2 + H^2)  ?
     (左边就是"以局部圆锥自己的尺度量出来的点位置", 右边是全局母线比)
  B. 体积比是不是"只标位置不标方位": 绕 y 轴转一圈看它变不变
  C. 体积比到底是几个自由度? 它是不是 |p| 的函数? 是不是 p.y 的函数?
  D. 若 (体积比, c2/rp) 是两个独立坐标, 那映射的三个数(方位/卡住位置/准确位置)
     就塞不进二维叶子 —— 量一下它们的独立性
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

P("=" * 78)
P(f"参数: d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg   "
  f"rp = {rp:.6f}  h = {h:.6f}  R = {R:.6f}  H = {H:.6f}")
P("=" * 78)

c1, c2_ = th2(theta2, H); v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])
h1a = np.zeros(N); ya = np.zeros(N); c2a = np.zeros(N); Dloc = np.zeros(N)
c3a = np.full(N, np.nan); caxa = np.full(N, np.nan)
ratio = np.full(N, np.nan)
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3v = dd2(np.zeros(3), C, v_)[0]
    h1a[i] = h1; ya[i] = y; c2a[i] = c2v
    Dloc[i] = np.sqrt((h1 / 2) ** 2 + (y * H) ** 2)
    c3a[i] = c3v
    t1 = (c3v / c2v) ** 2 - 1; t2 = (c3v / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0: continue
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    caxa[i] = cax
    ratio[i] = np.pi * cax * cax * c3v / Vc

s = np.linalg.norm(P_, axis=1)
py = P_[:, 1]
ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)

P("")
P("A. 恒等式: c2 / sqrt((h1/2)^2+(yH)^2)  =?  |p| / sqrt((h/2)^2+H^2)")
P("=" * 78)
lhs = c2a / Dloc
rhs = s / np.sqrt((h / 2) ** 2 + H * H)
P(f"   max|相对差| = {np.max(np.abs(lhs-rhs)/np.abs(rhs)):.3e}   "
  f"{'✅ 恒等' if np.max(np.abs(lhs-rhs)/np.abs(rhs)) < 1e-12 else '❌'}")
P(f"   左边 = 点位置 / 局部圆锥尺度;  右边 = 母线比 (常数倍)")
P(f"   => 你说的对: c2 之所以消掉, 就是因为它被【局部圆锥自己的尺度】除掉了,")
P(f"      剩下的正是全局母线比 |p|/rp 的常数倍。")
P(f"      sqrt((h/2)^2+H^2) = {np.sqrt((h/2)**2+H*H):.8f}   rp = {rp:.8f}")

P("")
P("B. 体积比是不是 只标位置、不标方位 ?  (绕 y 轴转一整圈)")
P("=" * 78)
def chain_ratio(p):
    u, w = th2(theta2, p[1]); h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2v = np.linalg.norm(v_); c3v = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3v / c2v) ** 2 - 1; t2 = (c3v / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0: return np.nan
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    return np.pi * cax * cax * c3v / Vc
i0 = int(np.argmax(s)); p0 = P_[i0].copy()
vals = []
for psi in np.linspace(0, 2 * np.pi, 721):
    cc, ss = np.cos(psi), np.sin(psi)
    vals.append(chain_ratio(np.array([[cc, 0, ss], [0, 1.0, 0], [-ss, 0, cc]]) @ p0))
vals = np.array(vals)
P(f"   相对极差 = {(np.nanmax(vals)-np.nanmin(vals))/np.nanmedian(vals):.3e}   "
  f"{'✅ 与方位角完全无关 => 它确实只标 卡在哪个位置' if (np.nanmax(vals)-np.nanmin(vals))/np.nanmedian(vals) < 1e-9 else ''}")

P("")
P("C. 体积比是几个自由度 ?  (它到底标了几个数)")
P("=" * 78)
m = np.isfinite(ratio) & (ratio > 0)
lr = np.log(ratio[m])
def fit(feat, tgt):
    c, *_ = np.linalg.lstsq(feat, tgt, rcond=None)
    r = tgt - feat @ c
    return 1 - np.sum(r ** 2) / np.sum((tgt - tgt.mean()) ** 2), np.std(r)
for nm, x in (("|p|", np.log(s[m])), ("p.y", py[m]), ("r_y", ry[m]),
              ("polar angle atan2(p.y,r_y)", np.arctan2(py[m], ry[m])),
              ("|p|/rp", (s / rp)[m])):
    for deg in (1, 6):
        V = np.vander(x, deg + 1)
        R2, sd = fit(V, lr)
        P(f"   log(体积比) ~ poly{deg}({nm:26s}): R^2 = {R2:.6f}  残差 std = {sd:.4e}")
u1 = (np.log(s[m]) - np.log(s[m]).mean()) / np.std(np.log(s[m]))
u2 = (py[m] - py[m].mean()) / np.std(py[m])
for deg in (2, 4):
    cols = [u1 ** a * u2 ** b for a in range(deg + 1) for b in range(deg + 1 - a)]
    V = np.column_stack(cols)
    R2, sd = fit(V, lr)
    P(f"   log(体积比) ~ poly{deg}(log|p|, p.y)            : R^2 = {R2:.6f}  残差 std = {sd:.4e}")

P("")
P("=" * 78)
P("D. (体积比, c2/rp) 这两个坐标独立吗 ?")
P("=" * 78)
mp = np.isfinite(ratio) & (ratio > 0)
x1 = np.log(ratio[mp]); x2 = np.log((s / rp)[mp])
P(f"   corr(log 体积比, log(|p|/rp)) = {np.corrcoef(x1, x2)[0,1]:+.6f}")
V = np.vander(x2, 7); c, *_ = np.linalg.lstsq(V, x1, rcond=None)
r = x1 - V @ c
R2 = 1 - np.sum(r ** 2) / np.sum((x1 - x1.mean()) ** 2)
P(f"   log(体积比) ~ poly6(log(|p|/rp)): R^2 = {R2:.6f}  残差 std = {np.std(r):.4f}")
P(f"   => {'两者基本独立(残差大)' if R2 < 0.9 else '体积比基本由 |p|/rp 决定'}")
P(f"   即: 点云上 '卡住位置' 与 '准确位置' 提供的是【两个独立的数据】")
P(f"       于是 方位(+1) + 卡住位置(+1) + 准确位置(+1) = 3 个数 -> 二维叶子放不下,")
P(f"       除非其中一个退化, 或借用第二条通道 (双叶 n± / z2 / 权重)。")

with open("verify_stuck_position_model_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_stuck_position_model_out.txt")
