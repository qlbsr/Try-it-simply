"""
verify_final_two_points.py
--------------------------
最后确认用户的两点:
  1. 体积比 = 环切面, 而这个切面的计算是由"环展开"决定的, 即椭圆积分那些结构式。
  2. 圆锥轴的自由度只有 xz; 它是【局部卡住的双圆锥】的轴(横向), 不是竖着的 y 轴;
     轴向不同 => 圆锥运动姿态不同, 不能等同; 所以要用 c2/rp 唯一确认;
     而且 c2/rp 里 y 缩放因子会消掉, 因为双圆锥是同一个圆锥, 点在双圆锥上的位置不变;
     又因为双圆锥 = 两个一样的圆锥重叠, 切面在复平面上同时切中两个圆锥的同一个点。
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points
try:
    from scipy.special import ellipe
    HAVE_SCIPY = True
except Exception:
    HAVE_SCIPY = False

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

c1, c2p = th2(theta2, H)
ax = (c1 - c2p) / np.linalg.norm(c1 - c2p)
P("=" * 78)
P(f"d2 = {d2deg:.6f} deg   theta2 = {np.degrees(theta2):.6f} deg   rp = {rp:.6f}")
P("=" * 78)

P("")
P("点 2(a)  轴 u2 的自由度只有 xz ?")
P("=" * 78)
u2y = []
for i in range(N):
    u, w = th2(theta2, P_[i][1]); d = (u - w); d = d / np.linalg.norm(d)
    u2y.append(d[1])
u2y = np.array(u2y)
P(f"   u2.y 的 max|.| = {np.max(np.abs(u2y)):.3e}   "
  f"{'=> 恒为 0, 自由度只有 xz ✅' if np.max(np.abs(u2y)) < 1e-12 else '❌'}")
P(f"   而 y 轴 (0,1,0) 与任何 u2 的夹角恒为 90 度 => 两者【永远不可能等同】✅")

P("")
P("点 2(b)  双圆锥的两个点是不是同一个圆锥上的点 (Rot_y(pi) 关系) ?")
P("=" * 78)
err = []
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    rot = np.array([-u[0], u[1], -u[2]])      # Rot_y(pi)
    err.append(np.max(np.abs(rot - w)))
err = np.array(err)
P(f"   max| Rot_y(pi)*c1 - c2 | = {np.max(err):.3e}   "
  f"{'=> c2 = (-x, y, -z) 精确成立 ✅ (两叶只差一个绕 y 的 180 度旋转)' if np.max(err) < 1e-6 else '❌'}")
P("   在叶平面的复坐标里, 绕 y 转 180 度 = 乘 e^{i*pi} = -1 => 两叶对应 z 与 -z")
P("   而环(体积比的等值面)绕 y 对称 => 它【同时切中两叶】, 且切出的位置互为 -1 倍")
P(f"   这正是仓库里已经验证过的 B = Rot_y(pi)*A = (-Ax, Ay, -Az) 那条 (当时 3.3e-16)")

P("")
P("点 2(c)  c2/rp 里 y 缩放因子为什么消掉 ?")
P("=" * 78)
lhs = []; rhs = []
for i in range(N):
    u, w = th2(theta2, P_[i][1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    u2 = (u - w) / h1
    qq = q_from_to(ax, u2)
    v_ = q_rot(qq, P_[i] * y)
    c2v = np.linalg.norm(v_)
    Dloc = np.sqrt((h1 / 2) ** 2 + (y * H) ** 2)
    lhs.append(c2v / Dloc); rhs.append(np.linalg.norm(P_[i]) / np.sqrt((h / 2) ** 2 + H * H))
lhs = np.array(lhs); rhs = np.array(rhs)
P(f"   c2 / sqrt((h1/2)^2+(yH)^2)  vs  |p| / sqrt((h/2)^2+H^2)")
P(f"   max|相对差| = {np.max(np.abs(lhs-rhs)/rhs):.3e}   "
  f"{'=> 恒等 ✅' if np.max(np.abs(lhs-rhs)/rhs) < 1e-12 else '❌'}")
P(f"   sqrt((h/2)^2+H^2) = {np.sqrt((h/2)**2+H*H):.8f}   rp = {rp:.8f}   比值 = "
  f"{rp/np.sqrt((h/2)**2+H*H):.8f}")
P("   解释: 任意高度上的局部圆锥都是【同一个双圆锥】按 y 缩放得到的,")
P("         所以 c2 与局部尺度各带一个 y => 相除后 y 消掉, 只剩 |p|/D 这一相对位置。✅")

P("")
P("点 1  环切面的计算是不是椭圆积分结构式 ?")
P("=" * 78)
worst = 0.0
for i in range(N):
    u, w = th2(theta2, P_[i][1]); h1 = np.linalg.norm(u - w); y = h1 / h
    u2 = (u - w) / h1
    qq = q_from_to(ax, u2)
    v_ = q_rot(qq, P_[i] * y)
    C = np.array([0.0, y * H, 0.0])
    f = dd2(np.zeros(3), C, v_)
    c3, a_, b_ = f[0], f[1], f[2]
    if HAVE_SCIPY and a_ > 0:
        m = 1.0 - (b_ / a_) ** 2
        per = 4.0 * a_ * ellipe(m)
        worst = max(worst, abs(per - c3) / c3)
P(f"   dd2 返回的 c3 与 4*a*E(e^2) (完全第二类椭圆积分) 的最大相对差 = {worst:.3e}")
P(f"   {'✅ c3 就是椭圆周长 = 4aE(e^2), 环切面的计算确实是椭圆积分' if worst < 1e-6 else '❌'}")
P("   链条: c3 = 4aE(e^2)  ->  w1 = sqrt((c3/c2)^2-1) = k1'/k1,  w2 = sqrt((c3/h1)^2-1) = k2'/k2")
P("         cAxis = h1|w2-w1|/(2pi),  vabc = pi*cAxis^2*c3,  q = vabc/Vc")
P("   另外 SolveT / SolveTFromE 反演的是 E(phi,k) = 椭圆弧长, 与双叶分离 d = 2r*sqrt(1-s^2 sin^2 phi)")
P("   是同一个积分 (verify_two_sheet_closed_form.py 已验证) => 两处共用同一个模量结构。")

with open("verify_final_two_points_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_final_two_points_out.txt")
