"""
verify_ratio_as_angle.py
------------------------
问: 把体积比 vabc/Vc 放到【角度项】里会怎样 ?

要在真正的二维域上算导数, 才能谈 ①②。所以先把域定成锥:
   半顶角 a: 由双锥闭合 4*pi*sin a = 2*pi  =>  a = 30 deg
   轴 v3 = normalize(th2(30deg,H)[0] - th2(30deg,H)[1])
   锥面点:  p(s,t) = s*sin(a)*(cos t*e1 + sin t*e2) + s*cos(a)*v3
            (e1 = normalize(cross(v3,up)), e2 = cross(v3,e1) = -y_hat)
   => p.y = -s*sin(a)*sin(t),  |p| = s   (这两条恒等式已实测 2.2e-16)
   域坐标 (t, s);  共形要求:
        ① F = rho_t*rho_s + rho^2*phi_t*phi_s = 0      (两个方向正交)
        ② E/G = r^2(s),  r(s) = s*sin(a)              (两个方向伸缩相等)
   两个可读的诊断量:
        gamma = 像平面里 dW/dt 与 dW/ds 的夹角   (要 90 度)
        iso   = (E/r^2)/G                        (要 1)
   以及: phi 沿 t 转一整圈的变化量 dphi_turn   (必须是 2*pi, 否则叶子有缝/多值)
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
rp = float(np.abs(P_).mean())
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
al = np.radians(d2)
h = rp * np.cos(al); R = rp * np.sin(al); H = np.pi * R

ADEG = 30.0                      # 双锥闭合
a = np.radians(ADEG)
sa, ca = np.sin(a), np.cos(a)
up = np.array([0.0, 1.0, 0.0])
c1, c2 = th2(a, H)
v3 = c1 - c2; v3 = v3 / np.linalg.norm(v3)
e1 = np.cross(v3, up); e1 = e1 / np.linalg.norm(e1)
e2 = np.cross(v3, e1); e2 = e2 / np.linalg.norm(e2)

def cone_pt(s, t):
    return s * sa * (np.cos(t) * e1 + np.sin(t) * e2) + s * ca * v3

def chain_ratio(p):
    """C# 的局部链 -> vabc/Vc (与 theta2 无关, 这里 th 用 a)"""
    yy = p[1]
    u, w = th2(a, yy)
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2)
    v_ = q_rot(q, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2_ = np.linalg.norm(v_)
    c3_ = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3_ / c2_) ** 2 - 1; t2 = (c3_ / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0:
        return np.nan
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    return np.pi * cax * cax * c3_ / Vc

smax = float(np.max(np.linalg.norm(P_, axis=1)))
S = np.linspace(0.15 * smax, smax, 61)
T = np.linspace(0.0, 2 * np.pi, 121)
ratio = np.full((len(S), len(T)), np.nan)
for i, s in enumerate(S):
    for j, t in enumerate(T):
        ratio[i, j] = chain_ratio(cone_pt(s, t))
bad = int(np.sum(~np.isfinite(ratio)))
P("=" * 78)
P(f"域 = 锥(半顶角 {ADEG:g} deg, 轴 v3 = {np.round(v3,6)}), 域坐标 (t, s)")
P(f"grid {len(S)} x {len(T)} = {ratio.size} 点, 链失效 {bad} 点")
P(f"ratio = vabc/Vc : 范围 [{np.nanmin(ratio):.4f}, {np.nanmax(ratio):.4f}]")
P(f"r(s) = s*sin a,  s 范围 [{S[0]:.4f}, {S[-1]:.4f}]")
P("=" * 78)

def diagnostics(rho, phi):
    """在网格上算 E,F,G,gamma,iso,以及 dphi_turn"""
    ds = S[1] - S[0]; dt = T[1] - T[0]
    W = rho * np.exp(1j * phi)
    Wt = (np.roll(W, -1, axis=1) - np.roll(W, 1, axis=1)) / (2 * dt)
    Ws = np.gradient(W, ds, axis=0)
    ii = slice(2, -2); jj = slice(2, -2)
    Wt_ = Wt[ii, jj]; Ws_ = Ws[ii, jj]
    E = np.abs(Wt_) ** 2; G = np.abs(Ws_) ** 2
    F = np.real(Wt_ * np.conj(Ws_))
    cosg = F / np.maximum(np.sqrt(E * G), 1e-300)
    gamma = np.degrees(np.arccos(np.clip(cosg, -1, 1)))
    r_of_s = S[ii][:, None] * sa
    iso = (E / r_of_s ** 2) / np.maximum(G, 1e-300)
    ok = np.isfinite(E) & np.isfinite(G) & (E > 0) & (G > 0)
    return dict(gamma=gamma[ok], iso=iso[ok],
                E=E[ok], G=G[ok], F=F[ok],
                dphi_turn=phi[:, -1] - phi[:, 0])

def show(nm, d, extra=""):
    P(f"   {nm}")
    P(f"      像平面夹角 gamma : 中位 {np.median(d['gamma']):8.4f} deg  "
      f"(要 90)   5%/95% [{np.percentile(d['gamma'],5):.3f}, {np.percentile(d['gamma'],95):.3f}]")
    P(f"      各向同性 iso     : 中位 {np.median(d['iso']):12.6f}  "
      f"(要 1)    5%/95% [{np.percentile(d['iso'],5):.4f}, {np.percentile(d['iso'],95):.4f}]")
    P(f"      phi 转一圈的变化  : [{np.min(d['dphi_turn']):+.6f}, {np.max(d['dphi_turn']):+.6f}]"
      f"   (要 2pi = {2*np.pi:.6f}){extra}")

P("")
P("=" * 78)
P("[0] 对照: Option B  (rho = (s/rp)^(1/sin a), phi = t)  —— 应该完美")
P("=" * 78)
rhoB = (S[:, None] / rp) ** (1.0 / sa)
show("rho = (s/rp)^(1/sin a), phi = t", diagnostics(rhoB, np.tile(T[None, :], (len(S), 1))))

P("")
P("=" * 78)
P("[1] 现在这版: 体积比进【半径】  rho = ratio^2, phi = t")
P("=" * 78)
show("rho = ratio^2, phi = t", diagnostics(ratio ** 2, np.tile(T[None, :], (len(S), 1))))

P("")
P("=" * 78)
P("[2] 体积比进【角度·乘法】  phi = t * ratio, rho = (s/rp)^(1/sin a)")
P("=" * 78)
show("phi = t*ratio (乘性)", diagnostics(rhoB, np.tile(T[None, :], (len(S), 1)) * ratio))
P("      => 转一圈 phi 要变 2*pi*ratio, 而 ratio 在 [4.63, 677.7] 之间逐点变,")
P("         所以叶子平面上有一条【缝合线】: 同一个方向差 2*pi*(ratio-1), 不是 2*pi.")

P("")
P("=" * 78)
P("[3] 体积比进【角度·加法】(老写法)  phi = t + 2*pi*ratio, rho = (s/rp)^(1/sin a)")
P("=" * 78)
show("phi = t + 2pi*ratio (加性)", diagnostics(rhoB, np.tile(T[None, :], (len(S), 1)) + 2 * np.pi * ratio))
P(f"      => 加性保住了单值 (dphi_turn = 2pi), 但 phi 一圈要多绕 "
  f"{2*np.pi*np.nanmedian(ratio):.1f}~{2*np.pi*np.nanmax(ratio):.0f} 弧度,")
P("         角度不再表示方位, 叶片被叠了很多层。")

P("")
P("=" * 78)
P("[4] 加性 + 有界映射 (单值且不过度缠绕)  phi = t + 2*pi*ratio/(1+ratio)")
P("=" * 78)
g = 2 * np.pi * ratio / (1 + ratio)
show("phi = t + 2pi*ratio/(1+ratio)", diagnostics(rhoB, np.tile(T[None, :], (len(S), 1)) + g))
P(f"      有界项范围 [{np.nanmin(g):.4f}, {np.nanmax(g):.4f}] (在 (0,2pi) 内)")

P("")
P("=" * 78)
P("汇总")
P("=" * 78)
P("  gamma 偏离 90 度 = 判据① 破了多少;  iso 偏离 1 = 判据② 破了多少。")
P("  体积比是【逐点形状量】(含 p.y), 无论塞进半径还是角度, 都会带方位角依赖:")
P("    · 塞半径 -> rho_t != 0, ② 与 ① 都受影响 (见 [1])")
P("    · 塞角度·乘性 -> phi_t != 1, ① 与 ② 一起破, 而且叶子出现缝合线 ([2])")
P("    · 塞角度·加性 -> 单值但多绕几千弧度, 角度失去方位含义 ([3])")
P("  真正能保持 ①② 的写法只有: rho = rho(s) 且 phi = t (+常数) —— 也就是体积比")
P("  根本不能进 (rho, phi) 这两个自由度, 只能走第三条通道。")

with open("verify_ratio_as_angle_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_ratio_as_angle_out.txt")
