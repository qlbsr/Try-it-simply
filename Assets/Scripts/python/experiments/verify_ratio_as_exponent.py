"""
verify_ratio_as_exponent.py
---------------------------
用户的意思:  rho = (|p|/rp) ^ (体积比)   —— 底数是干净的共形底数, 体积比当【指数】。

在锥域 (t, s) 上算 E/F/G, 诊断量:
    gamma = 像平面里 dW/dt 与 dW/ds 的夹角 (要 90 度)      -> ① 破了多少
    iso   = (E/r^2)/G                                   (要 1)      -> ② 破了多少
    (phi = t 时 E = rho^2, G = rho_s^2, 所以 iso = (1/(r*dln rho/ds))^2, iso=1 <=> dln rho/ds = 1/r)

另外三个对照写法:
    [5] rho = (s/rp)^ratio                       (原样: 体积比当指数)
    [6] rho = (s/rp)^(2*ratio/median)            (把指数整体标定到中位 2)
    [7] rho = (s/rp)^m(s), m(s) = median_t ratio (先把指数沿方位角抹平)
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

ADEG = 30.0
a = np.radians(ADEG); sa, ca = np.sin(a), np.cos(a)
up = np.array([0.0, 1.0, 0.0])
c1, c2 = th2(a, H)
v3 = c1 - c2; v3 = v3 / np.linalg.norm(v3)
e1 = np.cross(v3, up); e1 = e1 / np.linalg.norm(e1)
e2 = np.cross(v3, e1); e2 = e2 / np.linalg.norm(e2)

def chain_ratio(p):
    u, w = th2(a, p[1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2)
    v_ = q_rot(q, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2_ = np.linalg.norm(v_); c3_ = dd2(np.zeros(3), C, v_)[0]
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
        p = s * sa * (np.cos(t) * e1 + np.sin(t) * e2) + s * ca * v3
        ratio[i, j] = chain_ratio(p)

P("=" * 78)
P(f"域 = 锥(半顶角 {ADEG:g} deg), grid {len(S)}x{len(T)}, 链失效 {int(np.sum(~np.isfinite(ratio)))} 点")
P(f"ratio = vabc/Vc : [{np.nanmin(ratio):.4f}, {np.nanmax(ratio):.4f}]   "
  f"中位 {np.nanmedian(ratio):.4f}")
P(f"|p|/rp = s/rp  : [{S[0]/rp:.4f}, {S[-1]/rp:.4f}]")
P(f"共形需要的指数(锥上唯一解) = 1/sin(a) = {1/sa:.6f}  (常数)")
P("=" * 78)

def diagnostics(rho, phi, tag):
    ds = S[1] - S[0]; dt = T[1] - T[0]
    W = rho * np.exp(1j * phi)
    nbad = int(np.sum(~np.isfinite(W)))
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
    ok = np.isfinite(gamma) & np.isfinite(iso)
    rr = rho[np.isfinite(rho)]
    P(f"   {tag}")
    P(f"      rho 范围 = [{rr.min():.6e}, {rr.max():.6e}]   非有限(W) {nbad}/{W.size}")
    if ok.sum():
        P(f"      gamma 中位 {np.median(gamma[ok]):9.4f} deg (要 90)   "
          f"5%/95% [{np.percentile(gamma[ok],5):.3f}, {np.percentile(gamma[ok],95):.3f}]")
        P(f"      iso   中位 {np.median(iso[ok]):12.6f}     (要 1)    "
          f"5%/95% [{np.percentile(iso[ok],5):.4f}, {np.percentile(iso[ok],95):.4f}]")
    else:
        P("      诊断量全非有限 (溢出)")

Tt = np.tile(T[None, :], (len(S), 1))
P("")
P("=" * 78)
P("[0] 对照  rho = (s/rp)^(1/sin a) = (s/rp)^2,  phi = t")
P("=" * 78)
diagnostics((S[:, None] / rp) ** (1 / sa), Tt, "rho = (s/rp)^2, phi = t")

P("")
P("=" * 78)
P("[5] rho = (s/rp)^(体积比),  phi = t      <-- 你说的这个")
P("=" * 78)
diagnostics((S[:, None] / rp) ** ratio, Tt, "rho = (s/rp)^ratio, phi = t")

P("")
P("=" * 78)
P("[6] rho = (s/rp)^(2*ratio/median(ratio)),  phi = t   (指数整体标定到中位=2)")
P("=" * 78)
med = np.nanmedian(ratio)
diagnostics((S[:, None] / rp) ** (2.0 * ratio / med), Tt,
            f"rho = (s/rp)^(2*ratio/{med:.1f}), phi = t")

P("")
P("=" * 78)
P("[7] rho = (s/rp)^m(s),  m(s) = median_t ratio(s,·),  phi = t   (指数先沿方位角抹平)")
P("=" * 78)
m_of_s = np.nanmedian(ratio, axis=1)
P(f"   m(s) 范围 = [{np.nanmin(m_of_s):.4f}, {np.nanmax(m_of_s):.4f}]   "
  f"中位 {np.nanmedian(m_of_s):.4f}   (共形要的常数是 {1/sa:.4f})")
diagnostics((S[:, None] / rp) ** m_of_s[:, None], Tt, "rho = (s/rp)^m(s), phi = t")
P(f"   => 指数一旦只依赖子午线 s, gamma 立刻回到 90 度(①精确成立),")
P(f"      而 iso 仍不等于 1, 因为 ② 要求 dln rho/ds = 1/r, 也就是指数必须是常数 1/sin a")
P(f"      (锥上这个常数是唯一解; 非锥域才会允许指数随子午线变)。")

P("")
P("=" * 78)
P("附: 溢出检查")
P("=" * 78)
worst = np.nanmax(ratio) * np.log(S[-1] / rp)
P(f"   最大指数 x 最大对数底 = {np.nanmax(ratio):.2f} * ln({S[-1]/rp:.4f}) = {worst:.1f}")
P(f"   double 上限 ln ~ 709.8, float 上限 ln ~ 88.7")
P(f"   => 用 double 也 {'会溢出' if worst > 709.8 else '不溢出'}, 用 float 必然溢出")

with open("verify_ratio_as_exponent_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_ratio_as_exponent_out.txt")
