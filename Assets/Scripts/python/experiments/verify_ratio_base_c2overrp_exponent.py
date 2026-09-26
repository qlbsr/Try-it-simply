"""
verify_ratio_base_c2overrp_exponent.py
--------------------------------------
用户的提议:  rho = (体积比) ^ (c2/rp)
   理由: c2/rp "把所有量都约没了" 所以稳定, 体积比应该站在【母线比例】那个位置。

先核对 c2/rp 到底是什么, 再在锥域网格上算 ①②的诊断量。
对照:
   [0]  rho = (s/rp)^(1/sin a) = (s/rp)^2, phi=t        (共形基准)
   [8]  rho = ratio^(c2/rp)                              (用户的提议)
   [9]  rho = ratio^(s/rp)                               (把指数换成真正的母线比例)
   [10] rho = ratio_med(s)^(s/rp)                        (先把底数沿 theta 抹平, 再让母线比例当指数)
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
c1, c2_ = th2(a, H)
v3 = c1 - c2_; v3 = v3 / np.linalg.norm(v3)
e1 = np.cross(v3, up); e1 = e1 / np.linalg.norm(e1)
e2 = np.cross(v3, e1); e2 = e2 / np.linalg.norm(e2)
D_old = np.sqrt((h * 0.5) ** 2 + (0.0) ** 2)   # 只占位, 后面用 y*H 现算

def chain(p):
    """返回 (ratio, y, c2)"""
    u, w = th2(a, p[1])
    h1 = np.linalg.norm(u - w); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (u - w); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2)
    v_ = q_rot(q, p * y)
    C = np.array([0.0, y * H, 0.0])
    c2 = np.linalg.norm(v_)
    c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    if t1 < 0 or t2 < 0 or Vc <= 0:
        return np.nan, y, c2
    cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
    return np.pi * cax * cax * c3 / Vc, y, c2

smax = float(np.max(np.linalg.norm(P_, axis=1)))
S = np.linspace(0.15 * smax, smax, 61)
T = np.linspace(0.0, 2 * np.pi, 121)
ratio = np.full((len(S), len(T)), np.nan)
yv = np.full((len(S), len(T)), np.nan)
c2v = np.full((len(S), len(T)), np.nan)
for i, s in enumerate(S):
    for j, t in enumerate(T):
        p = s * sa * (np.cos(t) * e1 + np.sin(t) * e2) + s * ca * v3
        r_, y_, c2_ = chain(p)
        ratio[i, j] = r_; yv[i, j] = y_; c2v[i, j] = c2_

SR = S[:, None] / rp                       # 母线比例 |p|/rp
C2R = c2v / rp                             # 用户说的 c2/rp
P("=" * 78)
P("0. c2/rp 到底是什么 ?  (c2 = |p|*y, y = h1(p.y)/h)")
P("=" * 78)
P(f"   |p|/rp            : [{np.nanmin(SR):.4f}, {np.nanmax(SR):.4f}]   <- 母线比例, 与 theta 无关")
P(f"   y = h1/h          : [{np.nanmin(yv):.4f}, {np.nanmax(yv):.4f}]  (锥网格上)")
P(f"   c2/rp = |p|/rp * y : [{np.nanmin(C2R):.4f}, {np.nanmax(C2R):.4f}]"
  f"   <- 带了 y, 所以随 theta 变")
# c2/rp 在同一 s 上随 theta 的散布
sp = np.nanmax(C2R, axis=1) - np.nanmin(C2R, axis=1)
P(f"   同一 s 上 c2/rp 的极差(取中位) = {np.nanmedian(sp):.4f}  "
  f"(相对 {np.nanmedian(sp/np.nanmedian(C2R,axis=1)):.3f})")
P(f"   => c2/rp 并没有'约干净': 它等于 母线比例 x 局部相似因子 y;")
P(f"      真正约干净的是 c2 / sqrt((h1/2)^2+(yH)^2) = |p|/sqrt((h/2)^2+H^2) ∝ |p|,")
P(f"      也就是 c2/(rp*y) = |p|/rp 才是母线比例。")
P(f"   ratio = vabc/Vc    : [{np.nanmin(ratio):.4f}, {np.nanmax(ratio):.4f}]  "
  f"中位 {np.nanmedian(ratio):.4f}")
P("=" * 78)

def diag(rho, phi, tag):
    ds = S[1] - S[0]; dt = T[1] - T[0]
    W = rho * np.exp(1j * phi)
    nbad = int(np.sum(~np.isfinite(W)))
    Wt = (np.roll(W, -1, axis=1) - np.roll(W, 1, axis=1)) / (2 * dt)
    Ws = np.gradient(W, ds, axis=0)
    ii = slice(2, -2); jj = slice(2, -2)
    Wt_ = Wt[ii, jj]; Ws_ = Ws[ii, jj]
    E = np.abs(Wt_) ** 2; G = np.abs(Ws_) ** 2
    F = np.real(Wt_ * np.conj(Ws_))
    gamma = np.degrees(np.arccos(np.clip(F / np.maximum(np.sqrt(E * G), 1e-300), -1, 1)))
    r_of_s = S[ii][:, None] * sa
    iso = (E / r_of_s ** 2) / np.maximum(G, 1e-300)
    ok = np.isfinite(gamma) & np.isfinite(iso)
    rr = rho[np.isfinite(rho)]
    P(f"   {tag}")
    P(f"      rho 范围 [{rr.min():.4e}, {rr.max():.4e}]   非有限 {nbad}/{W.size}")
    if ok.sum() > 10:
        P(f"      gamma 中位 {np.median(gamma[ok]):9.4f} (要 90)   5%/95% "
          f"[{np.percentile(gamma[ok],5):.3f}, {np.percentile(gamma[ok],95):.3f}]")
        P(f"      iso   中位 {np.median(iso[ok]):12.6f} (要 1)    5%/95% "
          f"[{np.percentile(iso[ok],5):.4e}, {np.percentile(iso[ok],95):.4e}]")
    else:
        P("      诊断量几乎全非有限 (溢出)")

Tt = np.tile(T[None, :], (len(S), 1))
P("")
P("[0] 基准  rho = (s/rp)^2")
diag((S[:, None] / rp) ** (1 / sa), Tt, "rho = (s/rp)^2, phi=t")

P("")
P("[8] 你的提议  rho = ratio^(c2/rp)")
diag(ratio ** C2R, Tt, "rho = ratio^(c2/rp), phi=t")

P("")
P("[9] 指数换成真正的母线比例  rho = ratio^(s/rp)")
diag(ratio ** SR, Tt, "rho = ratio^(s/rp), phi=t")

P("")
P("[10] 底数先沿 theta 抹平  rho = ratio_med(s)^(s/rp)")
base_s = np.nanmedian(ratio, axis=1)
P(f"   ratio_med(s) 范围 [{np.nanmin(base_s):.4f}, {np.nanmax(base_s):.4f}]")
diag(base_s[:, None] ** SR, Tt, "rho = ratio_med(s)^(s/rp), phi=t")

P("")
P("=" * 78)
P("结论")
P("=" * 78)
P("  · ① 的唯一要求: rho 与 theta 无关。而 ratio 与 c2/rp 都含 y(p.y)=y(-Rperp sin theta),")
P("    所以只要它们出现在 rho 里(底数或指数都一样), rho_theta != 0, ① 必破。")
P("  · 只有把【表达式里每一个因子】都换成沿 theta 抹平后的子午线剖面, ① 才精确成立")
P("    (见 [10]: gamma 回到 90 度)。")
P("  · ② 再负责标定那条子午线剖面: dln rho/ds = 1/r(s)。锥上唯一解是常数指数 1/sin a = 2,")
P("    非锥域才能让指数随子午线变 —— 那时才轮到'用链去定指数'。")

with open("verify_ratio_base_c2overrp_exponent_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_ratio_base_c2overrp_exponent_out.txt")
