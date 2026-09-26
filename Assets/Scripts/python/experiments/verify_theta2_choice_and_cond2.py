"""
verify_theta2_choice_and_cond2.py
---------------------------------
第一步: 从方程的解里挑"合理的弧度"当 theta2。
   方程的实轴最小值在 theta = pi/2 (F = +5.8588 > 0 => 无实根),
   真根是复的 +-pi/2 +- 0.4449722i (|F| = 2.05e-15), 实部都是 pi/2。
   F 以 pi 为周期 => 实轴上最合理的候选就是 theta2 = pi/2 (+ k*pi)。
   这里把它和另外几个候选放一起对比:
       pi/2            (实轴 argmin |F|, 也是真根实部)
       -8.8402679430   (现在代码取到的卡住点, |F| = 80.1)
       +8.8402679430   (同上另一支)
       d2 = 63.8793deg (用户曾说 theta2 与 d2 高度相关)
       fzj = 4.462deg  (兜底角)

第二步: 对每个候选验判据②  E/G = r^2(s)。
   ② 有两种域解释, 两种都算:
   (a) 域 = 双锥(轴 v3, 半顶角 theta2):  r(s) = s*sin(theta2), s = |p| (母线长)
       => ② 等价于 rho 必须是 C*|p|^(1/sin theta2)
          即:  (1) rho 只依赖 |p|;  (2) 幂次正好是 1/sin theta2
   (b) 域 = 绕 y 的旋转面:  r(s) = r_y(s), s = 半平面 (r_y, y) 内弧长
       => ② 等价于沿子午线 d ln rho/ds = 1/r_y
          可检的必要+充分条件: r_y * |grad ln rho| >= 1 (方向选对就能凑出子午线)
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, eq, load_points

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
alpha = np.radians(d2)
h = rp * np.cos(alpha); R = rp * np.sin(alpha); H = np.pi * R
fzj = float(np.arctan2(0.5 * h, H))
up = np.array([0.0, 1.0, 0.0])
s = np.linalg.norm(P_, axis=1)
ry = np.sqrt(P_[:, 0] ** 2 + P_[:, 2] ** 2)
py = P_[:, 1]

P("=" * 78)
P(f"N={N}  rp={rp:.6f}  d2={d2:.6f} deg  h={h:.6f}  H={H:.6f}  fzj={np.degrees(fzj):.4f} deg")
P("=" * 78)

CANDS = [("pi/2 (实轴 argmin|F|)", np.pi / 2),
         ("-8.8402679430 (现在取的)", -8.8402679430),
         ("+8.8402679430", 8.8402679430),
         ("d2 = 63.8793 deg", alpha),
         ("fzj = 4.462 deg", fzj)]

def build(th):
    """复刻 C# 的逐点链, 返回 rho / theta_i / ratio 及其诊断量"""
    a1, b1 = th2(th, H)
    v3 = a1 - b1; v3 = v3 / np.linalg.norm(v3)
    h1 = np.zeros(N); y = np.zeros(N); Vc = np.zeros(N); c2 = np.zeros(N)
    c3 = np.zeros(N); vabc = np.zeros(N); ratio = np.zeros(N)
    thi = np.zeros(N); u2s = np.zeros((N, 3)); bad = 0
    for i in range(N):
        a, b = th2(th, P_[i][1])
        h1[i] = np.linalg.norm(a - b)
        y[i] = h1[i] / h if h != 0 else np.nan
        Vc[i] = y[i] ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
        u2 = (a - b); u2 = u2 / np.linalg.norm(u2) if np.linalg.norm(u2) > 0 else u2
        u2s[i] = u2
        q = q_from_to(v3, u2)
        v_ = q_rot(q, P_[i] * y[i])
        C = np.array([0.0, y[i] * H, 0.0])
        c2[i] = np.linalg.norm(v_)
        c3[i] = dd2(np.zeros(3), C, v_)[0]
        x1 = c3[i] / c2[i] if c2[i] != 0 else np.nan
        x2 = c3[i] / h1[i] if h1[i] != 0 else np.nan
        t1 = x1 * x1 - 1; t2 = x2 * x2 - 1
        if t1 < 0 or t2 < 0 or not np.isfinite(t1) or not np.isfinite(t2):
            bad += 1
            w1 = w2 = np.nan
        else:
            w1 = np.sqrt(t1); w2 = np.sqrt(t2)
        cax = abs(h1[i] * w2 - h1[i] * w1) / (2 * np.pi)
        vabc[i] = np.pi * cax * cax * c3[i]
        ratio[i] = vabc[i] / Vc[i] if Vc[i] != 0 else np.nan
        e1 = np.cross(u2, up); e1 = e1 / np.linalg.norm(e1)
        e2 = np.cross(u2, e1); e2 = e2 / np.linalg.norm(e2)
        prp = v_ - np.dot(v_, u2) * u2
        thi[i] = np.arctan2(np.dot(prp, e2), np.dot(prp, e1))
    return dict(v3=v3, h1=h1, y=y, Vc=Vc, c2=c2, c3=c3, vabc=vabc,
                ratio=ratio, thi=thi, u2=u2s, bad=bad)

P("")
P("=" * 78)
P("第一步: 各候选 theta2")
P("=" * 78)
P(f"  {'候选':26s} {'theta2(rad)':>14s} {'|F|':>10s} {'sin':>10s} {'1/sin':>10s}  u2 唯一方向数  v3")
res = {}
for nm, t in CANDS:
    F = abs(eq(t, alpha)) if abs(t) < 1e4 else np.nan
    sn = np.sin(t)
    dd = build(t)
    u2u = len(np.unique(np.round(dd["u2"], 8), axis=0))
    P(f"  {nm:26s} {t:14.7f} {F:10.3e} {sn:+10.6f} "
      f"{(1/sn if abs(sn)>1e-12 else np.inf):+10.6f}  {u2u:>6d}        {np.round(dd['v3'],6)}")
    res[nm] = (t, sn, dd)

P("")
P("=" * 78)
P("第二步 (a): 域=双锥(轴 v3, 半顶角 theta2), r(s)=s*sin(theta2), s=|p|")
P("   => ② 要求  rho = C*|p|^(1/sin theta2)  =>  log rho 与 log|p| 必须严格线性, 斜率 1/sin theta2")
P("=" * 78)
ls = np.log(s)
def fit(x, yv, deg):
    V = np.vander(x, deg + 1)
    c, *_ = np.linalg.lstsq(V, yv, rcond=None)
    r = yv - V @ c
    r2 = 1 - np.sum(r ** 2) / np.sum((yv - yv.mean()) ** 2)
    return c[0], r2, np.std(r)          # 最高次系数 = 斜率
for nm, (t, sn, dd) in res.items():
    r = dd["ratio"]
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        P(f"  {nm:26s}: ratio 有非正/非有限值, 跳过")
        continue
    lr = np.log(r)
    sl1, r2_1, _ = fit(ls, lr, 1)
    _, r2_6, sd6 = fit(ls, lr, 6)
    want = 1.0 / sn if abs(sn) > 1e-12 else np.nan
    P(f"  {nm:26s}: log(ratio)~poly1(log|p|): 斜率 {sl1:+.4f} R^2 {r2_1:.4f}   "
      f"~poly6: R^2 {r2_6:.4f} (残差 {sd6:.3e})")
    P(f"  {'':26s}  ②要求斜率 = 1/sin = {want:+.4f}  ->  "
      f"{'✅' if abs(sl1-want) < 0.05 and r2_1 > 0.99 else '❌ 差 %.4f, 且线性度 R^2=%.3f' % (sl1-want, r2_1)}")

P("")
P("=" * 78)
P("第二步 (b): 域=绕 y 的旋转面, r(s)=r_y(s), s=(r_y,y) 半平面内弧长")
P("   => ② 要求沿子午线 d ln rho/ds = 1/r_y;  可行当且仅当 r_y*|grad ln rho| >= 1")
P("=" * 78)
sc = np.column_stack([ry / np.std(ry), py / np.std(py)])
dm = np.linalg.norm(sc[:, None, :] - sc[None, :, :], axis=2)
np.fill_diagonal(dm, np.inf)
K = 12
nb = np.argsort(dm, axis=1)[:, :K]
for nm, (t, sn, dd) in res.items():
    r = dd["ratio"]
    if not np.all(np.isfinite(r)) or np.any(r <= 0):
        P(f"  {nm:26s}: ratio 有非正/非有限值, 跳过")
        continue
    lr = np.log(r)
    g = np.zeros((N, 2))
    for i in range(N):
        jj = nb[i]
        X = np.column_stack([np.ones(K), ry[jj] - ry[i], py[jj] - py[i]])
        c, *_ = np.linalg.lstsq(X, lr[jj] - lr[i], rcond=None)
        g[i] = c[1:]
    gm = np.linalg.norm(g, axis=1)
    q_ = ry * gm                     # 量纲: r_y * dln(rho)/ds
    P(f"  {nm:26s}: r_y*|grad ln rho| : min {q_.min():.4f}  中位 {np.median(q_):.4f}  "
      f"max {q_.max():.4f}   (>=1 的点数 {int(np.sum(q_ >= 1))}/{N})")
P("  (若这一列中位数远离 1, 说明 rho 不是任何一条子午线上的共形展平函数)")

P("")
P("=" * 78)
P("第三步: 顺带核对两个结构性事实")
P("=" * 78)
t_mid = res["pi/2 (实轴 argmin|F|)"][2]
P(f"  pi/2 时 u2 的唯一方向数 = "
  f"{len(np.unique(np.round(t_mid['u2'], 8), axis=0))}  (只有 +-x_hat => '轴逐点运动' 消失)")
P(f"  pi/2 时 v3 = {np.round(t_mid['v3'],8)}  (= x_hat, 与数据完全无关)")
# 点云到 v3 锥面的角度分布 (检验"域=双锥"这个前提)
for nm, (t, sn, dd) in list(res.items())[:2]:
    v3 = dd["v3"]
    ang = np.degrees(np.arccos(np.clip(np.abs(P_ @ v3) / s, -1, 1)))
    P(f"  {nm:26s}: 点与 v3 轴夹角(取|.|) min {ang.min():.3f} 中位 {np.median(ang):.3f} "
      f"max {ang.max():.3f} deg   (若点云在锥面上, 这里应该挤在 1~2 个值上)")

with open("verify_theta2_choice_and_cond2_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_theta2_choice_and_cond2_out.txt")
