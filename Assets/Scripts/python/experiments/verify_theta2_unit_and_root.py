"""
verify_theta2_unit_and_root.py
------------------------------
两个问题:
 A) theta2 到底是度还是弧度? (决定 1/sin(theta2) 怎么写)
 B) theta2 = -8.8403 是不是方程 F(theta)=0 的根?
    C# ComplexAngleSolver.NewtonSolve 在 |df|<1e-14 或 100 次迭代后【照样返回最后的迭代值】
    (注释写着"返回近似解"), 所以"实根"可能是卡住的迭代点。
"""
import numpy as np
from verify_sjysjy_map import eq, find_solutions, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
alpha = np.radians(d2)

P("=" * 78)
P(f"d2 = {d2:.6f} deg = {alpha:.6f} rad")
P("C# 方程: F(theta) = 4*atan(pi*sin(alpha)/sin(theta))^2 + 4pi^2 sin^2(alpha) cot^2(theta) - cos^2(alpha)")
P("C# 调用: ComplexAngleSolver.FindSolutions(alpha),  alpha = d2*Deg2Rad  <-- 传进去的是弧度")
P("        内部用 Complex.Sin(theta) / Complex.Cot(theta)  <-- 也按弧度")
P("        => 解出来的 theta2 单位 = 弧度")
P("=" * 78)

P("")
P("A) 两种单位约定下 sin 与指数")
for th in (-8.8402679430,):
    P(f"   theta2 = {th:+.10f}")
    P(f"     当作弧度: sin(theta2)            = {np.sin(th):+.8f}   1/sin = {1/np.sin(th):+.8f}")
    P(f"     当作度  : sin(theta2*Deg2Rad)    = {np.sin(np.radians(th)):+.8f}   "
      f"1/sin = {1/np.sin(np.radians(th)):+.8f}   <- C# 现在这句")
    P(f"     -8.8403 rad 换算 = {np.degrees(th):+.4f} deg")

P("")
P("B) 实轴上到底有没有根 ?")
ths = np.linspace(1e-6, np.pi - 1e-6, 2000001)
F = np.array([eq(t, alpha) for t in ths])
i = int(np.argmin(F))
P(f"   min F(theta) over (0,pi): F = {F[i]:+.8f}  at theta = {ths[i]:.8f} rad "
  f"({np.degrees(ths[i]):.4f} deg)")
P(f"   最小值 {F[i]:+.6f} > 0  => 实轴上无根" if F[i] > 0 else
  f"   最小值 {F[i]:+.6f} <= 0 => 实轴上有根")
# 更宽的实轴扫描
ths2 = np.linspace(-40.0, 40.0, 4000001)
F2 = np.array([eq(t, alpha) for t in ths2])
j = int(np.argmin(np.abs(F2)))
P(f"   宽扫 theta in [-40,40] rad: min|F| = {abs(F2[j]):.6e} at theta = {ths2[j]:.6f} rad")
P(f"   (注意 F 以 pi 为周期, 所以 -8.84 rad 等价于 {np.degrees(-8.8402679430) % 360 - 360:.4f} deg 那一支)")

P("")
P("C) FindSolutions 实际返回的解 (按 C# 的猜测顺序) 与残差")
sols = find_solutions(alpha)
for z in sols:
    tag = "实根(代码会取它)" if abs(z.imag) < 1e-6 else "复根"
    P(f"   theta = {z.real:+.10f} {z.imag:+.6e} i   |F| = {abs(eq(z, alpha)):.3e}   {tag}")
picked = next((z for z in sols if abs(z.imag) < 1e-6), None)
P(f"   => 代码取的是 theta2 = {picked.real:+.10f} (|F| = {abs(eq(picked, alpha)):.3e} —— "
  f"这不是根, 是牛顿卡住的迭代点)")
real_roots = [z for z in sols if abs(eq(z, alpha)) < 1e-9]
P(f"      真正的解(|F|<1e-9) 是: " + ", ".join(f"{z.real:+.6f}{z.imag:+.6f}i" for z in real_roots))
P(f"      它们的实部 = ±pi/2 = {np.pi/2:.6f}")

P("")
P("D) 共形指数 1/sin(半顶角) 的三个候选")
h_ = float(np.abs(P_).mean())
P(f"   rp = {h_:.6f}")
R_ = h_ * np.sin(alpha); H_ = np.pi * R_; hh = h_ * np.cos(alpha)
fzj = float(np.arctan2(0.5 * hh, H_))
cands = [("当前假实根 -8.8403 rad", -8.8402679430),
         ("真根实部 +pi/2", np.pi / 2),
         ("fzj 兜底角", fzj),
         ("d2 本身", alpha)]
for nm, t in cands:
    s = np.sin(t)
    P(f"   {nm:24s}: theta = {t:+.6f} rad ({np.degrees(t):+8.3f} deg)  sin = {s:+.6f}  "
      f"1/sin = {1/s if abs(s)>1e-12 else float('inf'):+10.6f}")

with open("verify_theta2_unit_and_root_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_theta2_unit_and_root_out.txt")
