"""
verify_solver_real_roots.py
---------------------------
只看 ComplexAngleSolver 这个函数本身 (不涉及共形映射)。

方程 (C# 原文):
    F(t, a) = 4*atan(pi*sin a / sin t)^2 + 4*pi^2*sin^2(a)*cot^2(t) - cos^2(a)
    Cot(z) = Cos(z)/Sin(z),  Atan = 主值

要回答:
  1. 实轴上到底有没有根?
  2. 为什么 FindSolutions 会返回好几个"虚部 = 0"的值?
  3. 什么条件下才有实根?
"""
import numpy as np
from verify_sjysjy_map import eq, newton, find_solutions, load_points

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
P(f"alpha = d2 = {d2:.6f} deg = {alpha:.6f} rad")
P("F(t) = 4*atan(pi sin a/sin t)^2 + 4 pi^2 sin^2(a) cot^2(t) - cos^2(a)")
P("=" * 78)

P("")
P("1. 实轴上有没有根 ?  (F 以 pi 为周期, cot^2 与 atan^2 都是偶/周期函数)")
P("=" * 78)
ts = np.linspace(1e-7, np.pi - 1e-7, 4000001)
F = 4 * np.arctan(np.pi * np.sin(alpha) / np.sin(ts)) ** 2 \
    + 4 * np.pi ** 2 * np.sin(alpha) ** 2 * (np.cos(ts) / np.sin(ts)) ** 2 \
    - np.cos(alpha) ** 2
i = int(np.argmin(F))
P(f"   min F = {F[i]:+.10f}  at theta = {ts[i]:.10f} rad ({np.degrees(ts[i]):.6f} deg)")
P(f"   解析: cot(pi/2)=0, 所以 min = 4*atan^2(pi sin a) - cos^2 a")
P(f"         = 4*{np.arctan(np.pi*np.sin(alpha)):.10f}^2 - {np.cos(alpha)**2:.10f}"
  f" = {4*np.arctan(np.pi*np.sin(alpha))**2 - np.cos(alpha)**2:+.10f}")
P(f"   => min > 0  =>  【实轴上没有根】" if F[i] > 0 else "   => 有根")

P("")
P("=" * 78)
P("2. FindSolutions 的 8 个猜测各自跑到哪里去了 ?")
P("=" * 78)
guesses = [np.pi / 4 + 0j, np.pi / 2 + 0j, 1j, -1j,
           np.pi / 4 + 1j, np.pi / 4 - 1j, -np.pi / 4 + 0j, -np.pi / 4 + 1j]
P(f"   {'猜测':>18s} {'类型':>6s} -> {'收敛到的 theta':>22s} {'Im':>11s} {'|F|':>11s} 判定")
for g in guesses:
    r = newton(g, alpha)
    res = abs(eq(r, alpha))
    kind = "实" if abs(g.imag) < 1e-12 else "复"
    verdict = "✅ 根" if res < 1e-9 else "❌ 不是根(牛顿卡住)"
    P(f"   {g.real:+.6f}{g.imag:+.4f}i {kind:>6s} -> {r.real:+.10f}{r.imag:+.6e}i "
      f"{r.imag:+11.4e} {res:11.4e}  {verdict}")
P("")
P("   关键: 牛顿法对【实解析】函数保持实轴不变 (f, f' 都实 => 步长 f/f' 实).")
P("   所以三个实数猜测 (pi/4, pi/2, -pi/4) 的迭代【永远在实轴上】,")
P("   而实轴上无根 => 它们只能停在某处; C# NewtonSolve 的原话是")
P("       return theta;   // 返回近似解")
P("   于是返回值虚部【精确为 0】, 但它不是根 —— 虚部为 0 不能当判据, |F| 才是。")
P("   真正的根来自 5 个复数猜测, 是复数: +-pi/2 +- 0.4449722i, |F| ~ 2e-15。")

P("")
P("=" * 78)
P("3. 什么条件下才有实根 ?  min F = 4*atan^2(pi sin a) - cos^2 a <= 0")
P("=" * 78)
def minF(adeg):
    a = np.radians(adeg)
    return 4 * np.arctan(np.pi * np.sin(a)) ** 2 - np.cos(a) ** 2
lo, hi = 0.5, 20.0
for _ in range(200):
    mid = 0.5 * (lo + hi)
    if minF(mid) > 0:
        hi = mid
    else:
        lo = mid
P(f"   临界 alpha* = {0.5*(lo+hi):.6f} deg   (超过它就没有实根)")
P(f"   {'alpha(deg)':>11s} {'min F':>14s} {'有实根?':>9s}")
for ad in (5.0, 8.0, 9.0, 0.5 * (lo + hi), 10.0, 16.0, 30.0, 63.8793):
    P(f"   {ad:11.4f} {minF(ad):+14.6f} {'是' if minF(ad) <= 0 else '否':>9s}")
P("   => 只有 d2 = alpha 小于约 9.6 度时才有实根。")
P("      你当时若是在小 alpha 的合成数据上验证, 那时确实有实根;")
P("      但 d2 = 63.88 度 (本数据) 处于'无实根'区, 返回的实数值都是卡住点。")

P("")
P("=" * 78)
P("4. FindSolutions 现在的筛选条件")
P("=" * 78)
P("   if (Mathf.Abs((float)z.Imaginary) < 1e-6f)  theta2 = (float)z.Real;")
P("   —— 只筛虚部, 从不查 |F| => 必然把上面那三个卡住的实迭代点当成解。")
P("   应改成:  if (|Im| < 1e-6 && |Equation(z, alpha)| < tol)")

with open("verify_solver_real_roots_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_solver_real_roots_out.txt")
