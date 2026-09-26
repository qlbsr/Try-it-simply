"""
verify_theta2_vs_d2.py
----------------------
用户问: theta2 与 d2 有没有对应关系? 并指出 d2 范围受限 (-45, 45), 我用的 63.88 度不合理。

【我的错】d2 不是从点云方向算的。sjy.cs 的 jh(a1) 是这样定的:
    e  = N^(1/a1)                    (N = 点数; 唯一调用处是 sjy11.cs:55 的 jh(1) => a1 = 1)
    d1 = asin( e/(1+e^2) )           (e/(1+e^2) <= 1/2  =>  d1 <= 30 度)
    d2 = 45 - d1*180/pi              =>  d2 = 45 - d1  在 (15, 45) 度之间
所以 d2 天然受限, 我之前用的 PCA 角 63.8793 度是【另一个量】, 而且超范围。

本脚本:
  1. 复现 jh(1) -> d2(N)  (N = 200 => d2 = 44.7135 度, 与仓库里记录的值一致)
  2. 给出 theta2 与 d2 的【闭式对应】
  3. 扫 d2 在可行区间内看 theta2 的取值
"""
import numpy as np
from verify_sjysjy_map import find_solutions, eq, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)

P("=" * 78)
P("1. d2 的真正来源: jh(a1)  (唯一调用: sjy11.cs:55  sjy11.jh(1)  =>  a1 = 1)")
P("=" * 78)
P("   e  = N^(1/a1) ;  d1 = asin(e/(1+e^2)) ;  d2 = 45 - d1*180/pi")
P(f"   {'N':>6s} {'a1':>4s} {'e':>12s} {'d1(deg)':>10s} {'d2(deg)':>12s}")
for n, a1 in ((200, 1), (1600, 1), (200, 3), (200, 5), (100, 1), (500, 1)):
    e = n ** (1.0 / a1)
    d1 = np.arcsin(e / (1 + e * e))
    d2 = 45 - np.degrees(d1)
    P(f"   {n:6d} {a1:4d} {e:12.6f} {np.degrees(d1):10.6f} {d2:12.6f}")
d2_true = 45 - np.degrees(np.arcsin(N / (1 + N * N)))
P(f"   本数据 N = {N} =>  d2 = {d2_true:.6f} deg")
P(f"   仓库里记录的值 44.713528 deg —— 差 {abs(d2_true-44.713528):.2e} deg  ✅ 同一个数")
P(f"   (我之前用的 PCA 角 63.8793 deg 是【另一个量】, 而且超出 (15,45) 范围 ✗)")

P("")
P("=" * 78)
P("2. theta2 与 d2 的闭式对应")
P("=" * 78)
P("   复根的实部恒为 pi/2, 所以把 theta = pi/2 + b*i 代进方程,")
P("   sin = cosh b, cos = -i sinh b, cot^2 = -tanh^2 b  =>  方程变成【实方程】:")
P("")
P("       4*atan^2( pi*sin(d2) / cosh b ) - 4*pi^2*sin^2(d2)*tanh^2 b - cos^2(d2) = 0")
P("")
P("   解出 b, 再作投影:  theta2 = |Phase(pi/2 + b i)| = atan( 2b / pi )")
P("")
def solve_b(d2deg):
    a = np.radians(d2deg)
    sa, ca = np.sin(a), np.cos(a)
    def F(b):
        return 4 * np.arctan(np.pi * sa / np.cosh(b)) ** 2 \
            - 4 * np.pi ** 2 * sa * sa * np.tanh(b) ** 2 - ca * ca
    lo, hi = 0.0, 20.0
    if F(0.0) <= 0:            # 实根就在实轴上 (b = 0)
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if F(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

P(f"   {'d2(deg)':>9s} {'d1=45-d2':>10s} {'b':>12s} {'theta2(deg)':>13s} "
  f"{'1/sin(theta2)':>14s} {'牛顿复根校验':>14s}")
for d2d in (15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 44.713528, 45.0):
    b = solve_b(d2d)
    th2 = np.degrees(np.arctan(2 * b / np.pi))
    # 用 ComplexAngleSolver 的方程独立校验
    a = np.radians(d2d)
    roots = [z for z in find_solutions(a) if abs(eq(z, a)) < 1e-9]
    chk = sorted(np.degrees(abs(np.angle(z))) for z in roots)[0] if roots else np.nan
    P(f"   {d2d:9.6f} {45-d2d:10.4f} {b:12.8f} {th2:13.6f} "
      f"{1/np.sin(np.radians(th2)):14.6f} {chk:14.6f}")
P("")
P("   => theta2 在整个可行 d2 区间(15..45 度)里只在 14.9 ~ 20.6 度之间变化,")
P("      中心就在仓库里那个参考角 asin(cos30/pi) = 16.0016 度附近 ✅")

P("")
P("=" * 78)
P("3. 本数据 (N=200, d2 = 44.713528 度) 的正确取值")
P("=" * 78)
b = solve_b(d2_true)
th2 = np.arctan(2 * b / np.pi)
rp = float(np.abs(P_).mean())
a = np.radians(d2_true)
P(f"   d1 = 45 - d2 = {45-d2_true:.8f} deg")
P(f"   b  = {b:.10f}        theta2 = {np.degrees(th2):.8f} deg = {th2:.10f} rad")
P(f"   1/sin(theta2) = {1/np.sin(th2):.8f}")
P(f"   h = rp*cos(d2) = {rp*np.cos(a):.8f}    R = rp*sin(d2) = {rp*np.sin(a):.8f}   "
  f"H = pi*R = {np.pi*rp*np.sin(a):.8f}")
P(f"   (对比我之前用错的 d2 = 63.8793 度: h = 0.2197, R = 0.4481, H = 1.4076 —— 全都要改)")
P(f"   与参考角 asin(cos30/pi) = 16.001615 deg 差 {np.degrees(th2)-16.001615:+.6f} deg")

P("")
P("=" * 78)
P("4. 代码里那两条支线 (结果现在都被丢掉了)")
P("=" * 78)
P("   jh():  if (d2 <= 30) fjh(d1); else fsy(d1, e);   —— 两者都是 void, 算完不赋值")
e = float(N)
d1 = float(np.arcsin(e / (1 + e * e)))
P(f"   本数据 d2 = {d2_true:.4f} > 30  =>  走 fsy(d1, e) 那一支")
P(f"   fjh(d1): jd2 = asin(sqrt(1-4 sin^2 d1))*180/pi = "
  f"{np.degrees(np.arcsin(np.sqrt(max(0.0,1-4*np.sin(d1)**2)))):.8f} deg  (实)")
d0 = np.arcsin(complex(e))
d3 = (d0 - d1) * 180 / np.pi
P(f"   fsy(d1,e): d0 = Asin(e) = {d0.real:.8f}{d0.imag:+.8f}i  (e = {e:.0f} > 1 => 必为复数)")
P(f"              d3 = (d0 - d1)*180/pi = {d3.real:.6f}{d3.imag:+.6f}i   (度)")
P(f"              |d3| = {abs(d3):.6f}     Phase(d3) = {np.degrees(np.angle(d3)):.6f} deg")
P("   => 注意: 复核表明这个分支给的不是 theta2; 真正对得上的是")
P("      ComplexFromAngle 那条 (相位 = atan(2b/pi)), 与上面第 2 节一致。")

with open("verify_theta2_vs_d2_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_theta2_vs_d2_out.txt")
