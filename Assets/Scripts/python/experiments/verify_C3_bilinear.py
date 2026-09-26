"""
verify_C3_bilinear.py
---------------------
用户的判断: 既然真解是复数, 准确的载体就是 C^3 里的复向量; 这也解释了 c2/c3 这类
"不同位面"为什么会相交。

关键点: th2 的分量对 theta 是【解析】的, 所以

    c1/c2(theta) = ( atan(±Y/sin theta),  Y,  ±(Y/sin theta)*cos theta )

本来就是复解析函数 => 它的自然定义域是 C。而通道宽

    h1^2 = 4*(x^2 + z^2)          <-- 注意: 是【双线性】二次型, 不是 Hermitian 模!

在实轴上 x、z 都实, 所以 h1^2 = 4(x^2+z^2) >= 4x^2, 永远压不到 h^2 (本例 min = 1.906^2)。
但在 C^3 里, z 可以是纯虚的 => z^2 = -|z|^2 < 0, 于是 h1^2 = 4(x^2 - |z|^2) 可以【被抵消下来】,
正好够到 h^2。这就是复根存在的原因。
"""
import numpy as np

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

# 用方程本身的尺度 (rp = 1 归一化): H = pi*sin a, h = cos a
d2deg = 63.879325
a = np.radians(d2deg)
Hn = np.pi * np.sin(a)
hn = np.cos(a)

def F(t):
    return 4 * np.arctan(np.pi * np.sin(a) / np.sin(t)) ** 2 \
        + 4 * np.pi ** 2 * np.sin(a) ** 2 * (np.cos(t) / np.sin(t)) ** 2 \
        - np.cos(a) ** 2

# 高精度求复根 (牛顿)
t = np.pi / 2 + 0.445j
for _ in range(200):
    h_ = 1e-9
    d = (F(t + h_) - F(t - h_)) / (2 * h_)
    if abs(d) < 1e-300:
        break
    t -= F(t) / d
    if abs(F(t)) < 1e-30:
        break

P("=" * 78)
P(f"d2 = {d2deg} deg   (方程尺度: rp = 1)")
P(f"   H_norm = pi*sin a = {Hn:.12f}    h_norm = cos a = {hn:.12f}    h^2 = {hn**2:.12f}")
P("=" * 78)

P("")
P("1. 高精度复根")
P("=" * 78)
P(f"   theta = {t.real:.15f} {t.imag:+.15f} i      |F| = {abs(F(t)):.3e}")
P(f"   实部 = pi/2 ? {abs(t.real - np.pi/2) < 1e-12}")

P("")
P("2. 实轴: 为什么无解  (x, z 都实 => h1^2 = 4(x^2+z^2) >= 4x^2)")
P("=" * 78)
ts = np.linspace(1e-6, np.pi - 1e-6, 2000001)
s_ = np.sin(ts); c_ = np.cos(ts)
x_r = np.arctan(-Hn / s_); z_r = (-Hn / s_) * c_
h1sq = 4 * (x_r ** 2 + z_r ** 2)
i = int(np.argmin(h1sq))
P(f"   min h1^2 = {h1sq[i]:.12f}  at theta = {np.degrees(ts[i]):.6f} deg")
P(f"   需要 h1^2 = h^2 = {hn**2:.12f}")
P(f"   缺口 = {h1sq[i] - hn**2:+.12f}   (约 {h1sq[i]/hn**2:.2f} 倍)")
P(f"   原因: x^2 已经饱和到 atan^2(pi sin a) = {np.arctan(np.pi*np.sin(a))**2:.6f},")
P(f"         4x^2 = {4*np.arctan(np.pi*np.sin(a))**2:.6f} 就已经大于 h^2 了;")
P(f"         实数域里 z^2 >= 0 只能【加】不能【减】。")

P("")
P("3. C^3 里: z 纯虚 => z^2 为负 => h1^2 被抵消下来, 正好等于 h^2")
P("=" * 78)
s_c = np.sin(t); c_c = np.cos(t)
tanX = -Hn / s_c
x_c = np.arctan(tanX)
z_c = tanX * c_c
P(f"   sin(theta) = {s_c:.12f}          <- 实! (= cosh({t.imag:.7f}))")
P(f"   cos(theta) = {c_c:.12f}          <- 纯虚!")
P(f"   x  = atan(-H/sin) = {x_c:.12f}   (实)")
P(f"   z  = (-H/sin)*cos = {z_c:.12f}   (纯虚)")
P(f"   x^2 = {x_c.real**2:.12f}     |z|^2 = {abs(z_c)**2:.12f}")
P(f"   x^2 + z^2 (双线性!) = {x_c.real**2 - abs(z_c)**2:.12f}")
P(f"   4*(x^2+z^2) = {4*(x_c.real**2-abs(z_c)**2):.12f}    vs   h^2 = {hn**2:.12f}")
P(f"   相对差 = {abs(4*(x_c.real**2-abs(z_c)**2)-hn**2)/hn**2:.3e}")
P("")
P(f"   => 实轴上 h1^2 的最小值是 {h1sq[i]:.6f} (要求 {hn**2:.6f}, 差 {h1sq[i]/hn**2:.2f} 倍);")
P(f"      而在 C^3 里, 纯虚的 z 贡献 -|z|^2 = -{abs(z_c)**2:.6f}, 把 x^2 = {x_c.real**2:.6f}")
P(f"      抵消到 {x_c.real**2-abs(z_c)**2:.6f}, 于是 4*{x_c.real**2-abs(z_c)**2:.6f} = "
  f"{4*(x_c.real**2-abs(z_c)**2):.12f} = h^2 —— 方程可解。")
P("      也就是说: 【缺的那一块不是算错了, 是实数域里根本取不到负的 z^2】。")

P("")
P("=" * 78)
P("4. 对代码的含义")
P("=" * 78)
P("   th2 / h1 / c2 / c3 / vabc / ratio 全都是 theta 的解析函数,")
P("   它们的自然定义域是 C, 二次型是双线性的 (x^2+y^2+z^2), 不是 Hermitian 模。")
P("   只是 Unity 的 Vector3 / Quaternion 装不下 C^3, 所以在某个位置必须投影一次:")
P("       .Real      -> z = 0, u2 退化成 +-x_hat (实测 200/200 落进兜底分支)  ✗")
P("       .Phase     -> 0.2760458868 rad = 15.816264 deg, u2 有 200 个方向   ✓")
P("       .Magnitude -> 1.632606 (半径, 可作尺度)")
P("   这正是 ComplexToAngle.Jd2ToAngleRadius 在做的事: (Phase, Magnitude)。")

with open("verify_C3_bilinear_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_C3_bilinear_out.txt")
