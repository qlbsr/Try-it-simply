"""
verify_th2_complex_theta.py
---------------------------
用户最后一问: 解是复数时, th2 还能不能做 "y 的高值对齐" (两个端点都在 y = H)?

结论先给:
  th2 里 y = H 是【写死】的 (两个 Vector3 的第二分量都是 H), theta 完全不进 y 分量
  => y 对齐这件事与 theta 是实是复【无关】, 永远成立。
  theta 只通过 sinRot / cosRot 进 x 和 z。

  但复数 theta 会让 x、z 变成复数, 而 Vector3 是 float => 必然丢虚部。
  本脚本把三条路线的 (x, y, z) 都算出来对照。
"""
import numpy as np

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

H = 1.407604                    # = pi*rp*sin(d2), 本例
b = 0.4449722                   # 复根的虚部
th_c = np.pi / 2 + 1j * b       # 复数真根
th_phase = 0.2760458868         # 相位折出来的实角 (15.816264 deg)
th_real = np.pi / 2             # 直接取实部
th_old = -8.8402679430          # 旧的卡住点

P("=" * 78)
P(f"H = {H:.6f}   (th2 的两个端点都在 y = H)")
P("=" * 78)

P("")
P("1. 复数根 theta = pi/2 + 0.4449722i 代进 th2 的【复数版】")
P("=" * 78)
s = np.sin(th_c); c = np.cos(th_c)
P(f"   sin(theta) = {s:.10f}      <- 实数! (= cosh(0.4449722) = {np.cosh(b):.10f})")
P(f"   cos(theta) = {c:.10f}      <- 纯虚! (= -i*sinh(0.4449722))")
tx = -H / s
P(f"   tanX = -H/sin = {tx:.10f}   -> x = atan(tanX) = {np.arctan(tx):.10f}  (实)")
P(f"   z_c2 = tanX*cos  = {tx*c:.10f}      (纯虚)")
P(f"   z_c1 = -tanX*cos = {-tx*c:.10f}      (纯虚)")
P(f"   => 复数版的端点:")
P(f"      c1 = ({(-np.arctan(tx)):+.10f}, {H:.6f}, {-tx*c:+.10f})")
P(f"      c2 = ({np.arctan(tx):+.10f}, {H:.6f}, {tx*c:+.10f})")
P(f"   y 分量在两边都是 H = {H:.6f}  => 【y 对齐成立, 与 theta 复数无关】")

P("")
P("=" * 78)
P("2. 但 Vector3 装不下复数 —— 如果直接取实部 (theta = pi/2) 会怎样 ?")
P("=" * 78)
for nm, th in (("复根实部 pi/2", th_real), ("相位 15.816264deg", th_phase),
               ("旧卡住点 -8.8403 rad", th_old)):
    s2 = np.sin(th); c2_ = np.cos(th)
    tx2 = -H / s2
    x2 = np.arctan(tx2)
    xl = np.arctan(H / s2)
    c1 = np.array([xl, H, (H / s2) * c2_])
    c2 = np.array([x2, H, tx2 * c2_])
    u2 = (c1 - c2); n = np.linalg.norm(u2); u2n = u2 / n if n > 0 else u2
    P(f"   theta = {nm:22s} ({np.degrees(th):+9.4f} deg)")
    P(f"      c1 = {np.round(c1,6)}   c2 = {np.round(c2,6)}")
    P(f"      y 分量: {c1[1]:.6f} / {c2[1]:.6f}   -> 都等于 H ? "
      f"{abs(c1[1]-H)<1e-6 and abs(c2[1]-H)<1e-6}")
    P(f"      u2 = normalize(c1-c2) = {np.round(u2n,8)}   |h1| = {n:.6f}")

P("")
P("=" * 78)
P("3. 关键差别: u2 的方向还有没有变化 ?")
P("=" * 78)
def u2_dirs(th, npts=200, seed=0):
    rng = np.random.default_rng(seed)
    Ys = rng.uniform(-1.0, 1.0, npts)
    out = []
    for Y in Ys:
        s2 = np.sin(th); c2_ = np.cos(th)
        x_ = np.arctan(-Y / s2); xl_ = np.arctan(Y / s2)
        c1 = np.array([xl_, Y, (Y / s2) * c2_])
        c2 = np.array([x_, Y, (-Y / s2) * c2_])
        d = c1 - c2
        out.append(d / np.linalg.norm(d))
    return np.array(out)
for nm, th in (("复根实部 pi/2 (=90deg)", th_real), ("相位 15.816deg", th_phase),
               ("旧卡住点 -8.8403 rad", th_old)):
    U = u2_dirs(th)
    nu = len(np.unique(np.round(U, 8), axis=0))
    P(f"   theta = {nm:24s}: 不同 u2 方向数 = {nu:3d} / 200"
      f"   {'← 退化(只有 +-x_hat)' if nu <= 2 else ''}")
P("")
P("   => 取复根的【实部】等于把 theta 当成 90 度: sin=1, cos=0 => u2 = +-x_hat 恒定,")
P("      局部轴不再随高度转动, FromToRotation 会整批落进 180 度兜底分支。")
P("      用 ComplexToAngle 折出的相位 (15.816deg) 则 200 个方向都不同, 非退化。")

with open("verify_th2_complex_theta_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_th2_complex_theta_out.txt")
