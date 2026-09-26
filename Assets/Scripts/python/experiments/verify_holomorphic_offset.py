# -*- coding: utf-8 -*-
"""检验"c2/rp 把 y 消掉 ⇒ 整个过程只是复平面上一个点的偏移"。

1) 那个恒等式到底是什么：
      c2 / sqrt((h1/2)^2 + (yH)^2)  =  |p| / sqrt((h/2)^2 + H^2)
   h1 = y*h、c2 = y*|p|、H 也整体乘 y ⇒ 分母分子都带 y ⇒ 约掉。
   所以它是【齐次性/相似变换】的陈述：逐高度的局部锥只是参考锥的一份缩放拷贝。

2) 相似变换对锥面坐标做了什么：方位角不变（之前实测 max|Δaz| = 8.88e-16 rad），
   归一化径向也不变（就是上面那条恒等式）⇒ 归一化图里点【根本没有动】。

3) 真正的"复平面上的偏移"应该写成什么：锥面本征共形坐标 ζ = τ·e^{i(2π/L)s}，
   任意全纯 f 都共形：ρ = |f(ζ)|，Φ = arg f(ζ)——但两者必须【一起】给出。
   本脚本测三个 f 在锥面上的各向异性，并量 f(ζ)=ζ+c 时 ρ、Φ 的混合程度。
"""
import math
import numpy as np

D2 = 44.7135272767
SINA = math.sin(math.radians(D2))
L = 2 * math.pi * SINA            # 圆底锥的总展开角
KK = 2 * math.pi / L              # = 1/sin d2


def cone(tau, s):
    """s = 展开角坐标 = 方位角·sin a（球面像弧长）；η = τ·e^{i s} 才是共形坐标"""
    th = s / SINA
    r = tau * SINA
    return np.array([r * math.cos(th), tau * math.cos(math.radians(D2)), r * math.sin(th)])


def aniso(fun, tau, s, dt=1e-6):
    ds = dt / max(1e-12, tau * SINA)
    P0, F0 = cone(tau, s), fun(tau, s)
    rs = []
    for dtt, dss in ((dt, 0), (-dt, 0), (0, ds), (0, -ds), (dt, ds), (dt, -ds)):
        P1 = cone(tau + dtt, s + dss)
        F1 = fun(tau + dtt, s + dss)
        dP = float(np.linalg.norm(P1 - P0))
        dF = float(np.linalg.norm(F1 - F0))
        if dP > 1e-15:
            rs.append(dF / dP)
    return max(rs) / min(rs)


def main():
    print("--- 1) 恒等式复核：它是不是在约掉 y ---")
    rng = np.random.default_rng(0)
    h, H = 0.354620, 1.102987          # 参考锥（任意值都行，只要比例一致）
    y = rng.uniform(0.02, 7.0, 2000)
    pm = rng.uniform(0.05, 1.6, 2000)
    h1, c2, Hy = y * h, y * pm, y * H
    lhs = c2 / np.sqrt((h1 / 2) ** 2 + Hy ** 2)
    rhs = pm / np.sqrt((h / 2) ** 2 + H ** 2)
    print("   max|LHS-RHS|/RHS = %.3e（y ∈ [%.3f, %.3f]）" %
          (float(np.abs(lhs / rhs - 1).max()), y.min(), y.max()))
    print("   => 恒等式成立的原因就是分子分母同乘 y；它说明局部锥 = 参考锥 × y（相似）")

    print("\n--- 2) 相似变换把锥面坐标动了吗 ---")
    print("   方位角: 实测 max|Δaz| = 8.882e-16 rad（verify_similarity_angle.py）")
    print("   归一化径向: 上面那条恒等式（y 完全约掉）")
    print("   => 归一化图里点没动：既没有角度偏移，也没有径向偏移")

    print("\n--- 3) 三个全纯 f 在锥面上的各向异性（都应为 1，因为都是全纯）---")
    fs = [
        ("f(ζ)=ζ^{1/sin d2}  幂映射", lambda z: z ** KK),
        ("f(ζ)=ζ             展开图", lambda z: z),
        ("f(ζ)=ζ+0.5         平移(偏移)", lambda z: z + 0.5),
        ("f(ζ)=e^{i0.3}·ζ+0.5 旋转+偏移", lambda z: np.exp(0.3j) * z + 0.5),
    ]
    for nm, f in fs:
        def mk(f=f):
            def g(tau, s):
                w = f(tau * np.exp(1j * s))          # 共形坐标 η = τ·e^{i s}
                return np.array([w.real, w.imag])
            return g
        vals = [aniso(mk(), tau, s) for tau in (0.4, 0.9, 1.4) for s in (0.4, 2.2, 4.6)]
        print("   %-26s 各向异性中位 %.6f" % (nm, float(np.median(vals))))

    print("\n--- 4) f(ζ)=ζ+0.5 时 ρ、Φ 是否还能各管一维 ---")
    taus = np.linspace(0.3, 1.5, 7)
    ss = np.linspace(0.0, 2 * math.pi, 9)
    print("   τ 变化引起的 Φ 变化（度） vs s 变化引起的 ρ 变化（相对）")
    for tau in (0.4, 0.9, 1.4):
        phis = [np.angle(tau * np.exp(1j * s) + 0.5) for s in ss]
        rhos = [abs(tau * np.exp(1j * s) + 0.5) for s in ss]
        print("   τ=%.1f: Φ 随 s 跨 %.2f°，ρ 随 s 跨 %.3f（相对 %.1f%%）" %
              (tau, math.degrees(np.ptp(phis)), np.ptp(rhos), 100 * np.ptp(rhos) / np.mean(rhos)))
    print("   => 平移 f 里 ρ 和 Φ 同时依赖 τ 与 s，不能拆成（ρ 只看半径、Φ 只看角度）")


if __name__ == "__main__":
    main()
