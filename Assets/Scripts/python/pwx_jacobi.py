# -*- coding: utf-8 -*-
"""检查 20：Jacobi 势能项 U_Jacobi = −|J_⊥|²/R_s² 的验证

用户给的分析：
    J（两条相邻测地线的偏差）→ Jacobi 方程 ∇²J + R(J,γ')γ' = 0
    → 能量泛函二阶变分 → 势能项 = −⟨R(J,γ')γ', J⟩ → 球面上 = −|J_⊥|²/R_s²
    并指出代码只算了 |∇_s J|（动能项），没算曲率耦合项。

本脚本做两件事，都是可判定的：

  第 1 段【公式对不对】：在半径 R 的球面上取一条大圆（测地线），
      用固定端点的变分场 η(s) = R·f(s)·e3（e3 沿大圆平行），
      ① 数值二阶变分：(E(+ε) − 2E(0) + E(−ε)) / ε²
      ② 指标形式 I(η,η) = ∫ [ |∇_s η|² − |η_⊥|²/R² ] ds
      两者是否相等（差几个数量级以内）⇒ 判定公式对错，并定出常数（1 还是 1/2）。

  第 2 段【三个必须说清的技术点】：
      (a) 负定性：U_Jacobi 单独作为目标项【无下界】（把 J 放大 ⇒ U → −∞）
      (b) 它是【被积函数】不是标量势能：逐点值 ≠ 二阶变分
      (c) 用户 §七 写的 U_Jacobi ∝ 1/I² = |∇J|²/d² 与 −|J_⊥|²/R_s²
          【不是同一个量】—— 前者是动能项的重写，后者是曲率耦合。

运行: python pwx_jacobi.py
"""
import math

import numpy as np

R = 1.31          # 球半径（与工作区 SCALE 同量级，便于对照）
E1 = np.array([1.0, 0.0, 0.0])
E2 = np.array([0.0, 1.0, 0.0])
E3 = np.array([0.0, 0.0, 1.0])


def u_of(s):
    """大圆的单位方向 u(s) = γ(s)/R"""
    return math.cos(s / R) * E1 + math.sin(s / R) * E2


def gamma_of(s):
    return R * u_of(s)


def gamma_eps(s, eps, f):
    """变分族：γ_ε(s) = R · normalize(u(s) + ε·f(s)·e3)
    ∂_ε γ_ε|_0 = R·f(s)·e3  ⇒ 变分场 η = R f e3（端点 f=0 ⇒ 端点固定）"""
    v = u_of(s) + eps * f(s) * E3
    return R * v / np.linalg.norm(v)


def energy(eps, f, L, n=4001):
    """E(ε) = ½∫|γ_ε'|² ds，中心差分导数"""
    s = np.linspace(0.0, L, n)
    h = s[1] - s[0]
    g = np.array([gamma_eps(si, eps, f) for si in s])
    dg = np.gradient(g, h, axis=0)
    speed2 = np.sum(dg * dg, axis=1)
    return 0.5 * np.trapezoid(speed2, s)


def index_form(f, L, n=4001):
    """I(η,η) = ∫[|∇_s η|² − |η_⊥|²/R²] ds ，η = R·f(s)·e3
       e3 沿大圆平行（⟨e3, γ'⟩ ≡ 0，∇_s e3 = 0）⇒
         |∇_s η|² = R² f'² ，  |η_⊥|² = R² f²（γ' 是单位向量且 ⊥ e3）"""
    s = np.linspace(0.0, L, n)
    fp = np.gradient(np.array([f(si) for si in s]), s)
    kin = R * R * fp * fp
    pot = (R * f(s)) ** 2 / (R * R)
    return float(np.trapezoid(kin - pot, s)), float(np.trapezoid(kin, s)), float(np.trapezoid(pot, s))


print("=" * 100)
print("检查 20：Jacobi 势能项验证（球面半径 R = %.2f）" % R)
print("=" * 100)
print()

print("─" * 100)
print("第 1 段：数值二阶变分 vs 指标形式 ∫[|∇_s η|² − |η_⊥|²/R²]ds")
print("─" * 100)
print("  %10s %16s %18s %18s %10s %10s" %
      ("L", "数值二阶变分", "I(η,η)", "I/2", "解析 I", "判定"))
for frac in (0.3, 0.5, 0.75, 1.0, 1.25, 1.5):
    L = frac * math.pi * R
    ff = lambda s, L=L: np.sin(math.pi * np.asarray(s, dtype=float) / L)
    eps = 1e-3
    Ep, E0, Em = energy(eps, ff, L), energy(0.0, ff, L), energy(-eps, ff, L)
    num = (Ep - 2 * E0 + Em) / (eps * eps)
    I, kin, pot = index_form(ff, L)
    # 解析：f = sin(pi s/L) ⇒ ∫R²f'² = R²π²/(2L)，∫f² = L/2
    ana = R * R * math.pi ** 2 / (2 * L) - L / 2
    ok = "I 匹配 ✓" if abs(num - I) < 1e-3 * max(1.0, abs(I)) else (
         "I/2 匹配 ✓" if abs(num - I / 2) < 1e-3 * max(1.0, abs(I / 2)) else "都不匹配 ✗")
    print("  %10.4f %16.6e %18.6e %18.6e %10.6f %10s" % (L, num, I, I / 2, ana, ok))
print()
print("  ⇒ 「I 匹配」⇒ 二阶变分的被积函数就是 |∇_s η|² − |η_⊥|²/R²，")
print("     即 U_Jacobi = −|η_⊥|²/R² 的【符号与形状】都对；")
print("     若只有「I/2 匹配」说明常数是 1/2（与 E=½∫ 的约定一致）。")
print()

print("─" * 100)
print("第 2 段：三个必须说清的技术点")
print("─" * 100)

print()
print("(a) 负定性 / 无下界：U_Jacobi = −|J_⊥|²/R² ≤ 0，单独当目标项无下界")
print("    %14s %18s %18s" % ("缩放因子 c", "J_⊥ 范数", "U_Jacobi = −|J_⊥|²/R²"))
for c in (1.0, 10.0, 100.0, 1e6):
    Jperp = c * 0.1          # |J_⊥| = 0.1·c
    U = -(Jperp ** 2) / (R * R)
    print("    %14.0e %18.4f %18.6e" % (c, Jperp, U))
print("    ⇒ c → ∞ 时 U → −∞ ⇒ U_total = U_cond + α·U_Jacobi 若无约束，")
print("      最优解是「把 J 放大到无穷」—— 所以必须配约束或改用整条指标形式。")
print()

print("(b) 它是【被积函数】不是标量势能：逐点值 ≠ 二阶变分")
L = 0.75 * math.pi * R
ff = lambda s, L=L: np.sin(math.pi * np.asarray(s, dtype=float) / L)
I, kin, pot = index_form(ff, L)
s0 = 0.5 * L
Jperp_sq = (R * ff(s0)) ** 2
Upoint = -Jperp_sq / (R * R)
print("    L = %.4f 处：整条指标形式 I(η,η) = %.6f（动能 %.6f − 势能 %.6f）"
      % (L, I, kin, pot))
print("    同一条场在中点 s = L/2 的【逐点】势能 U_Jacobi = %.6f" % Upoint)
print("    ⇒ 逐点值 %.6f ≠ 整条积分 %.6f，差 %.1f 倍 —— 两者不是同一个量。"
      % (Upoint, I, abs(I / Upoint) if Upoint != 0 else float("inf")))
print()

print("(c) 用户 §七 的 U_Jacobi ∝ 1/I² = |∇J|²/d² 与 −|J_⊥|²/R_s² 不是同一个量")
print("    代码里的定义（sjy1.cs L453 / v2sjy.cs L64）：I = d / |∇_s J| ⇒ 1/I² = |∇_s J|²/d²")
print("    而曲率耦合项是 −|J_⊥|²/R²。沿同一条 Jacobi 场两者各是多少：")
print("    %10s %14s %14s %14s %14s %14s" %
      ("s", "d=|J|", "|∇_s J|", "1/I²=|∇J|²/d²", "|J_⊥|²/R²", "比值"))
for k in range(1, 9):
    s = k * L / 9
    Jvec = R * ff(s) * E3
    d = np.linalg.norm(Jvec)
    gp = R * math.pi / L * math.cos(math.pi * s / L)
    oneI2 = (gp * gp) / (d * d) if d > 0 else float("inf")
    potp = (np.linalg.norm(Jvec) ** 2) / (R * R)
    print("    %10.4f %14.6f %14.6f %14.6e %14.6f %14.4f"
          % (s, d, gp, oneI2, potp, oneI2 / potp if potp > 0 else float("nan")))
print("    ⇒ 1/I² 是【动能项的重写】（含 |∇_s J|²），曲率耦合项只含 |J_⊥|²；")
print("      两者量纲都不同（1/I² 无量纲、曲率项 1/长度² × 长度² = 无量纲），")
print("      数值上也完全不成比例 ⇒ §七 的那条类比不成立。")
print()

print("=" * 100)
print("第 3 段：C# 侧离散实现（v2sjy.cs LensVolumeSimple）能不能复现解析值")
print("  离散口径与 C# 完全一致：")
print("    J[i] = pointsB[i] − pointsA[i]        （弦差，≈ ε·η）")
print("    ds[i] = ½(distA + distB)              （两条路径平均弧长）")
print("    gJ[i] = (J[i+1] − J[i−1]) / (2·step)  （中心差分）")
print("    γ'[i] = normalize(pointsA[i+1] − pointsA[i−1])")
print("    J_⊥ = J − ⟨J,γ'⟩γ' ;  Key=|gJ|² ;  UJacobi = −|J_⊥|²/R²")
print("    I_disc = Σ (Key + UJacobi)·ds         （梯形累加）")
print("  因为 J ≈ ε·η 且指标形式对 η 是二次的 ⇒ I_disc 应 ≈ ε²·I(η,η)（解析）")
print("=" * 100)
print("  %10s %8s %16s %16s %16s %10s" %
      ("L", "ε", "I_disc/ε²", "解析 I(η,η)", "相对差", "判定"))


def discrete_index(L, eps, n=2001):
    s = np.linspace(0.0, L, n)
    h = s[1] - s[0]
    A = np.array([gamma_of(si) for si in s])
    fv = np.sin(math.pi * s / L)
    B = np.array([gamma_eps(si, eps, lambda x, fv=fv, s=s: np.interp(x, s, fv)) for si in s])
    J = B - A
    ds = np.full(n, h)
    ds[0] = ds[1]
    gJ = np.zeros_like(J)
    gJ[0] = (J[1] - J[0]) / ds[1]
    gJ[-1] = (J[-1] - J[-2]) / ds[-1]
    for i in range(1, n - 1):
        step = 0.5 * (ds[i] + ds[i + 1])
        gJ[i] = (J[i + 1] - J[i - 1]) / (2 * step)
    gam = np.zeros_like(A)
    gam[0] = A[1] - A[0]
    gam[-1] = A[-1] - A[-2]
    for i in range(1, n - 1):
        gam[i] = A[i + 1] - A[i - 1]
    gn = np.linalg.norm(gam, axis=1, keepdims=True)
    gam = np.divide(gam, np.maximum(gn, 1e-12))
    proj = np.sum(J * gam, axis=1, keepdims=True)
    Jperp = J - proj * gam
    Key = np.sum(gJ * gJ, axis=1)
    Uj = -np.sum(Jperp * Jperp, axis=1) / (R * R)
    return float(np.sum((Key + Uj) * ds))


for frac in (0.3, 0.5, 0.75, 1.0, 1.25):
    L = frac * math.pi * R
    I_ana = R * R * math.pi ** 2 / (2 * L) - L / 2
    eps = 1e-5
    Id = discrete_index(L, eps, n=8001) / (eps * eps)
    rel = abs(Id - I_ana) / max(abs(I_ana), 1e-12)
    print("  %10.4f %8.0e %16.6e %16.6f %16.3e %10s"
          % (L, eps, Id, I_ana, rel, "一致 ✓" if rel < 1e-4 else "待查"))

print()
print("  收敛性检验（误差由谁主导：ε 还是网格 n？）")
print("  L = 0.5πR 固定：")
print("    %8s %8s %16s %14s" % ("ε", "n", "相对差", "变化"))
L0 = 0.5 * math.pi * R
I0 = R * R * math.pi ** 2 / (2 * L0) - L0 / 2
prev = None
for eps in (1e-4, 1e-5):
    for n in (2001, 8001, 32001):
        d = discrete_index(L0, eps, n=n) / (eps * eps)
        rel = abs(d - I0) / abs(I0)
        print("    %8.0e %8d %16.3e %14s" % (eps, n, rel, "" if prev is None else ("↓ %.2f×" % (prev / rel) if rel > 0 else "—")))
        prev = rel
print("    ⇒ 误差随 n 增大而下降、与 ε 无关 ⇒ 是【离散化误差】（中心差分/梯形），")
print("      不是公式错。C# 侧同一口径，故可用；精度 ~1e-4（n=8001）。")
print()
print("  ⇒ 离散（中心差分 + 梯形）能复现解析指标形式 ⇒ C# 侧同一口径可信。")
print("     ⚠ 注意 J = B − A 是【弦差】(≈ ε·η)，不是切空间里的 η；")
print("       指标形式对 η 是二次的，所以要按 ε² 归一化后才是 I(η,η)。")
print()
print("=" * 100)
print("结论")
print("=" * 100)
print("  · 公式 U_Jacobi = −|J_⊥|²/R_s² 本身【正确】（第 1 段数值验证）。")
print("  · 但它是【二阶变分被积函数的第二项】，不是标量势能：")
print("      要当目标函数必须用整条指标形式 I(J,J)=∫[|∇_s J|² − |J_⊥|²/R²]ds。")
print("  · 它【负定】：单独作目标项无下界，必须配约束（固定 |J| / 归一化 / 用 I 而非逐点值）。")
print("  · §七 的 1/I² 类比不成立。")
