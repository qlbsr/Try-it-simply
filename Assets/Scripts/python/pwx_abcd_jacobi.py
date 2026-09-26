# -*- coding: utf-8 -*-
"""检查 22：把 Jacobi 势能作为第 4 项接进 totalGrad，看 ABCD 变多少

跑法（真实的二维采样面，不是合成网格）：
    锚点族 a(delta) = normalize(a_in + delta*that) * |a|        delta 取 41 档
    每条弧按归一化弧参数取 33 个点                                s 取 33 档
    => 采样面 (delta, s)，共 41x33 个点，每点都有一个真实的弧对
    在每点上算：
        d = |J|,  g = |dJ/ds|,  I = d/g,  V = I^4 * Phi(g)          ← 代码里的透镜量
        U_Jacobi = -|J_perp|^2/R^2                                  ← 二阶变分的势能项
然后按 ABCD 链走一遍：
    Vn = LogNorm(V)        Wj = LogNorm(|U_Jacobi|)
    z  = delta + i*s                                     （采样面的复坐标）
    H  = w 的二阶导（w = log V，用 grid 上的 numpy 梯度）
    stiff = Vn * 0.5*H*z        AB = 0.5*(dw/du - i*dw/dv)      quat = 0
    totalGrad = 6*(stiff + AB + alpha*Wj)               alpha = 0 就是现状
    FitPolynomial([z, zbar, z^2, zbar^2]) -> A,B,C,D -> tau = (B^2-4AC)/(D^2-4BC)
对比 alpha = 0 / 0.5 / 1 / 2 时的 tau。

⚠ 这是【机制验证】：口径与 sjy.cs 的链一致（同样的 totalGrad 组装、同样的 ABCD 拟合），
   但采样面用的是"锚点扰动 x 弧参数"，不是旧链的 uvs。

运行: python pwx_abcd_jacobi.py
"""
import math
import sys

import numpy as np

sys.path.insert(0, ".")
from pwx_fixed_geom import make_arc                              # noqa: E402
from pwx_lmgd import Q1, Q2, A0, SCALE                            # noqa: E402

ND = 41          # 锚点扰动档数（u 方向）
NS = 33          # 弧参数档数（v 方向）
DMAX = 4e-3 * SCALE

a_raw = np.asarray(A0, float)
q1 = np.asarray(Q1, float)
q2 = np.asarray(Q2, float)

# 平面前提：弧的平面过原点 ⇒ 需要 anchor·(Q1×Q2)=0
n_pl = np.cross(q1, q2)
n_pl = n_pl / np.linalg.norm(n_pl)
a_in = a_raw - float(np.dot(a_raw, n_pl)) * n_pl
a0 = a_in / np.linalg.norm(a_in) * float(np.linalg.norm(a_raw))
th = np.cross(a0, n_pl)
th = th / np.linalg.norm(th)
R_s = float(np.linalg.norm(a0))


def Phi_lens(gv):
    if gv <= 0.0:
        return 1.0
    if gv >= 2.0:
        return 0.0
    al = math.acos(min(1.0, gv * 0.5))
    if al < 0.05:
        return (al ** 5 * (6.4 - (15360.0 / 5040.0) * al * al
                           + (258048.0 / 362880.0) * al ** 4)) / (6.0 * math.pi)
    return (12.0 * al - 8.0 * math.sin(2.0 * al) + math.sin(4.0 * al)) / (6.0 * math.pi)


def arc_of(delta):
    a = a0 + delta * th
    arc = make_arc(a, q1, q2)
    if arc is None:
        return None
    t = np.linspace(0.0, 1.0, NS)
    return np.stack([arc["P"](arc["vA"] + u * (arc["vB"] - arc["vA"])) for u in t])


print("=" * 100)
print("检查 22：Jacobi 势能作为第 4 项进 totalGrad —— ABCD / tau 变多少")
print("=" * 100)
print("  采样面：锚点扰动 delta ∈ [0, %.3e] 取 %d 档（平面内切向），弧参数取 %d 点"
      % (DMAX, ND, NS))
print()

paths = []
deltas = np.linspace(0.0, DMAX, ND)
for dl in deltas:
    P = arc_of(dl)
    if P is None:
        print("  make_arc 失败于 delta = %.3e" % dl); sys.exit(1)
    paths.append(P)
    if abs(dl) < 1e-30:
        d0 = np.linalg.norm(np.diff(P, axis=0), axis=1)
        s_axis = np.concatenate([[0.0], np.cumsum(d0)])

# ── 逐点：J = P_{i+1} - P_i（相邻锚点），d / g / I / V / U_Jacobi ──
d_arr = np.zeros((ND, NS))
g_arr = np.zeros((ND, NS))
V_arr = np.zeros((ND, NS))
U_arr = np.zeros((ND, NS))
gperp_arr = np.zeros((ND, NS))          # 法向导数（按 Jacobi）
dperp_arr = np.zeros((ND, NS))          # |J_perp|
Vperp_arr = np.zeros((ND, NS))
ds = DMAX / (ND - 1)
for i in range(ND - 1):
    A = paths[i]
    B = paths[i + 1]
    Jv = B - A
    d_arr[i] = np.linalg.norm(Jv, axis=1)
    gv = np.linalg.norm(np.gradient(Jv, s_axis, axis=0), axis=1)
    g_arr[i] = gv
    # 弧 A 的切向 → J 的法向分量
    gam = np.gradient(A, s_axis, axis=0)
    gam = gam / np.maximum(np.linalg.norm(gam, axis=1, keepdims=True), 1e-15)
    Jp = Jv - np.sum(Jv * gam, axis=1, keepdims=True) * gam
    U_arr[i] = -np.sum(Jp * Jp, axis=1) / (R_s * R_s)
    dperp_arr[i] = np.linalg.norm(Jp, axis=1)
    gperp_arr[i] = np.linalg.norm(np.gradient(Jp, s_axis, axis=0), axis=1)
d_arr[-1] = d_arr[-2]; g_arr[-1] = g_arr[-2]; U_arr[-1] = U_arr[-2]
dperp_arr[-1] = dperp_arr[-2]; gperp_arr[-1] = gperp_arr[-2]
g_arr = g_arr + 1e-12
gperp_arr = gperp_arr + 1e-12
I_arr = d_arr / g_arr
Iperp_arr = dperp_arr / gperp_arr
for i in range(ND):
    for j in range(NS):
        V_arr[i, j] = I_arr[i, j] ** 4 * Phi_lens(min(g_arr[i, j], 2.0))
        Vperp_arr[i, j] = Iperp_arr[i, j] ** 4 * Phi_lens(min(gperp_arr[i, j], 2.0))

print("  逐点量（中位）：d = %.4e   g = %.4e   I = %.4e   V = %.4e   |U| = %.4e"
      % (np.median(d_arr), np.median(g_arr), np.median(I_arr),
         np.median(V_arr), np.median(np.abs(U_arr))))
print()


def lognorm(W, lo_q=0.0, hi_q=1.0):
    v = np.maximum(np.abs(W), 1e-30)
    lo = math.log(float(np.quantile(v, lo_q)) + 1e-30)
    hi = math.log(float(np.quantile(v, hi_q)) + 1e-30)
    if hi - lo < 1e-12:
        return np.full_like(v, 0.5)
    return np.clip((np.log(v) - lo) / (hi - lo), 0.0, 1.0)


Vn = lognorm(V_arr, 0.02, 0.98)
Wj = lognorm(U_arr, 0.02, 0.98)

# ── 采样面坐标 z = delta + i*s ──
U, Vv = np.meshgrid(deltas, s_axis, indexing="ij")
z = U + 1j * Vv

# ── 场 w = log V，取一阶/二阶导（grid 梯度）──
w = np.log(np.maximum(V_arr, 1e-30))
dw_dU = np.gradient(w, deltas, axis=0)
dw_dV = np.gradient(w, s_axis, axis=1)
AB = 0.5 * (dw_dU - 1j * dw_dV)                     # 复梯度 0.5(dw/du - i dw/dv)
H_uu = np.gradient(dw_dU, deltas, axis=0)
H_uv = np.gradient(dw_dU, s_axis, axis=1)
H_vv = np.gradient(dw_dV, s_axis, axis=1)
stiff = Vn * 0.5 * (H_uu * U + H_uv * Vv) + 1j * Vn * 0.5 * (H_uv * U + H_vv * Vv)


def fit4(zf, F):
    """最小二乘拟合 F = A z + B zbar + C z^2 + D zbar^2"""
    M = np.stack([zf, np.conj(zf), zf ** 2, np.conj(zf) ** 2], axis=1)
    sol, *_ = np.linalg.lstsq(M, F, rcond=None)
    return sol


def tau_of(A, B, C, D):
    return (B * B - 4 * A * C) / (D * D - 4 * B * C)


zf = z.ravel()
res = []
print("-" * 100)
print("ABCD 拟合（alpha = Jacobi 项权重）")
print("-" * 100)
print("  %8s %16s %16s %16s %16s %14s" %
      ("alpha", "|A|", "|B|", "|C|", "|D|", "tau"))
for alpha in (0.0, 0.5, 1.0, 2.0):
    tg = 6.0 * (stiff + AB + alpha * Wj)
    A, B, C, D = fit4(zf, tg.ravel())
    tau = tau_of(A, B, C, D)
    res.append((alpha, A, B, C, D, tau))
    print("  %8.2f %16.6e %16.6e %16.6e %16.6e %14.8f"
          % (alpha, abs(A), abs(B), abs(C), abs(D), tau.real))

print()
base = res[0][5]
print("  相对 alpha=0 的变化：")
for alpha, A, B, C, D, tau in res[1:]:
    print("    alpha=%.2f : tau 变化 %+.6e（相对 %+.3f%%）   |C| 变化 %+.3e"
          % (alpha, (tau - base).real, 100.0 * (tau - base).real / abs(base) if base != 0 else float("nan"),
             abs(C) - abs(res[0][3])))
print()
print("  判读：")
print("   · tau 有明显变化 ⇒ 第 4 项确实进了 ABCD（不是被吸收掉）")
print("   · tau 几乎不变 ⇒ 4 列基 [z, z̄, z², z̄²] 张成的空间已经吃掉了这一项")
print("     （该基缺 z z̄ = |z|² 一列，所以'常数型'的项会被漏掉 —— 见 log 里的旧发现）")
print()
print("=" * 100)
print("结论：alpha=0 时 tau = %+.8f；alpha=1 时 tau = %+.8f（差 %+.3e）"
      % (base.real, res[2][5].real, (res[2][5] - base).real))
print("=" * 100)
print()
print("=" * 100)
print("附加：把 g 换成【法向】导数（按 Jacobi 贯彻到底），V / Vn / tau 变多少")
print("=" * 100)
print("  代码现状：g = ||[dJ/du, dJ/dv]||_F（整体 J，含切向）")
print("  按 Jacobi：J 的切向分量是规范自由度，应该只用 J_perp ⇒ g_perp = ||[dJ_perp/du, ...]||")
print()
print("  %-26s %16s %16s %16s" % ("量（中位）", "现状(整体 J)", "按 Jacobi(法向)", "比值"))
for nm, a_, b_ in (("d = |J| vs |J_perp|", d_arr, dperp_arr),
                   ("g（导数）", g_arr, gperp_arr),
                   ("I = d/g", I_arr, Iperp_arr),
                   ("V = I^4*Phi(g)", V_arr, Vperp_arr)):
    ma, mb = float(np.median(a_)), float(np.median(b_))
    print("  %-26s %16.4e %16.4e %16.4f" % (nm, ma, mb, mb / ma if ma else float("nan")))
print()
print("  |J_perp| / |J| 中位 = %.4f  ⇒ 切向占了 %.1f%%"
      % (float(np.median(dperp_arr / np.maximum(d_arr, 1e-30))),
         100.0 * (1 - float(np.median(dperp_arr / np.maximum(d_arr, 1e-30))))))
print()
Vn2 = lognorm(Vperp_arr, 0.02, 0.98)
print("  %-26s %16s %16s" % ("角度", "tau（现状 Vn）", "tau（按 Jacobi Vn）"))
zz = z.ravel()
for alpha in (0.0, 1.0):
    tg1 = 6.0 * (Vn * 0.5 * (H_uu * U + H_uv * Vv) + 1j * Vn * 0.5 * (H_uv * U + H_vv * Vv) + AB + alpha * Wj)
    tg2 = 6.0 * (Vn2 * 0.5 * (H_uu * U + H_uv * Vv) + 1j * Vn2 * 0.5 * (H_uv * U + H_vv * Vv) + AB + alpha * Wj)
    t1 = tau_of(*fit4(zz, tg1.ravel()))
    t2 = tau_of(*fit4(zz, tg2.ravel()))
    print("  %-26s %16.8f %16.8f   （差 %+.3e）"
          % ("alpha = %.1f" % alpha, t1.real, t2.real, (t2 - t1).real))
print()
print("  ⇒ 若两者差别明显 ⇒ 『g 含切向』确实影响了 Vn → ABCD → tau，值得修")
print("     若几乎不变 ⇒ 切向成分在 V 的 4 次组合里被摊平了，可不动")
print("=" * 100)
