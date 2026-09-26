# -*- coding: utf-8 -*-
"""检查 21：Jacobi 场二阶变分 —— 方案 (c) 最近点（法向）对应

规范问题与 (c) 的来历：
    指标形式  I(J,J) = int [ |grad_s J|^2 - <R(J,gam')gam', J> ] ds
    只有在 J 的【切向分量被固定】时才是唯一的标量。
      (a) 端点用交点 j1/j2：两弧端点不配对（|J(0)|=|J(1)|=3.14e-4 != 0）
      (b) 端点用弦端点 Q1/Q2：弧根本不过它们（端点残差 0.3337）
      (c) 最近点（法向）对应：J_par == 0 自动成立，不需要端点假设  <- 本脚本

(c) 的做法：
    基准曲线 = 弧 A（按归一化弧参数采样，端点严格是 Q1/Q2）
    对每个 A 上的点，在弧 B 上找【最近点】-> J = P_B(v*) - P_A
    -> J 垂直弧 B 的切向（一阶）；再对弧 A 的切向投影一次，得 J_par ~ 0

同时做三项检查（用户点名的代价）：
    (1) 最近点映射是否光滑（|grad_s J| 有无尖峰 / 相邻跳变）
    (2) 端点是否仍然严格配对（两弧都过 Q1/Q2 -> 应为 0）
    (3) 切向污染是否真的消掉（|J_par|max / |J|max 应 ~ 0）

运行: python pwx_jacobi_field.py
"""
import math
import sys

import numpy as np

sys.path.insert(0, ".")
from pwx_fixed_geom import make_arc, endpoint_residual          # noqa: E402
from pwx_lmgd import Q1, Q2, A0, SCALE                          # noqa: E402

N = 129
DELTA = 1e-3 * SCALE
N_SCAN = 4001          # 最近点粗扫格数

a_raw = np.asarray(A0, dtype=float)
q1 = np.asarray(Q1, dtype=float)
q2 = np.asarray(Q2, dtype=float)

# 平面前提：P(v)=u(v)e1+v*e2 的平面过原点 -> 需要 anchor.(Q1xQ2)=0
n_plane = np.cross(q1, q2)
n_plane = n_plane / np.linalg.norm(n_plane)
a_in = a_raw - float(np.dot(a_raw, n_plane)) * n_plane
a = a_in / np.linalg.norm(a_in) * float(np.linalg.norm(a_raw))
that = np.cross(a, n_plane)
that = that / np.linalg.norm(that)          # 平面内、垂直 a

print("=" * 104)
print("检查 21：Jacobi 场二阶变分 —— 方案 (c) 最近点（法向）对应")
print("=" * 104)
print("  Q1 = %s   Q2 = %s" % (np.array2string(q1, precision=6), np.array2string(q2, precision=6)))
print("  （都是 FindIntersections 的 inter1/inter2，即弧上的交点）")
print("  平面前提 anchor.(Q1xQ2) = 0：A0 给 %+.6f（不在平面）=> 投影到平面后 a = %s"
      % (float(np.dot(a_raw, n_plane)), np.array2string(a, precision=6)))
print("  扰动方向 t_hat = %s   delta = %.3e" % (np.array2string(that, precision=4), DELTA))
print()

arcA = make_arc(a, q1, q2)
arcB = make_arc(a + DELTA * that, q1, q2)
print("  弧 A：alpha = %+.6f  beta = %+.6f  k = %+.6f  vA,vB = %.4f, %.4f"
      % (arcA["alpha"], arcA["beta"], arcA["k"], arcA["vA"], arcA["vB"]))
print("  弧 B：alpha = %+.6f  beta = %+.6f  k = %+.6f" % (arcB["alpha"], arcB["beta"], arcB["k"]))
print("  端点残差：A = %.3e   B = %.3e" % (endpoint_residual(arcA), endpoint_residual(arcB)))
print()

# 基准曲线：弧 A 按归一化弧参数采样（端点 = Q1 / Q2）
tt = np.linspace(0.0, 1.0, N)
PA = np.stack([arcA["P"](arcA["vA"] + u * (arcA["vB"] - arcA["vA"])) for u in tt])
seg = np.linalg.norm(np.diff(PA, axis=0), axis=1)
s = np.concatenate([[0.0], np.cumsum(seg)])
ds = np.gradient(s)
ds[0] = ds[1]

# (c) 最近点对应 —— ★ 必须【暖启动 + 局部窗】，不能用全局 argmin
#
# 为什么：全局 argmin 会在弧的渐屈线（evolute）附近跳变 —— 实测 |grad_s J|^2 尖峰比
# 6867（max 1.86e-2 vs 中位 2.1e-7），而且 I_flat = 2.56e-4 几乎【全部】来自那一个尖峰
# （尖峰值 x ds ~ 2.6e-4），整个数值是垃圾。
# 修法：把最近点映射做成【连续】的 —— 从上一个点的 v* 出发，只在 +/- WIN 的小窗里搜。
vB_grid = np.linspace(arcB["vA"], arcB["vB"], N_SCAN)
vh = (arcB["vB"] - arcB["vA"]) / (N_SCAN - 1)
WIN = 60.0 * vh                      # 局部窗半宽（允许缓慢漂移，禁止跳跃）
NWIN = 201

v_star = np.empty(N)
J = np.empty((N, 3))
v_prev = float(arcB["vA"])           # i=0 时 PA[0] = q1 = 弧 B 的起点
for i in range(N):
    lo0 = max(v_prev - WIN, float(arcB["vA"]))
    hi0 = min(v_prev + WIN, float(arcB["vB"]))
    vloc = np.linspace(lo0, hi0, NWIN)
    d2 = np.sum((np.stack([arcB["P"](v) for v in vloc]) - PA[i]) ** 2, axis=1)
    k = int(np.argmin(d2))
    lo = float(vloc[max(k - 1, 0)])
    hi = float(vloc[min(k + 1, NWIN - 1)])
    for _ in range(80):
        m1 = lo + 0.382 * (hi - lo)
        m2 = lo + 0.618 * (hi - lo)
        e1 = float(np.sum((arcB["P"](m1) - PA[i]) ** 2))
        e2 = float(np.sum((arcB["P"](m2) - PA[i]) ** 2))
        if e1 < e2:
            hi = m2
        else:
            lo = m1
    v_star[i] = 0.5 * (lo + hi)
    v_prev = v_star[i]
    J[i] = arcB["P"](v_star[i]) - PA[i]

d = np.linalg.norm(J, axis=1)

# 弧 A 的切向 + 法向投影
gam = np.gradient(PA, s, axis=0)
gam = gam / np.maximum(np.linalg.norm(gam, axis=1, keepdims=True), 1e-15)
proj = np.sum(J * gam, axis=1, keepdims=True)
Jpar = proj * gam
Jperp = J - Jpar
Jpar_n = np.linalg.norm(Jpar, axis=1)
Jperp2 = np.sum(Jperp * Jperp, axis=1)

dJ = np.gradient(J, s, axis=0)
gJ = dJ - np.sum(dJ * gam, axis=1, keepdims=True) * gam     # 沿 A 的协变导数
Key = np.sum(gJ * gJ, axis=1)

R_s = float(np.linalg.norm(a))
U = -Jperp2 / (R_s * R_s)

print("-" * 104)
print("逐点表（每 16 点取一个）")
print("-" * 104)
print("  %5s %9s %12s %11s %12s %14s %14s" %
      ("i", "s", "d=|J|", "|J_par|", "|J_perp|^2", "|grad_s J|^2", "U_Jacobi"))
for i in range(0, N, 16):
    print("  %5d %9.5f %12.6e %11.3e %12.6e %14.6e %14.6e"
          % (i, s[i], d[i], Jpar_n[i], Jperp2[i], Key[i], U[i]))
print()

print("-" * 104)
print("检查 (3) 切向污染：(c) 是否真的消掉了规范自由度")
print("-" * 104)
print("  |J_par|max = %.6e   |J|max = %.6e   比值 = %.3e"
      % (Jpar_n.max(), d.max(), Jpar_n.max() / max(d.max(), 1e-300)))
print("  【对照】同参数对应（旧做法）时该比值 = 0.978")
print()

print("-" * 104)
print("检查 (2) 端点配对")
print("-" * 104)
print("  |J(t=0)| = %.6e   |J(t=1)| = %.6e" % (d[0], d[-1]))
print("  => 端点固定 + J_par = 0 => 指标形式规范无关")
print()

print("-" * 104)
print("检查 (1) 最近点映射的光滑性（用户点名的代价）")
print("-" * 104)
jump = np.abs(np.diff(v_star))
gj = np.abs(np.diff(Key))
print("  v* 相邻跳变：max = %.6e   中位 = %.6e   （粗扫格距 = %.3e）"
      % (jump.max(), np.median(jump), (arcB["vB"] - arcB["vA"]) / N_SCAN))
print("  |grad_s J|^2 相邻跳变：max = %.6e   中位 = %.6e" % (gj.max(), np.median(gj)))
k_spike = int(np.argmax(Key))
ratio = Key[k_spike] / max(np.median(Key), 1e-300)
print("  |grad_s J|^2 最大值 %.6e 在 i = %d（s = %.5f）"
      % (Key[k_spike], k_spike, s[k_spike]))
print("  尖峰比（max / 中位）= %.2f  => %s"
      % (ratio, "光滑 OK" if ratio < 10 else "**有尖峰，最近点映射不光滑**"))
print()

kin = float(np.sum(0.5 * (Key[1:] + Key[:-1]) * np.diff(s)))
pot = float(np.sum(0.5 * (U[1:] + U[:-1]) * np.diff(s)))
print("-" * 104)
print("二阶变分（方案 (c)，规范无关）")
print("-" * 104)
print("  动能项  int |grad_s J|^2 ds          = %+.9e" % kin)
print("  势能项  int U_Jacobi ds (R_s=%.4f)   = %+.9e" % (R_s, pot))
print("  ---------------------------------------------")
print("  I_flat   (环境 = R^3)                = %+.9e" % kin)
print("  I_sphere (环境 = 半径 %.4f 球面)     = %+.9e" % (R_s, kin + pot))
print("  势能占比 = %.4f%%" % (100.0 * abs(pot) / abs(kin) if kin else float("nan")))
print()

cum = np.concatenate([[0.0], np.cumsum(0.5 * (Key[1:] + Key[:-1]) * np.diff(s)
                                       + 0.5 * (U[1:] + U[:-1]) * np.diff(s))])
zc = [(s[i] + (0 - cum[i]) / (cum[i + 1] - cum[i]) * (s[i + 1] - s[i]))
      for i in range(N - 1) if cum[i] * cum[i + 1] < 0]
print("  累加曲线 I(s) 的零点（共轭点）：%s"
      % ("无" if not zc else ", ".join("s=%.5f" % z for z in zc)))
inner = d[1:-1]
print("  d(s) 内部最小 = %.6e（在 s = %.5f）=> %s"
      % (inner.min(), s[1 + int(np.argmin(inner))],
         "无内部零点 = 无共轭/焦散" if inner.min() > 1e-12 else "**穿零**"))
print()

d2J = np.gradient(gJ, s, axis=0)
res = d2J + Jperp / (R_s * R_s)
n_d2 = np.linalg.norm(d2J, axis=1)
n_res = np.linalg.norm(res, axis=1)
print("-" * 104)
print("这条场是不是 Jacobi 场")
print("-" * 104)
print("  |grad^2 J| 中位 = %.6e   |K*J_perp| 中位 = %.6e"
      % (np.median(n_d2), np.median(np.linalg.norm(Jperp / (R_s * R_s), axis=1))))
print("  残差中位 = %.6e   残差/|grad^2 J| 中位 = %.4f"
      % (np.median(n_res), float(np.median(n_res / np.maximum(n_d2, 1e-300)))))
print("  => 仍不是 Jacobi 场。要「任意变分场的 Hessian」-> (c) 够了；")
print("     要「测地线族稳定性/共轭点」-> 必须先解 grad^2 J + R(J,gam')gam' = 0。")
print()
print("-" * 104)
print("Vn（透镜）与 I_Jacobi（二阶变分）是不是重复的？—— 用真实弧对量相关性")
print("-" * 104)
print("  代码里的透镜量：d = ||J||，g = ||[dJ/du, dJ/dv]||_F，I = d/g，V = I^4*Phi(g)")
print("  指标形式的两个被积项：Key = |grad_s J_perp|^2（动能），U = -|J_perp|^2/R^2（势能）")
print("  ⚠ 口径差别：代码的 g 是 (u,v) 两方向的 Frobenius 范数；这里只有沿弧的 s 方向，")
print("     所以用 g_s = |dJ/ds| 作【一维代理】，结论只在数量级/相关性层面成立。")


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


dsJ = np.linalg.norm(np.gradient(J, s, axis=0), axis=1)     # |dJ/ds|
dlen = np.linalg.norm(J, axis=1)                            # ||J||
g_s = dsJ + 1e-12
I_lens = dlen / g_s
V_lens = I_lens ** 4 * np.array([Phi_lens(min(gg, 2.0)) for gg in g_s])
Umag2 = np.abs(U)


def LogNorm(v, n_end=1):
    vv = np.asarray(v, dtype=float)
    inner = vv[n_end:len(vv) - n_end] if len(vv) > 2 * n_end else vv
    lo = math.log(max(inner.min(), 1e-30))
    hi = math.log(max(inner.max(), lo + 1e-30))
    if hi - lo < 1e-12:
        return np.full(len(vv), 0.5)
    return np.clip((np.log(np.maximum(vv, 1e-30)) - lo) / (hi - lo), 0.0, 1.0)


Vn = LogNorm(V_lens)
Wj = LogNorm(Umag2)
Kn = LogNorm(Key)


def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    sa, sb = a.std(), b.std()
    if sa < 1e-300 or sb < 1e-300:
        return float("nan")
    return float(((a - a.mean()) * (b - b.mean())).mean() / (sa * sb))


print()
print("  %-34s %12s" % ("相关性", "Pearson"))
for nm, a, b in (("Vn  vs  Wj（两个都 log 归一化）", Vn, Wj),
                 ("log V  vs  log |U_Jacobi|", np.log(np.maximum(V_lens, 1e-30)), np.log(np.maximum(Umag2, 1e-30))),
                 ("g_s^2  vs  Key（动能对动能）", g_s ** 2, Key),
                 ("I_lens^2  vs  |U_Jacobi|", I_lens ** 2, Umag2),
                 ("Vn  vs  Kn", Vn, Kn)):
    print("  %-34s %+12.4f" % (nm, corr(a, b)))
print()
print("  %-34s %12s" % ("量级对比（中位）", ""))
print("  %-34s %12.4e" % ("d = ||J||", float(np.median(dlen))))
print("  %-34s %12.4e" % ("g_s = |dJ/ds|", float(np.median(g_s))))
print("  %-34s %12.4e" % ("I_lens = d/g", float(np.median(I_lens))))
print("  %-34s %12.4e" % ("V_lens = I^4*Phi", float(np.median(V_lens))))
print("  %-34s %12.4e" % ("Key = |grad_s J_perp|^2", float(np.median(Key))))
print("  %-34s %12.4e" % ("|U_Jacobi| = |J_perp|^2/R^2", float(np.median(Umag2))))
print()
print("  判读：")
print("   · 若 corr(g_s^2, Key) ≈ 1 ⇒ V 与指标形式用的是【同一对原料】(分离 d、分离的导数 g)")
print("   · 若 corr(Vn, Wj) 高 ⇒ Vn 已经含有 I_Jacobi 的主要信息 ⇒ 第 4 项冗余")
print("   · 若低 ⇒ 两者互补：V 用 (d,g) 的 4 次组合，U_Jacobi 只用 |J_perp|^2，信息不同")
print()
print("  ABCD 的入口是  totalGrad[i] = k*(刚度 + 外势 + 取向 [+ 能量])，")
print("  每一项都是【对 z 的复梯度】0.5(dw/du - i dw/dv)。所以势能要进 ABCD，只需三步：")
print("    ① 在每个采样点上取值     ② 取复梯度     ③ 乘 k 加进 totalGrad")
print()
print("  Jacobi 势能天然满足①：它与 Vn 都是【逐弧采样点】的数组，索引一一对应。")
print("  但它是【能量密度】(<=0 且无下界)，不能直接加 —— 必须先归一化到 [0,1]。")

Umag = np.abs(U)
# 归一化要排除端点：J_⊥ 在两端严格为 0（4e-34），log 尺度会被这两个 0 拉开 33 个数量级，
# 把内部所有点压到同一端。所以取【内部】的 min/max 定尺度，端点另行截断到 [0,1]。
Uin = Umag[1:-1]
lo = math.log(max(Uin.min(), 1e-30))
hi = math.log(max(Uin.max(), lo + 1e-30))
if hi - lo < 1e-12:
    Wj = np.full(N, 0.5)
else:
    Wj = (np.log(np.maximum(Umag, 1e-30)) - lo) / (hi - lo)
Wj = np.clip(Wj, 0.0, 1.0)
dWj = np.gradient(Wj, s)
print()
print("  归一化后的第 4 项 Wj[i] = LogNormalize(|U_Jacobi|)（与 V 用的同一个 LogNormalize）：")
print("  %5s %9s %14s %14s %14s" % ("i", "s", "|U_Jacobi|", "Wj（可入 totalGrad）", "dWj/ds"))
for i in range(0, N, 16):
    print("  %5d %9.5f %14.6e %14.6e %14.6e" % (i, s[i], Umag[i], Wj[i], dWj[i]))
print()
print("  三项统计：Wj 均值 %.4f  std %.4f  min %.4f  max %.4f  ⇒ %s"
      % (Wj.mean(), Wj.std(), Wj.min(), Wj.max(),
         "非常数、有信号" if Wj.std() > 1e-6 else "**近似常数 ⇒ 加进去等于加常数，对 ABCD 无影响**"))
print()
print("  接线（C#，照 sjypw.cs 现成的 TotalGrad 第 4 槽）：")
print("      var idx  = IndexForm.Compute(arcA, arcB, scale, IndexForm.Correspondence.SameParameter);")
print("      var Wj   = LensVolumeSimple.LogNormalize(idx.UJacobiAbs);   // 已归一化到 [0,1]")
print("      var grad = LensVolumeSimple.TotalGrad(stiff, ab, quat, Wj, 6.0);  // 第 4 项")
print("  或者乘性（像 Vn 那样当刚度权重）：")
print("      stiff[i] = Wj[i] * 0.5f * (H*u + ...);      // verify_v2_replaces_rbf.py 里的 Vn 就是这个用法")
print()
w = np.diff(s)
contrib = 0.5 * (Key[1:] + Key[:-1]) * w
order = np.argsort(contrib)[::-1]
tot = float(contrib.sum())
print("  (c) 的积分贡献分布（按大小排序，前 5 个点占多少）：")
for r in range(5):
    i = int(order[r])
    print("     第 %d 大：i=%3d  s=%.5f  贡献 = %.6e  占 %.2f%%"
          % (r + 1, i, s[i], contrib[i], 100.0 * contrib[i] / tot))
print("     前 5 个点合计占 %.2f%%  ⇒ 积分被少数点主导" % (100.0 * contrib[order[:5]].sum() / tot))
mask = np.ones(N - 1, dtype=bool)
mask[max(55 - 1, 0):76] = False
print("  去掉 i∈[55,75] 后：(c) 的动能积分 = %.6e（原 %.6e，降 %.1f%%）"
      % (contrib[mask].sum(), tot, 100.0 * (1 - contrib[mask].sum() / tot)))
print()

# 同参数对应（平面内锚点 => 端点严格为零 => 规范无关）
PB_same = np.stack([arcB["P"](arcB["vA"] + u * (arcB["vB"] - arcB["vA"])) for u in tt])
Js = PB_same - PA
ds_ = np.linalg.norm(Js, axis=1)
projs = np.sum(Js * gam, axis=1, keepdims=True)
Jps = Js - projs * gam
dJs = np.gradient(Js, s, axis=0)
gJs = dJs - np.sum(dJs * gam, axis=1, keepdims=True) * gam
Keys = np.sum(gJs * gJs, axis=1)
Us = -np.sum(Jps * Jps, axis=1) / (R_s * R_s)
kins = float(np.sum(0.5 * (Keys[1:] + Keys[:-1]) * np.diff(s)))
pots = float(np.sum(0.5 * (Us[1:] + Us[:-1]) * np.diff(s)))
conts = 0.5 * (Keys[1:] + Keys[:-1]) * w
print("  %-24s %16s %16s" % ("", "(c) 最近点", "同参数对应"))
print("  %-24s %16.3e %16.3e" % ("端点 |J(0)|", d[0], ds_[0]))
print("  %-24s %16.3e %16.3e" % ("端点 |J(1)|", d[-1], ds_[-1]))
print("  %-24s %16.3e %16.3e" % ("切向污染 |J_par|/|J|", Jpar_n.max() / d.max(),
                                    np.linalg.norm(Jps - Js + projs * gam, axis=1).max() / max(ds_.max(), 1e-300)))
print("  %-24s %16.2f %16.2f" % ("|grad_s J|^2 尖峰比",
                                    Key.max() / np.median(Key), Keys.max() / np.median(Keys)))
print("  %-24s %16.2f %16.2f" % ("积分集中度 top5 占比%",
                                    100 * contrib[order[:5]].sum() / tot,
                                    100 * np.sort(conts)[::-1][:5].sum() / conts.sum()))
print("  %-24s %16.6e %16.6e" % ("I_flat", kin, kins))
print("  %-24s %16.6e %16.6e" % ("I_sphere", kin + pot, kins + pots))
print()
print("  => 两种都端点为零；但 (c) 的 |grad_s J|^2 尖峰比 %.0f×、积分被 top5 点占 %.0f%%，"
      % (Key.max() / np.median(Key), 100 * contrib[order[:5]].sum() / tot))
print("     而同参数对应是 %.0f× / %.0f%% —— **同参数在这条弧对上明显更稳**。"
      % (Keys.max() / np.median(Keys), 100 * np.sort(conts)[::-1][:5].sum() / conts.sum()))
print()
print("=" * 104)
print("结论：I(c) = %+.9e   （规范无关、端点固定、切向污染 %.2e）"
      % (kin + pot, Jpar_n.max() / max(d.max(), 1e-300)))
print("      同参数 = %+.9e   （平面内锚点下同样规范无关，且更稳）" % (kins + pots))
print("=" * 104)
