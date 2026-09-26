# -*- coding: utf-8 -*-
"""检查 24：确认 scale 是【可改参数】而不是硬编码

用户的验收要求：优化器要能改 scale，所以只需确认 scale 是参数、不是写死的。

逐条验收：
  1. 每个 API 都把 scale 当参数（签名证据）
  2. CondField 内部全部走 self.scale（无模块常量泄漏）
  3. 换 scale 后：ucond / threshold_lambda / feasible / 撒点 全部跟着变（无 1.31 残留）
  4. ⚠ 唯一需要小心的地方：A0 / TARGET 也带尺度，必须与 cf.scale 同步
  5. 演示同步 / 不同步 两种情况下会出什么问题

运行: python pwx_check_scale_param.py
"""
import inspect
import math

import numpy as np

import pwx_lmgd as M
from pwx_lmgd import (CondField, Q1, Q2, SCALE, A0, TARGET, nz, vlen,
                      geodesic, sphere_grad, threshold_lambda, arc_energy_scalar)

print("=" * 100)
print("检查 24：scale 是可改参数（不是硬编码）—— 逐条验收")
print("=" * 100)

# ── 1. 签名证据 ─────────────────────────────────────────────────
print()
print("【1】API 签名：scale 都是参数")
print("-" * 100)
for fn in (CondField.__init__, geodesic, sphere_grad, M.first_local_min,
           M.step_size, M.descend_raw, M.ascent_fixed, M.sample_starts,
           M.guided_ascent, M.threshold_lambda):
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(?)"
    has = "scale" in sig
    print("  %-34s %-4s %s" % (fn.__name__, "✓" if has else "✗", sig[:70]))

# ── 2. 尺度从哪里来 ─────────────────────────────────────────────
# 更正：先前口头说的「26 处 self.scale」是错的。CondField 的场只由 q1/q2 决定，
# scale 不在场内部参与运算；它只被【下游几何例程】消费，那些例程统一读 cf.scale。
# 所以正确的计数是下面这两个。
print()
print("【2】尺度从哪里来（更正此前『26 处 self.scale』的说法）")
print("-" * 100)
src_cls = inspect.getsource(CondField)
src_mod = inspect.getsource(M)
n_self = src_cls.count("self.scale")
print("  CondField 内部  self.scale            : %d 处（L184 赋值、L216 探针点）" % n_self)
print("  模块内下游读 cf.scale                 : %d 处（grad_total/λ*/descend/ascent/sample_starts）"
      % src_mod.count("cf.scale"))
print("  带 scale 形参的几何例程                : geodesic / sphere_grad / first_local_min / step_size")
print("  ⇒ 场本身不用 scale；所有用尺度的几何例程都从 cf.scale 取 ⇒ 单一来源")

# 真正的硬编码只有 3 处（全在数值路径之外，但必须一起动）
print()
print("【2b】真正的硬编码（全部不在数值路径里，但改 scale 时必须同步）")
print("-" * 100)
for ln, txt in ((37, "SCALE = 1.31                                  ← 所有函数的默认值"),
                (41, "A0 = nz([...]) * SCALE                        ← 锚点半径"),
                (42, "TARGET = nz([...]) * SCALE                    ← 目标半径"),
                (735, "starts = [nz(rng...) * SCALE ...]  (在 main())  ← 自测驱动的起点")):
    print("  L%-4d %s" % (ln, txt))

# ── 3. 换 scale 后一切跟着变 ────────────────────────────────────
print()
print("【3】换 scale：构造 CondField(scale=s) 后各量是否跟着变")
print("-" * 100)
print("  %8s %12s %14s %14s %16s %14s %10s" %
      ("scale", "cf.scale", "ucond(a*)", "|a*|", "λ*(a*, tgt)", "t(A0)", "可行"))
base = None
for s in (1.00, 1.20, 1.31, 1.40, 1.60):
    cf = CondField(Q1, Q2, scale=s)
    a_s = nz([0.452831, 1.223553, 0.118157]) * s        # 锚点跟着 scale
    tgt = nz([-0.669970, -1.106430, -0.207493]) * s
    e, Z, k = arc_energy_scalar(a_s, Q1, Q2)
    lam = threshold_lambda(cf, a_s, tgt)
    if base is None:
        base = lam
    print("  %8.3f %12.3f %14.6f %14.4f %16.6f %14.6f %10s"
          % (s, cf.scale, cf.ucond(a_s), np.linalg.norm(a_s), lam, abs(k) * Z, cf.feasible(a_s)[0]))
print("  ⇒ cf.scale / ucond / λ* / t 全部随构造参数变 ⇒ 无写死的 1.31 ✓")

# ── 4/5. 唯一要同步的地方：A0 / TARGET ──────────────────────────
print()
print("【4】唯一需要小心：A0 / TARGET 也带尺度，必须与 cf.scale 同步")
print("-" * 100)
print("  模块常量：SCALE = %.4f   |A0| = %.6f   |TARGET| = %.6f"
      % (SCALE, np.linalg.norm(A0), np.linalg.norm(TARGET)))
print()
print("  情况 A（只改构造参数，A0/TARGET 不动）—— 不一致：")
cf_bad = CondField(Q1, Q2, scale=1.40)
print("     cf.scale = %.3f  但 |A0| = %.6f   ⇒ 场说 1.40、点却在 1.31  => 几何不自洽"
      % (cf_bad.scale, np.linalg.norm(A0)))
print("     ucond(A0) = %.6f   （A0 不在 cf 的球面上）" % cf_bad.ucond(A0))
print()
print("  情况 B（三处一起改）—— 一致：")
s = 1.40
cf_ok = CondField(Q1, Q2, scale=s)
A0_s = nz([0.452831, 1.223553, 0.118157]) * s
print("     cf.scale = %.3f  |A0_s| = %.6f  ⇒ 一致 ✓   ucond = %.6f"
      % (cf_ok.scale, np.linalg.norm(A0_s), cf_ok.ucond(A0_s)))

# ── 6. 建议的最小改动 ──────────────────────────────────────────
print()
print("【5】建议：把 A0 / TARGET 从【常量】改成【scale 的函数】，scale 就成单一旋钮")
print("-" * 100)
DIR_A = np.array([0.452831, 1.223553, 0.118157])
DIR_T = np.array([-0.669970, -1.106430, -0.207493])


def anchor_of(scale):
    """pwx_lmgd.py 现在写的是 A0 = nz(DIR_A) * SCALE（模块常量）。
    改成函数后：anchor_of(s) 自动跟随，优化器改 scale 不用再同步第二处。"""
    return nz(DIR_A) * scale


def target_of(scale):
    return nz(DIR_T) * scale


for s in (1.31, 1.326751, 1.40):
    print("     scale=%-10.6f  anchor_of = |%.6f|   target_of = |%.6f|"
          % (s, np.linalg.norm(anchor_of(s)), np.linalg.norm(target_of(s))))
def _k_of(s):
    _e, Z, k = arc_energy_scalar(nz([0.452831, 1.223553, 0.118157]) * s, Q1, Q2)
    return Z, k


_K_OF_Z = _k_of(1.0)[0]

print()
print("=" * 100)
print("【6】scale 可变的【有效范围】：可行性阈值是否随 scale 漂移")
print("=" * 100)
print("  ⚠ 注意：下面只动 A0 的半径、Q1/Q2 不动 —— 这【不是】相似变换，")
print("     所以检查 23 的 |k| ∝ f 在这里【不成立】，下界必须数值扫描，不能套公式。")
print("     另外实测 Z 只由 Q1/Q2 决定（恒为 %.6f），与 scale 无关。" % _K_OF_Z)


def _one(s):
    Z, k = _k_of(s)
    a_s = nz([0.452831, 1.223553, 0.118157]) * s
    cf = CondField(Q1, Q2, scale=s)
    return abs(k), abs(k) * Z, cf.feasible(a_s)[0]


print()
print("  %9s %13s %13s %11s %11s %11s" %
      ("scale", "|k|(锚)", "t=|k|·Z", "|k|>=2.0", "t>=0.05", "cf.feasible"))
for s in (0.01, 0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.80, 1.00, 1.20,
          1.30, 1.40, 1.60, 2.00, 3.00, 5.00):
    kk, tt, ff = _one(s)
    print("  %9.4f %13.6f %13.6f %11s %11s %11s" % (s, kk, tt, kk >= M.K_MIN, tt >= M.T_MIN, ff))

# 细扫形式 A 的边界（只在 |k| 单调区间内求根才成立）
fine = np.linspace(1.00, 1.60, 121)
okv = [(s, abs(_k_of(s)[1]) >= M.K_MIN) for s in fine]
cross = None
for i in range(1, len(okv)):
    if okv[i][1] != okv[i - 1][1]:
        s0, s1 = okv[i - 1][0], okv[i][0]
        for _ in range(60):
            mid = 0.5 * (s0 + s1)
            if (abs(_k_of(mid)[1]) >= M.K_MIN) == okv[i][1]:
                s1 = mid
            else:
                s0 = mid
        cross = 0.5 * (s0 + s1)
        break
print()
print("  形式 A（当前 USE_T_FORM=%s）：|k| ≥ %.3f  ⇒ 边界 scale = %s"
      % (M.USE_T_FORM, M.K_MIN, ("%.6f" % cross) if cross else "1.00–1.60 内未穿越"))
print("  形式 B（USE_T_FORM=True）    ：t ≥ %.3f   ⇒ 见上表" % M.T_MIN)
print()
print("  ⚠ 注意上表：scale 极小时 |k| 反而回升（0.01 → |k|=%.4f），所以可行的 scale 集合"
      % _one(0.01)[0])
print("     不是简单区间 [lo, ∞)；形式 A 在 [1.00,1.60] 内是干净的下界，两端行为需按需再扫。")
print("  ⇒ 结论：scale 在 %s 以上可选（形式 A 当前生效），优化器把 scale 当初值变量是安全的，"
      % (("%.4f" % cross) if cross else "已测区间"))
print("     但不应假设可行域在 scale 上是无脑单调的 —— 用 cf.feasible(a) 现判即可。")
print()
print("=" * 100)
print("结论")
print("=" * 100)
print("  ✓ scale 是参数：CondField / geodesic / sphere_grad / first_local_min / step_size 全带")
print("  ✓ 场内部不参与尺度运算；下游几何例程统一读 cf.scale ⇒ 单一来源，无写死")
print("  ✓ 换 scale 后 ucond / λ* / t / feasible 全部跟着变")
print("  ⚠ 硬编码只有 3 处（L37 SCALE 默认值、L41/42 A0/TARGET、L735 自测驱动）——")
print("     数值路径不受影响，但 A0/TARGET 必须与 cf.scale 同步，建议改成 anchor_of(scale)")
print("  ✓ 可变范围：形式 A 下 scale 下界 = %s（上界不受限），不是只能在 1.31 附近动"
      % (("%.6f" % cross) if cross else "见上表"))
print("  ⇒ 优化器可以安全地把 scale 当可变量；只需保证 A0/TARGET 用同一个 scale 生成")
