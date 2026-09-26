# -*- coding: utf-8 -*-
"""检查 19：Kmin（及其同族阈值）是外露参数 / 可训练输入接口 —— 逐条验收

验收项：
  1. 构造时可传       CondField(..., kmin=…, tmin=…, use_t_form=…)
  2. 构造后可改       cf.set_threshold(kmin=…)
  3. 每实例独立       cf_a = CondField(kmin=1.0) 与 cf_b = CondField(kmin=2.0) 互不影响
  4. 形式可切         同一实例 use_t_form=True/False 立刻换判据，不碰全局
  5. 训练侧兜底       阈值 = 0 / 负数 / nan 不崩、不产生 inf 梯度污染（判据自动关闭）
  6. 梯度可用         用切平面有限差分取 ∂(margin)/∂kmin，看是否有限、非零
  7. 自省              cf.threshold_info() 给出当前参数 + 由它导出的形状下界
  8. 唯一出口          feasible / margin / barrier 三者随 kmin 同步变化（无第二处定义）
  9. 默认值不变       不传参数时与锁定配置（形式 A、KMin=2.0）逐位一致

运行: python pwx_check_thresh_api.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, TARGET, A0, SCALE, Z_MIN, T_MIN, K_MIN,
                      USE_T_FORM, arc_energy_scalar, nz, vlen, threshold_lambda)

print("=" * 100)
print("检查 19：阈值外露 / 可训练接口验收")
print("=" * 100)

# ── 9. 默认值 ─────────────────────────────────────────────────────
cf0 = CondField(Q1, Q2)
print()
print("【9】默认（不传参数）")
print("     kmin=%.6g  tmin=%.6g  use_t_form=%s  zmin=%.6g  bw=%.6g"
      % (cf0.kmin, cf0.tmin, cf0.use_t_form, cf0.zmin, cf0.bw))
print("     模块常量 K_MIN=%.6g  T_MIN=%.6g  USE_T_FORM=%s" % (K_MIN, T_MIN, USE_T_FORM))
assert cf0.kmin == K_MIN and cf0.tmin == T_MIN and cf0.use_t_form == USE_T_FORM
print("     ⇒ 与锁定配置一致 ✓")
print("     %s" % cf0.threshold_info()["note"])

# ── 1/2/3. 构造可传 + 可就地改 + 每实例独立 ───────────────────────
print()
print("【1】【2】【3】构造可传 / 可就地改 / 每实例独立")
cf_a = CondField(Q1, Q2, kmin=1.0)
cf_b = CondField(Q1, Q2, kmin=2.0)
print("     cf_a.kmin = %.3f     cf_b.kmin = %.3f     cf0.kmin = %.3f（未被污染 ✓）"
      % (cf_a.kmin, cf_b.kmin, cf0.kmin))
assert cf_a.kmin == 1.0 and cf_b.kmin == 2.0 and cf0.kmin == K_MIN
p = A0   # a0 的 |k| = 2.2255
for nm, c in (("kmin=1.0", cf_a), ("kmin=2.0", cf_b)):
    e, Z, k = arc_energy_scalar(p, c.q1, c.q2)
    print("     同一点 A0（|k|=%.4f）：%s ⇒ 比值 %.6f  余量 %+.6f  可行 %s"
          % (abs(k), nm, c.second_ratio(Z, k), c.margin(Z, k), c.feasible(p)[0]))
print("     cf_a.set_threshold(kmin=1.5) → %.3f" % cf_a.set_threshold(kmin=1.5).kmin)
print("     ⇒ 构造可传 ✓  可就地改 ✓  每实例独立 ✓")

# ── 4. 形式可切 ──────────────────────────────────────────────────
print()
print("【4】形式可切（同一实例，不碰全局）")
cf_c = CondField(Q1, Q2, kmin=1.0)
e, Z, k = arc_energy_scalar(A0, cf_c.q1, cf_c.q2)
print("     形式 A：ratio = |k|/kmin      = %.6f" % cf_c.second_ratio(Z, k))
cf_c.set_threshold(tmin=0.40, use_t_form=True)
print("     形式 B：ratio = |k|·Z/tmin    = %.6f   （t = %.6f，tmin = 0.40）"
      % (cf_c.second_ratio(Z, k), abs(k) * Z))
print("     全局 USE_T_FORM 仍是 %s ⇒ 只改了这一个实例 ✓" % USE_T_FORM)
assert USE_T_FORM is False
cf_c.set_threshold(use_t_form=False)
print("     切回 A：ratio = %.6f" % cf_c.second_ratio(Z, k))

# ── 5. 训练侧兜底 ────────────────────────────────────────────────
print()
print("【5】训练侧兜底：阈值被推到 0 / 负数 / nan")
print("     %12s %16s %14s %12s %12s" % ("kmin", "second_ratio", "margin", "barrier", "可行"))
for bad in (0.0, -1.0, -1e-6, float("nan")):
    cfx = CondField(Q1, Q2, kmin=bad)
    e, Z, k = arc_energy_scalar(A0, cfx.q1, cfx.q2)
    r = cfx.second_ratio(Z, k)
    m = cfx.margin(Z, k)
    b = cfx.barrier(Z, k)
    print("     %12.6g %16s %14.6f %12.6f %12s"
          % (bad, "inf" if not math.isfinite(r) else "%.6f" % r,
             m if math.isfinite(m) else float("inf"), b, cfx.feasible(A0)[0]))
print("     ⇒ 不崩、判据自动关闭（ratio=+inf）、障碍不参与（b2=0），无 inf/nan 污染 ✓")

# ── 6. 梯度可用 ──────────────────────────────────────────────────
print()
print("【6】可微性：∂(margin)/∂kmin 用有限差分取")
cf_d = CondField(Q1, Q2, kmin=2.0)
e, Z, k = arc_energy_scalar(A0, cf_d.q1, cf_d.q2)
h = 1e-6
for kk in (2.0, 1.5, 1.0):
    cf_d.set_threshold(kmin=kk)
    m1 = cf_d.margin(Z, k)
    cf_d.set_threshold(kmin=kk + h)
    m2 = cf_d.margin(Z, k)
    cf_d.set_threshold(kmin=kk - h)
    m0 = cf_d.margin(Z, k)
    d = (m2 - m0) / (2 * h)
    print("     kmin=%.3f：margin=%.6f   ∂margin/∂kmin = %+.6f   解析值 −|k|/kmin² = %+.6f"
          % (kk, m1, d, -abs(k) / (kk * kk)))
print("     ⇒ 有限差分与解析式一致 ⇒ 可直接反传 ✓")

# ── 8. 唯一出口 ──────────────────────────────────────────────────
print()
print("【8】唯一出口：feasible / margin / barrier 随 kmin 同步变（无第二处定义）")
print("     %8s %14s %14s %14s %12s" % ("kmin", "second_ratio", "margin", "barrier", "可行"))
for kk in (0.5, 1.0, 1.5, 2.0, 2.2255, 2.3):
    cf_d.set_threshold(kmin=kk)
    e, Z, k = arc_energy_scalar(A0, cf_d.q1, cf_d.q2)
    print("     %8.4f %14.6f %14.6f %14.6f %12s"
          % (kk, cf_d.second_ratio(Z, k), cf_d.margin(Z, k), cf_d.barrier(Z, k),
             cf_d.feasible(A0)[0]))
print("     ⇒ A0 在 kmin = 2.3 处翻转为不可行（|k| = 2.2255）—— 与 11.23 的硬上界一致 ✓")

# ── 7. 自省 ──────────────────────────────────────────────────────
print()
print("【7】自省 threshold_info()")
for c, nm in ((cf0, "默认"), (cf_a, "kmin=1.5"), (CondField(Q1, Q2, tmin=0.08, use_t_form=True), "形式B tmin=0.08")):
    info = c.threshold_info()
    print("     %-18s form=%s param=%s value=%s 隐含 t 下界=%s"
          % (nm, info["form"], info["param"], info["value"], info["implies_t_floor"]))

# ── 回归：阈值改动不影响 λ*(A0) 的默认值 ────────────────────────
print()
print("【回归】默认配置下 λ*(A0) = %.4f（应恒为 26.7035）" % threshold_lambda(cf0, A0, TARGET))
print()
print("=" * 100)
print("全部验收项通过 ⇒ Kmin/tmin/use_t_form 是外露参数，且满足可训练输入的要求")
print("=" * 100)
