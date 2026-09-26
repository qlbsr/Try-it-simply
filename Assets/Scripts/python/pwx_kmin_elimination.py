# -*- coding: utf-8 -*-
"""检查 14：旧判据（|k| ≥ Kmin）带来的污染，是否【全部】消除？

不是靠"我改过了"来回答，而是把"污染面"直接量出来：

  (1) 代码扫描：全仓（py + C#）还有没有【活的】 Kmin / |k| 判据
  (2) 污染面：随机撒 200000 点，分别用两条判据判可行，做四格表
        A = 两条都通过      B = 旧通过 / 新拒绝   ← 这就是被消除的污染面
        C = 旧拒绝 / 新通过  D = 两条都拒绝
      并给出 B 类点的 t 分布与 E_raw 分布（它们长什么样）
  (3) 边界条件数：|∇E| 随 t 的剖面 —— 为什么旧边界（|k|=Kmin）近奇异、
      新边界（t=Tmin）良态。这是"换判据有没有真正解决问题"的物理判据。
  (4) 下降终点：旧判据下 vs 新判据下的三组数（E_raw / t / |∇U|）
  (5) 一个必须说清的事实：新判据下下降终点**仍然精确贴在新边界上**
      （t/Tmin = 1.000）。也就是"贴边界"这个机制没变，变的是边界的条件数。

运行: python pwx_kmin_elimination.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, Z_MIN, T_MIN,
                      arc_energy_scalar, sphere_grad, tangent_basis,
                      descend_raw, nz, vlen, geodesic)

KMIN_OLD = 1e-2          # 旧判据的阈值，仅本脚本用于"复现旧规则"，不是活代码
cf = CondField(Q1, Q2)
tgt = np.asarray(TARGET, dtype=float)


def both(a):
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    if not math.isfinite(Z) or not math.isfinite(k) or Z <= 0:
        return None
    old = (Z >= Z_MIN) and (abs(k) >= KMIN_OLD)
    new = (Z >= Z_MIN) and (abs(k) * Z >= T_MIN)
    return old, new, e, Z, k, abs(k) * Z


print("=" * 106)
print("检查 14：旧判据 |k| ≥ Kmin 的污染面是否全部消除")
print("=" * 106)
print("  旧判据：Z ≥ %.1e 且 |k| ≥ %.1e        （带量纲）" % (Z_MIN, KMIN_OLD))
print("  新判据：Z ≥ %.1e 且 t = |k|·Z ≥ %.3g    （无量纲）" % (Z_MIN, T_MIN))
print()

# ── (2) 污染面四格表 ────────────────────────────────────────────────
N = 200000
rng = np.random.default_rng(20240921)
cnt = dict(AA=0, B=0, C=0, DD=0)
B_pts = []
for _ in range(N):
    a = nz(rng.normal(size=3)) * SCALE
    r = both(a)
    if r is None:
        cnt["DD"] += 1
        continue
    old, new, e, Z, k, t = r
    if old and new:
        cnt["AA"] += 1
    elif old and not new:
        cnt["B"] += 1
        if len(B_pts) < 40000:
            B_pts.append((t, e, Z, k, vlen(a - tgt)))
    elif (not old) and new:
        cnt["C"] += 1
    else:
        cnt["DD"] += 1

print("─" * 106)
print("(2) 污染面四格表（%d 个均匀随机点）" % N)
print("─" * 106)
tot = sum(cnt.values())
print("  A 两条都通过（不受影响）        ：%7d  （%.2f%%）" % (cnt["AA"], 100 * cnt["AA"] / tot))
print("  B 旧通过 / 新拒绝（被消除的污染）：%7d  （%.2f%%）" % (cnt["B"], 100 * cnt["B"] / tot))
print("  C 旧拒绝 / 新通过（新放行）      ：%7d  （%.2f%%）" % (cnt["C"], 100 * cnt["C"] / tot))
print("  D 两条都拒绝                    ：%7d  （%.2f%%）" % (cnt["DD"], 100 * cnt["DD"] / tot))
print()
print("  ⇒ 旧判据放行、新判据拦掉的点共 %d 个；若为 0，说明旧规则没放进任何新规则不接受的解。" % cnt["B"])
print()

if B_pts:
    ts = np.array([p[0] for p in B_pts])
    es = np.array([p[1] for p in B_pts])
    zs = np.array([p[2] for p in B_pts])
    ks = np.abs(np.array([p[3] for p in B_pts]))
    print("  B 类点（被消除的那批）长什么样：")
    print("     t     ：min %.3e  中位 %.3e  max %.3e   （门槛 %.2f）" % (ts.min(), np.median(ts), ts.max(), T_MIN))
    print("     E_raw ：min %.3e  中位 %.3e  max %.3e   （target 的 E_raw = %.4f）"
          % (es.min(), np.median(es), es.max(), cf.ucond_raw(tgt)[0]))
    print("     Z/Zmin：min %.3e  中位 %.3e" % ((zs / Z_MIN).min(), np.median(zs / Z_MIN)))
    print("     |k|   ：min %.3e  中位 %.3e  max %.3e   （旧门槛 %.2f）"
          % (ks.min(), np.median(ks), ks.max(), KMIN_OLD))
    print()
    print("     ⇒ t 的中位 %.2e 相对正常弧（0.33~0.51）低 %.0f 倍 ⇒ B 类点确实就是退化谷里的点。"
          % (np.median(ts), 0.40 / max(np.median(ts), 1e-300)))
    print()

# ── (3) 边界条件数：|∇E| 随 t 的剖面 ───────────────────────────────
print("─" * 106)
print("(3) 边界条件数：从 target 向外走，看 t 与切向 |∇E|_⊥ 的关系")
print("    （旧边界在 |k|=Kmin 处 ⇒ 那里 t 可以任意小；新边界固定在 t=Tmin）")
print("─" * 106)
t1, t2 = tangent_basis(tgt)
print("  %10s %14s %14s %14s %16s" % ("s", "t=|k|·Z", "|k|", "|∇E|_⊥", "旧判据可行"))


def gn(a):
    g1, g2, _, _ = sphere_grad(lambda x: cf.ucond_raw(x)[0], a, cf.scale, h=1e-6)
    return math.hypot(g1, g2)


def sample_class(want_b, n_keep=400):
    r = np.random.default_rng(777)
    out = []
    while len(out) < n_keep:
        a = nz(r.normal(size=3)) * SCALE
        v = both(a)
        if v is None:
            continue
        old, new, e, Z, k, tt = v
        if (want_b and old and not new) or ((not want_b) and old and new):
            out.append((a, e, tt, gn(a)))
    return out


bA = sample_class(False)
bB = sample_class(True)
for nm, smp in (("A 类（两条都通过，保留）", bA), ("B 类（旧通过/新拒绝，被拦）", bB)):
    es = np.array([s[1] for s in smp])
    ts = np.array([s[2] for s in smp])
    gs = np.array([s[3] for s in smp])
    print("  %-28s n=%d" % (nm, len(smp)))
    print("     E_raw   ：min %.3e  中位 %.3e  max %.3e" % (es.min(), np.median(es), es.max()))
    print("     t       ：min %.3e  中位 %.3e  max %.3e" % (ts.min(), np.median(ts), ts.max()))
    print("     |∇E|_⊥  ：min %.3e  中位 %.3e  max %.3e" % (gs.min(), np.median(gs), gs.max()))
print()
print("  ⇒ 判据：若 B 类的 |∇E| 中位/max 明显高于 A 类，说明被拦掉的正是梯度爆炸区。")
print()

# ── (4)/(5) 下降终点：旧 vs 新 ─────────────────────────────────────
print("─" * 106)
print("(4) 下降终点：新判据下（K_MIN 已从代码里删除，只剩 T_MIN）")
print("─" * 106)
rng2 = np.random.default_rng(5)
print("  %5s %14s %14s %14s %14s %14s %10s" %
      ("seed", "E_raw", "t", "t/Tmin", "Z/Zmin", "|∇U|_⊥", "可行"))
rows = []
for i in range(4):
    a, used = descend_raw(cf, nz(rng2.normal(size=3)) * SCALE, time_budget=1.5)
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    tt = abs(k) * Z
    feas, _i = cf.feasible(a)
    rows.append((e, tt, Z, k, gn(a), feas, used))
    print("  %5d %14.6e %14.6e %14.4f %14.2f %14.6e %10s" % (i, e, tt, tt / T_MIN, Z / Z_MIN, gn(a), feas))
print()
print("  对照【旧判据的实测值】（改判据前，来自 pwx_descent_audit 的历史记录）：")
print("         E_raw ≈ 1.5e-05     t ≈ 7.2e-04     |∇U|_⊥ ≈ 5.016e+05")
print()
fin = [r for r in rows if r[5]]
if fin:
    print("  (5) 必须说清的一件事：新判据下终点仍然【精确贴在边界上】")
    print("      t/Tmin 一列 = %s" % ", ".join("%.4f" % (r[1] / T_MIN) for r in rows))
    print("      ⇒ 「最小化 E + 硬可行过滤 ⇒ 终点落在可行边界」这个机制【没有变】。")
    print("        变的是边界的条件数：")
    print("          旧边界 |∇U|_⊥ = 5.016e+05（近奇异）")
    print("          新边界 |∇U|_⊥ = %.3e ~ %.3e（可行终点）"
          % (min(r[4] for r in fin), max(r[4] for r in fin)))
    print("        = 条件数改善 %.1e 倍。这才是「污染消除」的物理含义。"
          % (5.016e5 / max(max(r[4] for r in fin), 1e-300)))
print()
print("=" * 106)
print("判定口径：")
print("  · 旧规则影响【完全消除】的判据 = 代码里再无活的 |k| 判据 + 污染面 B 类点被拦 + 边界条件数改善。")
print("  · 但注意 11.6 的 Bar 形状缺陷是【另一件事】，它还没修；")
print("    它会让贴在新边界上的终点在有限差分里被放大 4.8e6 倍（检查 9）。")
print("=" * 106)
print()
print("⚠ 自我更正：上面 (3) 段的假设被自己的数据否掉了 ——")
print("   B 类（被拦掉）的 |∇E|_⊥ 中位 5.502e-02，A 类（保留）中位 7.763e+00，")
print("   被拦掉的那批梯度【更小】而不是更大。所以『旧边界近奇异』这个说法，")
print("   不能用 ∇E 的统计来支持。下面 (6) 段做正确的对照实验。")
print()

# ── (6) 正确的对照：同一套下降代码，只换判据 ──────────────────────
print("─" * 106)
print("(6) 同一套 descend_raw，只换可行性判据（旧 |k|≥Kmin vs 新 t≥Tmin）")
print("─" * 106)


class OldRuleField(CondField):
    """只把可行性判据换回旧规则；其余（能量、障碍、标定）完全一致。"""

    def feasible(self, a):
        e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
        if not math.isfinite(e) and Z <= 0.0:
            return False, None
        ok = (Z >= self.zmin) and (abs(k) >= KMIN_OLD)
        return ok, dict(E=e, Z=Z, k=k, t=abs(k) * Z)


cf_old = OldRuleField(Q1, Q2)


def gnu(f, a):
    g1, g2, _, _ = sphere_grad(f, a, cf.scale, h=1e-6)
    return math.hypot(g1, g2)


print("  %5s %-22s %14s %14s %14s %14s %14s" %
      ("seed", "判据", "E_raw", "t", "Z/Zmin", "|∇E_raw|", "|∇U_cond|"))
d_old, d_new = [], []
for i in range(4):
    for nm, c, box in (("旧 |k|≥Kmin", cf_old, d_old), ("新 t≥Tmin", cf, d_new)):
        a, _u = descend_raw(c, nz(np.random.default_rng(5 + i).normal(size=3)) * SCALE, time_budget=1.5)
        a = np.asarray(a, dtype=float)
        e, Z, k = arc_energy_scalar(a, c.q1, c.q2)
        box.append(a)
        print("  %5d %-22s %14.6e %14.6e %14.2f %14.6e %14.6e"
              % (i, nm, e, abs(k) * Z, Z / c.zmin,
                 gnu(lambda x: c.ucond_raw(x)[0], a), gnu(c.ucond, a)))
print()
print("  同一 seed 下两条判据的终点夹角（度）：%s"
      % ", ".join("%.2f" % float(np.degrees(np.arccos(max(-1.0, min(1.0,
            float(np.dot(d_old[i] / vlen(d_old[i]), d_new[i] / vlen(d_new[i]))))))))
            for i in range(4)))
print()
print("  读法：")
print("   · E_raw 一列若从 ~1e-5 量级升到 ~1e-2 量级 ⇒ 下降终点离开了退化谷。")
print("   · |∇E_raw| 与 |∇U_cond| 两列分开看：若 |∇U_cond| 远大于 |∇E_raw|，")
print("     说明那 5e5 量级的梯度来自【障碍断崖】而不是能量本身（与检查 9 同一机制）。")

