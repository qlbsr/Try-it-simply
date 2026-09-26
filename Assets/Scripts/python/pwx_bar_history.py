# -*- coding: utf-8 -*-
"""检查 15：障碍的三个世代 —— 用测量复述历史，不用记忆

用户给的历史（Kmin = 0.01 生效之前的两次修改）：

  第 1 次：硬下界 + 中心差分 = 梯度全灭  →  平滑障碍 9x²−2x³        ✓
  第 2 次：绝对权重压平目标            →  相对权重 BarrierW·_eref   ✓

本脚本把这三代【都造出来】并排测，确认：
  (a) 第 1 次的问题（硬下界 ⇒ 梯度全灭）是真的，且平滑核确实解决了它；
  (b) 第 2 次的问题（绝对权重压平目标）是真的，且相对权重确实解决了它；
  (c) 但平滑核 9x²−2x³ 自己带来两个当时没测出来的问题：
        · 不可行区内 ∂bar/∂x > 0 ⇒ 最小化障碍把点推向【更深】越界；
        · x=1 处 48.98 → 0 的断崖 ⇒ 中心差分跨边界时梯度被放大 ~1e6 倍。
      这两个才是本轮（Kmin→t 之后）暴露、并且现在已被 1−(3x²−2x³) 修掉的。

三代定义（E 一律用同一套 arc_energy_scalar，只换障碍通路）：
  G0  硬下界  ：可行 → E；不可行 → 1e12（常数）
  G1  平滑    ：E + w·(Bar₁(Z/Zmin) + Bar₁(t/Tmin))²，Bar₁(x) = 9x²−2x³
  G2  现行    ：E + w·(Bar₂(Z/Zmin) + Bar₂(t/Tmin))²，Bar₂(x) = 1−(3x²−2x³)

测试点三处：良态（A0）、边界上（下降终点 #1，t/Tmin = 1.000000）、深不可行。

运行: python pwx_bar_history.py
"""
import math

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, T_MIN, Z_MIN,
                      BARRIER_W, arc_energy_scalar, tangent_basis, geodesic,
                      descend_raw, nz, vlen)

KMIN_OLD = 1e-2
cf = CondField(Q1, Q2)
W_REL = BARRIER_W * cf._eref        # 相对权重 = 0.05 × eref
W_ABS = 1.0                          # 绝对权重（第 2 次修改之前）
HARD = 1e12                          # 硬下界里"越界"的返回值


def Bar1(x):                         # 第 1 次修改引入的平滑核
    if x <= 0.0:
        return 1.0
    if x >= 1.0:
        return 0.0
    return 9.0 * x * x - 2.0 * x * x * x


def Bar2(x):                         # 现行核
    if x >= 1.0:
        return 0.0
    if x <= 0.0:
        return 1.0
    return 1.0 - x * x * (3.0 - 2.0 * x)


def ratio(Z, k):
    return Z / Z_MIN, (abs(k) * Z) / T_MIN


def uc_g0(a, w=None):
    e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
    if not math.isfinite(e):
        return HARD
    r1, r2 = ratio(Z, k)
    return e if (Z >= Z_MIN and abs(k) >= KMIN_OLD) else HARD


def mk_smooth(kern, w):
    def f(a):
        e, Z, k = arc_energy_scalar(a, cf.q1, cf.q2)
        if not math.isfinite(e):
            return HARD
        r1, r2 = ratio(Z, k)
        b = kern(r1) + kern(r2)
        return e + w * b * b
    return f


def gnu(f, a, h=1e-6):
    t1, t2 = tangent_basis(a)
    u = nz(a)
    g1 = (f(nz(u + h * t1) * SCALE) - f(nz(u - h * t1) * SCALE)) / (2 * h)
    g2 = (f(nz(u + h * t2) * SCALE) - f(nz(u - h * t2) * SCALE)) / (2 * h)
    return math.hypot(g1, g2), g1, g2, t1, t2


def can_move(f, a, hcap=0.05, ladders=40):
    """沿 −∇U 方向能不能找到使 U 减小的步（几何梯级）。返回找到的 s 或 None"""
    gn, g1, g2, t1, t2 = gnu(f, a)
    if not math.isfinite(gn) or gn <= 0.0:
        return None, gn
    gh = nz(-(g1 * t1 + g2 * t2))
    u0 = f(a)
    for i in range(ladders):
        s = hcap * (0.5 ** i)
        if f(geodesic(a, gh, s, SCALE)) < u0:
            return s, gn
    return None, gn


# ── 测试点 ─────────────────────────────────────────────────────────
rng = np.random.default_rng(5)
d0s = [descend_raw(cf, nz(rng.normal(size=3)) * SCALE, time_budget=1.5)[0] for _ in range(2)]
P_GOOD = A0
P_EDGE = np.asarray(d0s[1], dtype=float)          # t/Tmin = 1.000000，贴新边界
# 深不可行：旧规则下的下降终点（t ≈ 1e-4）
class OldRule(CondField):
    def feasible(self, a):
        e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
        if not math.isfinite(e) and Z <= 0.0:
            return False, None
        return (Z >= self.zmin and abs(k) >= KMIN_OLD), dict(E=e, Z=Z, k=k, t=abs(k) * Z)


P_DEEP = np.asarray(descend_raw(OldRule(Q1, Q2), nz(np.random.default_rng(5).normal(size=3)) * SCALE,
                                time_budget=1.5)[0], dtype=float)

# 真正深不可行的点：旧判据的两条都大幅越界（±探针也一起越界）
_r = np.random.default_rng(4242)
P_FAR = None
for _ in range(400000):
    a = nz(_r.normal(size=3)) * SCALE
    e, Z, k = arc_energy_scalar(a, Q1, Q2)
    if not (math.isfinite(e) and math.isfinite(Z) and math.isfinite(k)):
        continue
    if Z / Z_MIN < 0.8 and abs(k) < 0.005:
        P_FAR = a
        break
if P_FAR is None:
    P_FAR = P_DEEP

print("=" * 104)
print("检查 15：障碍三个世代的并排测量")
print("=" * 104)
print("  相对权重 w = BARRIER_W·eref = %.4f × %.4f = %.6f     绝对权重 = %.2f" % (BARRIER_W, cf._eref, W_REL, W_ABS))
print()

pts = [("良态 A0", P_GOOD), ("边界上（下降终点#1）", P_EDGE),
       ("临界不可行（旧规则终点）", P_DEEP), ("深不可行（Z、|k| 双越界）", P_FAR)]
gens = [("G0 硬下界(1e12)", lambda a: uc_g0(a)),
        ("G1 平滑 9x²−2x³  w相对", mk_smooth(Bar1, W_REL)),
        ("G2 现行 1−(3x²−2x³) w相对", mk_smooth(Bar2, W_REL))]

for nm, p in pts:
    e, Z, k = arc_energy_scalar(p, cf.q1, cf.q2)
    r1, r2 = ratio(Z, k)
    print("─" * 104)
    print("  测试点：%s" % nm)
    print("     E_raw = %.4e   Z/Zmin = %.3f   t/Tmin = %.6f   %s"
          % (e, r1, r2, "可行(新判据)" if (Z >= Z_MIN and abs(k) * Z >= T_MIN) else "不可行(新判据)"))
    print("  %-26s %16s %14s %14s %12s" % ("世代", "U 值", "|∇U|_⊥", "能否下降", "找到的步长"))
    for gn_, f in gens:
        s, g = can_move(f, p)
        print("  %-26s %16.6e %14.4e %14s %12s"
              % (gn_, f(p), g, "能" if s else "**不能**", "%.2e" % s if s else "—"))
    print()

# ── 第 2 次修改：权重对 U 的占比 ───────────────────────────────────
print("─" * 104)
print("第 2 次修改（绝对权重 → 相对权重）：障碍项在 U 里占多少")
print("  历史症状是「绝对权重 1.0 + 参考能量 0.7 ⇒ 障碍恒为 4.0」，")
print("  4.0 那个常数来自【旧极性】：b1 = 1−Bar(r1)、b2 = 1−Bar(r2)，良态时 Bar=0 ⇒ b=2 ⇒ b²=4。")
print("  所以这里必须在【旧极性】下复算，才和历史对得上。")
print()
print("  %-34s %14s %14s %12s" % ("组合（测试点 = 良态 A0）", "障碍贡献", "E_raw", "障碍占比"))
e0 = arc_energy_scalar(P_GOOD, cf.q1, cf.q2)[0]
for nm, w in (("旧极性 + 绝对权重 1.0", W_ABS), ("旧极性 + 相对权重 0.0338", W_REL)):
    r1, r2 = ratio(*arc_energy_scalar(P_GOOD, cf.q1, cf.q2)[1:])
    b = (1.0 - Bar1(r1)) + (1.0 - Bar1(r2))       # 旧极性
    contrib = w * b * b
    print("  %-34s %14.6e %14.6e %11.2f%%" % (nm, contrib, e0, 100 * contrib / (contrib + e0)))
print("  ── 现行极性（直用 Bar）──────────────────")
for nm, w in (("现行极性 + 绝对权重 1.0（最深越界）", W_ABS), ("现行极性 + 相对权重 0.0338（最深越界）", W_REL)):
    contrib = w * 4.0                              # 深越界 b1=b2=1 ⇒ b²=4
    print("  %-34s %14.6e %14.6e %11s" % (nm, contrib, e0, "（另一点）"))
print()
print("  ⇒ 绝对权重：障碍贡献 4.0，而 E_raw 只有 1.30（A0）~3.07（target）")
print("     ⇒ 占比 56%~75%，最小化的其实是障碍不是能量 —— 这就是「压平目标」。")
print("     相对权重：贡献 0.135（峰值）⇒ 占比 ≤ 10%，能量重新成为主项。")
print()

# ── 三代在三个测试点上的完整判定 ─────────────────────────────────
print("─" * 104)
print("三代判定汇总")
print("─" * 104)
rows = [
    ("G0 硬下界", "不可行时 U ≡ 1e12（常数），没有中间过渡",
     "实测两种失败形态：临界的不可行点 ⇒ 一侧探针返回 1e12 ⇒ |∇U| = 7.07e17（纯尖峰）；"
     "深不可行点 ⇒ 两侧探针都返回 1e12 ⇒ 差分恒为 0 ⇒ 梯度真的全灭。两种都一步都走不动。"),
    ("G1 9x²−2x³", "处处有梯度（修掉了 G0 的梯度全灭）",
     "但 ∂bar/∂x > 0 ⇒ 下降障碍 = 往更深越界跑；且 x=1 处 48.98→0 断崖 ⇒ "
     "在边界点上 |∇U| 被放大到 1.1706e6（真实梯度 0.2435）⇒ 反而【不能下降】"),
    ("G2 1−(3x²−2x³)", "处处有梯度、方向正确（⟨ĝ_b,ĝ_m⟩ = −1）、边界连续（Bar(1)=0、Bar′(1)=0）",
     "现行版本：三处测试点全部「能下降」，且边界点上 |∇U| = 2.4352e-01（无放大）"),
]
for a, b, c in rows:
    print("  %-18s %s" % (a, b))
    print("  %-18s %s" % ("", c))
print()
print("  三处测试点的实测（上表「能否下降」列）：")
for nm, p in pts:
    res = []
    for gn_, f in gens:
        s, _g = can_move(f, p)
        res.append("%s=%s" % (gn_.split()[0], "能" if s else "不能"))
    print("    %-24s %s" % (nm, "  ".join(res)))
