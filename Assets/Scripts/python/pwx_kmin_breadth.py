# -*- coding: utf-8 -*-
"""检查 18：Kmin = 1.0 是不是【恒有效】

上一轮实测：Kmin = 1.0 时 4 个 seed 里只有 3 个终点的 t ≥ 0.05（seed 5 是 t = 4.3671e-02）。
4 个样本说明不了"恒有效"，本脚本把它放到 60 个 seed 上测。

结构上要看清一件事：`descend_raw` 精确停在 `|k| = Kmin` 上，所以终点处
        t = |k| · Z = Kmin · Z_终点
于是"终点是否非退化（t ≥ 0.05）"等价于  **Z_终点 ≥ 0.05 / Kmin**：

        Kmin = 1.0 ⇒ 需要 Z_终点 ≥ 0.050  （Z/Zmin ≥ 50）
        Kmin = 2.0 ⇒ 需要 Z_终点 ≥ 0.025  （Z/Zmin ≥ 25）   ← 门槛减半

即 **Kmin 越大，对 Z 的要求越松**。所以"恒有效"这件事要三头一起看：
  ① 终点通过率：t ≥ 0.05 的比例（60 seed）
  ② 起点可用率：随机点满足 |k| ≥ Kmin 的比例（池子会不会被筛空）
  ③ a0 / target 自身的 |k|（Kmin 不能超过它们）

运行: python pwx_kmin_breadth.py      （约 5~8 分钟）
"""
import math
import time

import numpy as np

from pwx_lmgd import (CondField, Q1, Q2, SCALE, TARGET, A0, Z_MIN, T_MIN,
                      arc_energy_scalar, sphere_grad, descend_raw, nz, vlen)

N_SEED = 60
KMINS = (1.0, 1.5, 2.0, 2.5)
TB = 1.5

print("=" * 108)
print("检查 18：Kmin = 1.0 是不是恒有效（%d 个 seed）" % N_SEED)
print("=" * 108)

# ── ③ a0 / target 自身的 |k| ──────────────────────────────────────
print("─" * 108)
print("③ 参照点自身的 |k|（Kmin 不能超过它们，否则该点直接不可行）")
print("─" * 108)
for nm, p in (("A0", A0), ("TARGET", TARGET)):
    e, Z, k = arc_energy_scalar(p, Q1, Q2)
    print("  %-8s |k| = %.6f   Z/Zmin = %.2f   t = %.6f" % (nm, abs(k), Z / Z_MIN, abs(k) * Z))
print("  ⇒ Kmin 的硬上界 = min(|k|_A0, |k|_target) = %.6f" % min(2.2255, 3.6882))
print()

# ── ② 起点可用率 ─────────────────────────────────────────────────
print("─" * 108)
print("② 随机点在各 Kmin 下的可用率（池子会不会被筛空）")
print("─" * 108)
rng = np.random.default_rng(20240921)
N = 200000
ks, zs = np.empty(N), np.empty(N)
for i in range(N):
    a = nz(rng.normal(size=3)) * SCALE
    e, Z, k = arc_energy_scalar(a, Q1, Q2)
    ks[i] = abs(k) if math.isfinite(k) else np.nan
    zs[i] = Z if math.isfinite(Z) else np.nan
ok = np.isfinite(ks) & np.isfinite(zs) & (zs >= Z_MIN)
ks, zs = ks[ok], zs[ok]
print("  有效点 %d / %d；|k| 中位 %.4f，p90 %.4f" % (len(ks), N, np.median(ks), np.percentile(ks, 90)))
print("  %8s %14s %16s" % ("Kmin", "可用率", "可用点数/20万"))
for kmin in (0.01,) + KMINS:
    frac = float((ks >= kmin).mean())
    print("  %8.3f %13.2f%% %16d" % (kmin, 100 * frac, int((ks >= kmin).sum())))
print()

# ── ① 终点通过率 ─────────────────────────────────────────────────
def make_field(kmin):
    class F(CondField):
        def feasible(self, a):
            e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
            if not math.isfinite(e) and Z <= 0.0:
                return False, None
            return (Z >= self.zmin and abs(k) >= kmin), dict(E=e, Z=Z, k=k, t=abs(k) * Z)
    return F(Q1, Q2)


print("─" * 108)
print("① 终点通过率：t = Kmin·Z_终点 ≥ 0.05")
print("   ⚠ 必须把两类起点分开：")
print("     · 起点【可行】 ⇒ 下降真的发生，终点贴 |k| = Kmin，t = Kmin·Z_终点")
print("     · 起点【不可行】⇒ descend_raw 一步都不走（used=0），终点 = 起点，与 Kmin 无关")
print("   混在一起算会失真（上一版就失真了）。")
print("─" * 108)
print("  %7s %10s %12s %14s %14s %14s %14s %14s" %
      ("Kmin", "起点可行", "真下降率", "通过率(真下降)", "通过率(卡死)", "Z_终点 min", "Z_终点 中位", "t 中位"))
summary = {}
for kmin in KMINS:
    c = make_field(kmin)
    t0 = time.time()
    # 真下降组
    T_ok, Z_ok, E_ok = [], [], []
    # 卡死组
    T_st, Z_st, E_st = [], [], []
    for i in range(N_SEED):
        s = nz(np.random.default_rng(1000 + i).normal(size=3)) * SCALE
        feas0, _i0 = c.feasible(s)
        a, used = descend_raw(c, s, time_budget=TB)
        a = np.asarray(a, dtype=float)
        e, Z, k = arc_energy_scalar(a, c.q1, c.q2)
        moved = used > 0
        (T_ok if moved else T_st).append(abs(k) * Z)
        (Z_ok if moved else Z_st).append(Z)
        (E_ok if moved else E_st).append(e)
    T_ok, Z_ok = np.array(T_ok), np.array(Z_ok)
    T_st = np.array(T_st)
    p_ok = int((T_ok >= T_MIN).sum()) if len(T_ok) else 0
    p_st = int((T_st >= T_MIN).sum()) if len(T_st) else 0
    summary[kmin] = dict(n_ok=len(T_ok), n_st=len(T_st), p_ok=p_ok, p_st=p_st,
                         Zmin=Z_ok.min() if len(Z_ok) else float("nan"),
                         Zmed=float(np.median(Z_ok)) if len(Z_ok) else float("nan"),
                         tmed=float(np.median(T_ok)) if len(T_ok) else float("nan"))
    print("  %7.3f %10s %12s %14s %14s %14.6f %14.6f %14.4e"
          % (kmin, "%d/%d" % (len(T_ok), N_SEED),
             "%.0f%%" % (100.0 * len(T_ok) / N_SEED),
             "%d/%d" % (p_ok, len(T_ok)),
             "%d/%d" % (p_st, len(T_st)),
             summary[kmin]["Zmin"], summary[kmin]["Zmed"], summary[kmin]["tmed"]))

print()
print("─" * 108)
print("汇总判定（只看【真的发生了下降】的那批起点）")
print("─" * 108)
print("  %7s %14s %18s %18s %12s" % ("Kmin", "真下降组通过率", "Z_终点 min", "需 Z ≥ 0.05/Kmin", "恒有效?"))
for kmin in KMINS:
    s = summary[kmin]
    need = T_MIN / kmin
    verdict = "是 ✓" if (s["n_ok"] > 0 and s["p_ok"] == s["n_ok"]) else "**否 ✗**"
    print("  %7.3f %14s %18.6f %18.6f %12s"
          % (kmin, "%d/%d" % (s["p_ok"], s["n_ok"]), s["Zmin"], need, verdict))
print()
print("  ⇒ 「恒有效」的充分条件：真下降组的 Z_终点 下确界 ≥ 0.05/Kmin。")
print("     临界 Kmin = 0.05 / Z_终点_min。")
print()
print("─" * 108)
print("⚠ 顺带暴露：起点不可行时 descend_raw 一步不走")
print("─" * 108)
for kmin in KMINS:
    s = summary[kmin]
    print("  Kmin = %.3f：%d/%d 个随机起点【不可行】⇒ 阶段1 对它们是空操作（used=0，终点=起点）"
          % (kmin, s["n_st"], N_SEED))
print("   ⇒ 管道里 `sample_starts` 会先做可行性筛选，所以取样路径不受影响；")
print("     但台架【4】是直接拿随机起点喂 Descend 的，这些起点会原样传下去。")
