# -*- coding: utf-8 -*-
"""检查 26：核对优化表 / nsjy_pipeline_analysis.md §8.2 / python/README.md 里记的 d2 与 rp 口径

要核的三件事：
  1. 文档写 1/sin(d2) = 1.1137（d2 = 44.713528°），但 1/sin(44.713528°) = 1.4213 ⇒ 谁对？
  2. nn_dn_sx.py:263 用的是 d2 = acos(axis_pca[1])（主轴与 +y 的夹角），
     而 C# 链用的是 d2 = 45 − (180/π)/N ⇒ 两套 d2 是不是同一个量？
  3. 文档记的 std(log rho) 最优/最差/PCA = 0.462495 / 0.742192 / 0.589057
     是在哪份点云上测的？我这边的 points2.json 给 0.431314 / 0.758946 / 0.561755。

运行: python pwx_d2_convention.py
"""
import json
import math

import numpy as np

RES = r"C:\Users\23128\My project (2)\Assets\Resources"


def load_points(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def pick(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return pick(o[k])
            return [[o["x"], o["y"], o["z"]]]
        return o
    return np.array(pick(raw), dtype=np.float64).reshape(-1, 3)


def pca_axis(X, center=True):
    Y = X - X.mean(axis=0) if center else X
    _, _, vt = np.linalg.svd(Y, full_matrices=False)
    return vt[0] / np.linalg.norm(vt[0])


def jh_d2(N, a1=1.0):
    """sjy.cs:29-43 的 float32 复刻。a1=1 → e = N."""
    e = np.float32(np.float32(N) ** np.float32(1.0 / a1))
    d1 = np.float32(math.asin(float(np.float32(e / np.float32(1.0 + e * e)))))
    return np.float32(45.0 - (float(d1) * 180.0 / math.pi)), float(d1)


print("=" * 100)
print("检查 26：d2 / rp 口径核对")
print("=" * 100)

# ── 1. 1/sin(d2) 到底是多少 ──────────────────────────────────────
print()
print("【1】文档写 1/sin(d2) = 1.1137（d2 = 44.713528°）；核对：")
print("-" * 100)
d2_deg = 44.713528
print("  1/sin(%.6f°) = 1/%.6f = %.6f   ← 直接算" % (d2_deg, math.sin(math.radians(d2_deg)),
                                                    1.0 / math.sin(math.radians(d2_deg))))
print("  1/sin(45°)   = %.6f   (= √2)" % (1.0 / math.sin(math.radians(45.0))))
print("  文档值       = 1.1137  ⇒ 反解 sin = %.6f ⇒ 对应角 = %.4f°"
      % (1.0 / 1.1137, math.degrees(math.asin(1.0 / 1.1137))))
print("  若把 44.713528 当【弧度】: 1/sin(44.713528 rad) = %.6f" % (1.0 / math.sin(d2_deg)))
print("  ⇒ 1.1137 既不是度也不是弧度的 1/sin(d2)。下面找出它真正的来源。")

# ── 2/3. 两套 d2 定义 + 点云扫描 ─────────────────────────────────
print()
print("【2】两套 d2 定义对照，以及 std(log rho) 地板的归属")
print("-" * 100)


def axis_floor(P, n=4000, beta=60.0):
    idx = np.arange(n)
    z = 1.0 - 2.0 * (idx + 0.5) / n
    th = math.pi * (1.0 + 5.0 ** 0.5) * idx
    r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
    V = np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)
    bs, ws, bl = np.inf, 0.0, np.inf
    for v in V:
        rr = np.linalg.norm(P - np.outer(P @ v, v), axis=1)
        sd = float(np.std(np.log(np.clip(rr, 1e-30, None))))
        ls = float(np.log(np.exp(beta * rr).sum()) / beta)
        bs, ws, bl = min(bs, sd), max(ws, sd), min(bl, ls)
    return bs, ws, bl


print("  %-18s %5s %14s %14s %12s %16s %16s" %
      ("点云", "N", "d2(C#:jh(1))", "d2=acos(ax.y)", "1/sin(C#)", "std最优", "std PCA"))
for name in ("points.json", "points2.json"):
    P = load_points(RES + "\\" + name)
    d2c, _ = jh_d2(len(P), 1.0)
    ax = pca_axis(P, True)
    d2n = math.degrees(math.acos(float(np.clip(ax[1], -1, 1))))
    inv_c = 1.0 / math.sin(math.radians(float(d2c)))
    bs, ws, bl = axis_floor(P)
    rr0 = np.linalg.norm(P - np.outer(P @ ax, ax), axis=1)
    print("  %-18s %5d %14.6f %14.6f %12.6f %16.6f %16.6f"
          % (name, len(P), float(d2c), d2n, inv_c, bs, float(np.std(np.log(rr0)))))
    print("      d2=acos(ax.y) 下 1/sin = %.6f   最优轴 soft_max = %.6f   PCA轴 soft_max = %.6f"
          % (1.0 / math.sin(math.radians(d2n)), bl,
             float(np.log(np.exp(60.0 * rr0).sum()) / 60.0)))
    print("      PCA 轴 = [%+.6f, %+.6f, %+.6f]  ax.y = %+.6f" % (ax[0], ax[1], ax[2], ax[1]))

print()
print("  文档记：std(log rho) 最优 0.462495 / 最差 0.742192 / PCA 0.589057   soft_max 最优 1.310911")
print("  实测   points.json 见上表 —— 对比即可判定文档那组数的归属。")

# ── 4. nn_dn_sx.py 的"现状复现"用的是哪个口径 ─────────────────────
print()
print("【3】nn_dn_sx.py 的『现状』基线到底复刻了什么")
print("-" * 100)
print("  其在 L263 取 d2 = acos(axis_pca[1])（主轴与 +y 夹角），在 L289-296 取")
print("      rho = ||perp(P, PCA轴)||;  rp = rho.max()")
print("  而 C# 链是 d2 = 45 − (180/π)/N，rp = max_i |tan(i·d2)|·(⊥伸展)")
print("  ⇒ 两者【d2 定义不同、rp 定义不同】，所以 README 里『C# 是 PCA 硬 max 的 35 倍』")
print("     这个比较不是同口径对照：分母是 nn_dn_sx 自己算的 rho.max()，")
print("     分子是另一份点云上的 C# rp。")
for name in ("points.json", "points2.json"):
    P = load_points(RES + "\\" + name)
    ax = pca_axis(P, True)
    rr = np.linalg.norm(P - np.outer(P @ ax, ax), axis=1)
    print("    %-14s PCA 轴硬 max rho = %.6f   rho 中位 = %.6f  max/med = %.4f"
          % (name, rr.max(), np.median(rr), rr.max() / np.median(rr)))
