# -*- coding: utf-8 -*-
"""验证"概率场 <-> 焦点"这条闭环能不能精确走通（对应 BatchProbability / ExtractFoci / FitFocus）。

闭环： 已知 F1,F2,σ  ->  p_k = exp(-d_k²/(2σ²))  ->  d̂_k = σ·sqrt(-2 ln p_k)  ->  最小二乘重拟合 F̂_k
注意 ExtractFoci 反演的是【到单个焦点的距离】，不是 BatchProbability 里的 delta = d1+d2-2a
（delta 是"和"，只确定一条椭圆族，无法唯一反解两个焦点）。
"""
import math
import json
import numpy as np

PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points2.json"


def load_points(path=PTS):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def pick(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return pick(o[k])
            return [[o["x"], o["y"], o["z"]]]
        return o
    return np.array(pick(raw), dtype=float).reshape(-1, 3)


def fit_focus(P, d):
    """与 FitFocus 同一代数：减去第 0 个方程后线性最小二乘"""
    n = len(P)
    A = 2.0 * (P[1:] - P[0])
    rhs = (np.sum(P[1:] ** 2, axis=1) - np.sum(P[0] ** 2)) - (d[1:] ** 2 - d[0] ** 2)
    sol, *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return sol


def main():
    P = load_points()
    n = len(P)
    scale = float(np.linalg.norm(P, axis=1).mean())
    print("点数 N = %d，点云尺度（平均 |p|）= %.4f" % (n, scale))

    v3 = np.array([0.160096, 0.0, 0.987101])
    c_true = 0.30 * scale
    F1, F2 = c_true * v3, -c_true * v3
    d1 = np.linalg.norm(P - F1, axis=1)
    d2 = np.linalg.norm(P - F2, axis=1)
    print("真焦点 ±%.4f·v3；d1 ∈ [%.4f, %.4f]，d2 ∈ [%.4f, %.4f]" %
          (c_true, d1.min(), d1.max(), d2.min(), d2.max()))

    print("\n--- 1) 反演+重拟合，σ 的取值影响 ---")
    print("%8s %14s %14s %14s %14s" % ("σ", "5.26σ", "clamp 饱和点数", "|F̂1-F1|", "相对尺度"))
    for sigma in (0.2, 0.5, 1.0, 2.0):
        p1 = np.exp(-d1 ** 2 / (2 * sigma ** 2))
        p2 = np.exp(-d2 ** 2 / (2 * sigma ** 2))
        pc1 = np.clip(p1, 1e-6, 1 - 1e-6)
        pc2 = np.clip(p2, 1e-6, 1 - 1e-6)
        sat = int(np.sum(p1 < 1e-6) + np.sum(p2 < 1e-6))
        dh1 = sigma * np.sqrt(-2 * np.log(pc1))
        dh2 = sigma * np.sqrt(-2 * np.log(pc2))
        Fh1 = fit_focus(P, dh1)
        Fh2 = fit_focus(P, dh2)
        e1 = float(np.linalg.norm(Fh1 - F1))
        e2 = float(np.linalg.norm(Fh2 - F2))
        print("%8.2f %14.4f %14d %14.3e %14.3e" %
              (sigma, 5.2565 * sigma, sat, max(e1, e2), max(e1, e2) / scale))
        if sigma == 1.0:
            print("       （未 clamp 时的反演误差: max|d̂-d| = %.3e）" %
                  max(float(np.abs(dh1 - d1).max()), float(np.abs(dh2 - d2).max())))

    print("\n--- 2) 终点核对：BatchProbability 的 delta 能不能反解出焦点 ---")
    sigma = 1.0
    a = 2.0 * sigma / 2.0                       # 让 exp(-δ²/(8a²)) 的等效 σ_δ = 2a = 2σ
    delta = d1 + d2 - 2 * (a / 2)               # 任取一个椭圆参数
    p_comb = np.exp(-delta ** 2 / (8 * a * a))
    d_back = 2 * a * np.sqrt(-2 * np.log(np.clip(p_comb, 1e-6, 1 - 1e-6)))
    print("   delta 反演误差 max|d̂-delta| = %.3e  => 反演出来的确实是 delta（和），不是到焦点的距离"
          % float(np.abs(d_back - delta).max()))
    print("   用 delta 去 FitFocus 得到的不是焦点，而是把'和'当成'到某点距离'的最小二乘解（无几何意义）")


if __name__ == "__main__":
    main()
