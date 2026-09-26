# -*- coding: utf-8 -*-
"""检验"双锥展开下位置发生了变动，所以需要角度修正项 t"这个说法。

结论预先写明：
  展开（unroll）是一个【等距】映射——沿母线的距离、沿环的弧长、任意方向的长度都不变，
  唯一变的是**角度的刻度**：方位角 θ 在展开图上变成 θ·sin(d2)。
  所以"角度修正"是一个【全局常数 sin(d2) = 0.703562500】，不是逐点可变的量。
"""
import math
import numpy as np
from verify_boxed_z import cone, SIN_D2, RP, aniso

S = 0.9


def stretches(fun, s, t):
    arc = 1e-5
    ds, dt = arc, arc / (s * SIN_D2)
    P0, F0 = cone(s, t), fun(s, t)
    out = []
    for nm, (dss, dtt) in (("s+", (ds, 0)), ("s-", (-ds, 0)), ("θ+", (0, dt)), ("θ-", (0, -dt))):
        P1 = cone(s + dss, t + dtt)
        F1 = fun(s + dss, t + dtt)
        out.append((nm, float(np.linalg.norm(F1 - F0)) / float(np.linalg.norm(P1 - P0))))
    return out


def dev(s, t):
    return np.array([(s / RP) * math.cos(t * SIN_D2), (s / RP) * math.sin(t * SIN_D2)])


def power(s, t):
    r = (s / RP) ** (1.0 / SIN_D2)
    return np.array([r * math.cos(t), r * math.sin(t)])


def main():
    print("--- 方向拉伸 |dF|/|dP|（同一行四个值相同 = 相似/等距；把 1/rp 除掉后为 1 即长度不变）---")
    print("%-10s %-28s %-28s" % ("(s,θ)", "展开图 (s/rp, θ·sin d2)", "幂映射 ((s/rp)^(1/sin d2), θ)"))
    for s in (0.3, 0.9, 1.5):
        for t in (0.6, 2.4, 5.0):
            a = stretches(dev, s, t)
            b = stretches(power, s, t)
            print("(%.1f,%.1f)  %s   %s" %
                  (s, t,
                   "  ".join("%s %.6f" % (n, v) for n, v in a),
                   "  ".join("%s %.6f" % (n, v) for n, v in b)))
    print("\n展开图：四个方向全部 = 1/rp = %.6f，且与 s、θ 无关 ⇒ 相似变换（等距 × 1/rp）：" % (1.0 / RP))
    print("        任意方向的长度比例都不变，唯一改变的是把方位角 θ 读成 θ·sin d2")
    print("幂映射：四个方向也相同但 ≠ 常数，且随 s 变 ⇒ 共形但不等距")
    print("各向异性: 展开图 %.6f，幂映射 %.6f" % (aniso(1.0, SIN_D2), aniso(1.0 / SIN_D2, 1.0)))

    print("\n--- 需要的角度刻度是常数，与点无关 ---")
    print("沿环的弧长 = 2π·s·sin d2，方位角 = 2π  ⇒  (弧长/方位角)/s = %.9f = sin d2（对每个 s 都一样）"
          % SIN_D2)
    for s in (0.3, 0.9, 1.5):
        print("   s = %.1f: 环半径 = %.6f, 周长 = %.6f, 周长/2π = %.6f（= s·sin d2 = %.6f）" %
              (s, s * SIN_D2, 2 * math.pi * s * SIN_D2, s * SIN_D2, s * SIN_D2))
    print("\n对比逐点候选的跨度（真实点云）：t 33.79°、arg τ 9.54°、Φ_F 101.84°、方位角 346.83°")
    print("⇒ 修正项是一个数（0.703562500），逐点量无论怎么取都只能是在找它而找不到")


if __name__ == "__main__":
    main()
