# -*- coding: utf-8 -*-
"""复核 ComplexAngleSolver 这段：复数解有几个、取相位+折叠后是不是同一个角、
   以及这个角随 d2 怎么变（"合理角度"的判据）。

方程（sjy.cs / sjysjy.cs 里的 F）：
    F(θ,α) = 4·atan(π sinα / sinθ)² + 4π² sin²α·cot²θ − cos²α ,   Cot = cos/sin, Atan 取主值
"""
import cmath
import math

D2 = 44.7135272767


def F(z, a):
    s = cmath.sin(z)
    return 4 * cmath.atan(math.pi * math.sin(a) / s) ** 2 + \
           4 * math.pi ** 2 * math.sin(a) ** 2 * (cmath.cos(z) / s) ** 2 - math.cos(a) ** 2


def b_root(a):
    """实方程: 4 atan²(π sin a / cosh b) − 4π² sin²a tanh²b − cos²a = 0"""
    g = lambda b: (4 * math.atan(math.pi * math.sin(a) / math.cosh(b)) ** 2
                   - 4 * math.pi ** 2 * math.sin(a) ** 2 * math.tanh(b) ** 2
                   - math.cos(a) ** 2)
    lo, hi = 0.0, 8.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def fold(a2):
    a2 = abs(a2)
    return math.pi - a2 if a2 > math.pi / 2 else a2


def main():
    a = math.radians(D2)
    b = b_root(a)
    print("--- 1) 复根 ---")
    print("b = %.7f  =>  θ = ±π/2 ± %.7fi" % (b, b))
    for z in (complex(math.pi / 2, b), complex(math.pi / 2, -b),
              complex(-math.pi / 2, b), complex(-math.pi / 2, -b)):
        ph = cmath.phase(z)
        print("   θ = %+.4f %+.4fi   |F| = %.3e   Phase = %+.6f rad = %+9.6f°  折叠后 = %.6f°"
              % (z.real, z.imag, abs(F(z, a)), ph, math.degrees(ph), math.degrees(fold(ph))))
    print("   周期: F(θ+2π) = F(θ)（有 sin/cot），且 F(−θ) = F(θ) ⇒ 解集 = {±π/2 ± bi + 2πk}")
    print("   实轴最小 F = 4·atan²(π sinα) − cos²α = %.4f > 0 ⇒ 实轴上【无解】"
          % (4 * math.atan(math.pi * math.sin(a)) ** 2 - math.cos(a) ** 2))
    print("   相位角 θ2 = atan(2b/π) = %.6f° = %.9f rad" %
          (math.degrees(math.atan(2 * b / math.pi)), math.atan(2 * b / math.pi)))

    print("\n--- 2) θ2 随 d2 怎么变（若是锥角，必须随 d2 单调变化）---")
    print("%8s %12s %12s %14s" % ("d2(°)", "b", "θ2(°)", "sin θ2"))
    prev = None
    lo, hi = None, None
    for d in [15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 43.0, D2, 44.9]:
        aa = math.radians(d)
        bb = b_root(aa)
        t2 = math.degrees(math.atan(2 * bb / math.pi))
        lo = t2 if lo is None else min(lo, t2)
        hi = t2 if hi is None else max(hi, t2)
        print("%8.4f %12.6f %12.6f %14.9f" % (d, bb, t2, math.sin(math.radians(t2))))
    print("d2 在 15°→44.9° 变化 29.9°，θ2 只在 %.4f°→%.4f° 变 %.4f°" % (lo, hi, hi - lo))
    print("对照: asin(cos30°/π) = %.6f°，d2 = %.6f°，差 %.2f 倍" %
          (math.degrees(math.asin(math.cos(math.radians(30)) / math.pi)), D2, D2 / (hi - lo)))


if __name__ == "__main__":
    main()
