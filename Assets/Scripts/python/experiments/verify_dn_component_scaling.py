# -*- coding: utf-8 -*-
"""AC: 用户的问题 —— v3 只有 xz 分量时, 逐坐标乘 (v3.x, 1, v3.z) 有没有问题?

命题 P1  逐坐标乘 = 绕 v3 的各向异性缩放?
命题 P2  v3.y = 0 时这步是不是就无害了?
命题 P3  正确的"绕 v3 缩放"是什么, 与逐坐标乘差多少?
命题 P4  逐坐标乘的可逆性 / 信息损失
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

D2 = 44.7135272767
THETA2 = math.radians(17.975500)
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"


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


def R_axis(v3, phi):
    """绕 v3 转 phi 的旋转矩阵 (Rodrigues)"""
    v = v3 / np.linalg.norm(v3)
    K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + math.sin(phi) * K + (1 - math.cos(phi)) * (K @ K)


def main():
    print("=" * 96)
    print("AC1  逐坐标乘到底是什么变换")
    print("=" * 96)
    print("  dn 改后:  q = s * (p.x*v3.x, p.y, p.z*v3.z)")
    print("  写成矩阵: q = s * diag(v3.x, 1, v3.z) * p")
    print()
    v3 = np.array([0.160096347460, 0.0, 0.987101392730])
    M = np.diag([v3[0], 1.0, v3[2]])
    ev = np.linalg.eigvals(M)
    print("  v3 = [%+.9f, %+.9f, %+.9f]" % tuple(v3))
    print("  矩阵 diag(v3.x, 1, v3.z) 的特征值 = %s" % np.array2string(np.sort(ev), precision=9))
    print("  det = %.9f   (det=0 表示不可逆)" % np.linalg.det(M))
    print("  奇异值 = %s" % np.array2string(np.linalg.svd(M, compute_uv=False), precision=9))
    print()
    print("  逐坐标乘的权重:  x 分量权重 = v3.x = %.6f" % v3[0])
    print("                   z 分量权重 = v3.z = %.6f" % v3[2])
    print("                   y 分量权重 = 1")
    print("  => y 方向被【单独】对待, 完全不受 v3 影响 —— 这就是问题所在:",
          "v3.y=0" if abs(v3[1]) < 1e-12 else "v3.y!=0")

    print()
    print("=" * 96)
    print("AC2  正确的『绕 v3 分解』缩放公式")
    print("=" * 96)
    print("  把 p 分解为  p = (p·v3)v3 + p_perp")
    print("  沿轴缩放 a 倍、垂直方向缩放 b 倍:")
    print("     q = a*(p·v3)*v3 + b*(p - (p·v3)*v3)")
    print("  这是【唯一】与『绕 v3 的旋转』对易的各向异性缩放。")
    print()
    print("  权重检验 (q_i / p_i, 对单位坐标轴):")
    for name, e in [("ex", np.array([1.0, 0, 0])), ("ey", np.array([0, 1.0, 0])), ("ez", np.array([0, 0, 1.0]))]:
        # 正确公式在 a=b=1 时应给 e 本身
        par = e @ v3
        q_ab = 1.0 * par * v3 + 1.0 * (e - par * v3)
        q_comp = np.array([e[0] * v3[0], e[1], e[2] * v3[2]])
        print("    %s: 正确公式(a=b=1) = [%+.6f,%+.6f,%+.6f]   逐坐标乘 = [%+.6f,%+.6f,%+.6f]"
              % (name, q_ab[0], q_ab[1], q_ab[2], q_comp[0], q_comp[1], q_comp[2]))
    print()
    print("  => a=b=1 时正确公式恒等 (什么都不做), 而逐坐标乘给出 diag(v3.x,1,v3.z)·e ≠ e。")
    print("     这就是两者的本质差别: 逐坐标乘【在 s=1 时也不是恒等变换】。")

    print()
    print("=" * 96)
    print("AC3  对易性检验: 逐坐标乘 与 绕 v3 旋转 是否对易?")
    print("=" * 96)
    print("  如果逐坐标乘是『绕 v3 的缩放』, 它必须与绕 v3 的任何旋转对易。")
    print("  (因为『绕 v3 缩放』不应依赖你在绕 v3 的哪个方位上)")
    print()
    Mc = np.diag([v3[0], 1.0, v3[2]])
    p = np.array([0.5, 0.3, 0.7])
    print("  取一个点 p = [%.2f, %.2f, %.2f], 扫绕 v3 的方位角 phi:" % tuple(p))
    print("  %10s %22s %22s %14s" % ("phi(deg)", "R^-1*M*R*p", "M*p (与 phi 无关)", "差"))
    for pd in [0, 30, 60, 90, 120, 180]:
        R = R_axis(v3, math.radians(pd))
        lhs = R.T @ Mc @ R @ p
        rhs = Mc @ p
        print("  %10.1f %22s %22s %14.6f"
              % (pd, "[%+.6f,%+.6f,%+.6f]" % tuple(lhs), "[%+.6f,%+.6f,%+.6f]" % tuple(rhs),
                 np.linalg.norm(lhs - rhs)))
    print()
    print("  => R^-1 M R 随 phi 变化 => 逐坐标乘【不与绕 v3 的旋转对易】")
    print("     所以它【不是】绕 v3 的操作。")

    print()
    print("=" * 96)
    print("AC4  v3.y = 0 是不是就没事了? 重点是 x 分量的下场")
    print("=" * 96)
    print("  逐坐标乘把 x 乘上 v3.x。v3.y=0 时 v3 在 xz 平面, 写成 v3 = (sin φ, 0, cos φ):")
    print("  %10s %14s %14s %16s %18s" % ("φ(deg)", "v3.x", "v3.z", "x 权重", "x 被压掉的倍数"))
    for phd in [0, 10, 30, 45, 60, 80, 89, 90]:
        ph = math.radians(phd)
        vx, vz = math.sin(ph), math.cos(ph)
        print("  %10.1f %14.9f %14.9f %16.9f %18s"
              % (phd, vx, vz, vx, "∞ (归零)" if abs(vx) < 1e-9 else "%.3f" % (1.0 / max(vx, 1e-12))))
    print()
    print("  => v3 越靠 +z (φ -> 0), v3.x -> 0, x 分量被乘得越狠, 最终【归零】。")
    print("     而 v3 -> +z 恰恰是 rp 变大时 th2 给出的方向 (前面算过: rp=51.15 时 v3.x=0.0045)。")
    print("     所以 v3.y=0 恰恰【不能】免除这个问题 —— x 和 z 都还在, 只是 x 被 v3.x 压、")
    print("     z 被 v3.z≈1 保留。这是一个【单方向的压扁】。")
    print()
    print("  v3.y=0 唯一免除的情形: v3 = (0,1,0) —— 但 th2 造出的 v3 的 y 分量恒为 0,")
    print("  且 th2 的 x 分量恒非零, 所以 (0,1,0) 不会出现; 而 v3=(0,0,1) 会让 x 全归零。")

    print()
    print("=" * 96)
    print("AC5  实测: 逐坐标乘 vs 正确的 par/perp 缩放, 对点云做了什么")
    print("=" * 96)
    P = load_points()
    print("  %-30s %12s %12s %12s %16s" % ("变换", "x std", "y std", "z std", "第三奇异值"))
    def stats(Q, tag):
        Y = Q - Q.mean(0)
        sv = np.linalg.svd(Y, compute_uv=False)
        print("  %-30s %12.6f %12.6f %12.6f %16.6f" % (tag, Q[:, 0].std(), Q[:, 1].std(), Q[:, 2].std(), sv[2]))
    stats(P, "原始点云")
    v3s = np.array([0.160096347460, 0.0, 0.987101392730])
    stats(P * np.array([v3s[0], 1.0, v3s[2]]), "逐坐标乘 v3*")
    v3c = np.array([0.004499545466, 0.0, 0.999989876994])
    stats(P * np.array([v3c[0], 1.0, v3c[2]]), "逐坐标乘 现状v3(rp=51.15)")
    # 正确的等比例缩放 (a=b=s) 恒等于 p*s, 取 s=1 就是恒等
    stats(P, "正确公式 a=b=1 (恒等)")
    # 只撑开垂直方向 (a=1, b=2)
    par = P @ v3s
    Qperp = np.outer(par, v3s) + 2.0 * (P - np.outer(par, v3s))
    stats(Qperp, "正确公式 a=1,b=2 (撑圆盘)")
    print()
    print("  => 逐坐标乘把第三奇异值从 %.4f 压到 %.4f / %.4f"
          % (np.linalg.svd(P - P.mean(0), compute_uv=False)[2],
             np.linalg.svd(P * np.array([v3s[0], 1, v3s[2]]) - (P * np.array([v3s[0], 1, v3s[2]])).mean(0), compute_uv=False)[2],
             np.linalg.svd(P * np.array([v3c[0], 1, v3c[2]]) - (P * np.array([v3c[0], 1, v3c[2]])).mean(0), compute_uv=False)[2]))
    print("     而正确的 par/perp 缩放不丢维度。")

    print()
    print("=" * 96)
    print("AC6  那 dn 到底该怎么写")
    print("=" * 96)
    print("  你想要的语义: 『把点沿 v3 的径向拉出去 s 倍』")
    print("  正确的 par/perp 写法:")
    print("      float par = Vector3.Dot(p, v3);")
    print("      Vector3 q = par * s * v3 + (p - par * v3) * s;")
    print("  但这个式子【恒等于 p * s】:")
    par = P @ v3s
    lhs = np.outer(par * 2.0, v3s) + 2.0 * (P - np.outer(par, v3s))
    rhs = P * 2.0
    print("      与 p*2 的最大偏差 = %.3e  => 完全一样" % np.abs(lhs - rhs).max())
    print()
    print("  所以:  dn 原来的 (p.x*s, p.y*s, p.z*s) 【本来就是对的】, 不需要乘 v3。")
    print("         『径向缩放』= 均匀缩放, 对任何轴都一样。")
    print()
    print("  如果你要的是『沿轴不动、只把垂直方向撑开 s 倍』, 那是另一个操作:")
    print("      Vector3 q = par * v3 + (p - par * v3) * s;      // a=1, b=s")
    print("  这个操作【确实依赖 v3】, 而且是合理的几何操作 (拉圆盘)。上面 AC5 里 a=1,b=2 那行就是它。")
    print()
    print("  一句话:")
    print("    逐坐标乘 v3 分量 = 沿坐标轴压扁 (非几何, 依坐标系)  -> 不要用")
    print("    p * s            = 绕任意轴的径向缩放 (= 均匀缩放)   -> 原来的写法")
    print("    par*v3 + perp*s  = 沿轴不动, 撑开垂直方向            -> 若真要区分轴向/径向才用")


if __name__ == "__main__":
    main()
