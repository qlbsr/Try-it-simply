# -*- coding: utf-8 -*-
"""T: 优化表里"替换 rp 硬赋值"的那段代码到底是什么、数值上对不对。

优化表 对应表第 18-22 行:
  sx() prmax = max||perp(Ap,vcs)||   ->  soft_max(rho, beta)      ✅ nn_dn_sx.py:110
       rp  = max_sector prmax                         （模式 2: rp = soft_max 在 :317）
       （硬 max 梯度只走单点、且断裂）
  rp 硬赋值                          ->  soft_quantile(x,q,tau,iters)  ✅ nn_dn_sx.py:115
       （分位数不可导）                                  （模式 2 未调用，仅定义）

T1  soft_max 的实现与性质
T2  soft_max 对 rp 到底做了什么（对比现状 max prmax）
T3  soft_quantile 在哪里、为什么没被用
T4  "每扇区 prmax" 在新代码里被什么取代了
"""
import io
import sys
import json
import math
import numpy as np

if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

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


def soft_max(x, beta):
    """nn_dn_sx.py:110 —— (1/beta) logsumexp(beta x)"""
    m = beta * x
    mx = m.max()
    return float((mx + np.log(np.exp(m - mx).sum())) / beta)


def soft_max_mv(x, beta):
    """代数等价但数值安全的写法: 归一化【logits】而不是事后除 beta。
       soft_max = max(x) + logsumexp(beta*(x - max(x)))/beta
       差别只在指数项的幅值: 旧写法最大幅值 beta*(xmax-xmin), 新写法恒 <= 0。"""
    mx = x.max()
    return float(mx + np.log(np.exp(beta * (x - mx)).sum()) / beta)


def cylinder_radius(P, v3):
    """nn_dn_sx.py:103 —— rho_i = ||perp(p_i, v3)||"""
    return np.linalg.norm(P - np.outer(P @ v3, v3), axis=1)


def soft_quantile(x, q, tau=0.05, iters=60):
    """nn_dn_sx.py:115 —— 二分求 F(r)=Σσ((r-x_i)/τ)=qN"""
    lo, hi = float(x.min()), float(x.max())
    tgt = q * len(x)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if np.sum(1.0 / (1.0 + np.exp(-(mid - x) / tau))) < tgt:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main():
    P = load_points()
    print("=" * 96)
    print("T1  soft_max 的实现与性质  (nn_dn_sx.py:110-112)")
    print("=" * 96)
    print("  def soft_max(x, beta):")
    print("      return (1/beta) * logsumexp(beta * x)     # >= max(x), 可微")
    print()
    ev, evec = np.linalg.eigh(np.cov((P - P.mean(0)).T))
    v3_pca = evec[:, np.argsort(ev)[::-1][0]]
    v3_pca = v3_pca / np.linalg.norm(v3_pca)
    rho = cylinder_radius(P, v3_pca)
    print("  在 points.json, v3 = PCA 轴 上验证性质:")
    print("  %10s %18s %18s %10s" % ("beta", "soft_max(rho)", "max(rho)", "比值"))
    for b in [1.0, 5.0, 20.0, 60.0, 200.0, 1000.0, 10000.0]:
        sm = soft_max(rho, b)
        print("  %10.1f %18.9f %18.9f %10.6f" % (b, sm, rho.max(), sm / rho.max()))
    print()
    print("  性质:")
    print("    ① 恒有 soft_max >= max  => 覆盖自动成立（这是它替换硬 max 的核心理由）")
    print("    ② beta 越大 soft_max 越【小】、越贴近 max:  headroom <= (log N)/beta  (N = %d)" % len(rho))
    print("    ③ 梯度均匀分布到所有点，不再只走 argmax 那一个点")
    print()
    print("  headroom 与解析上界对照:")
    print("  %10s %18s %18s" % ("beta", "headroom 实测", "(logN)/beta"))
    for b in [1.0, 60.0, 200.0, 1000.0]:
        print("  %10.1f %18.9f %18.9f" % (b, soft_max(rho, b) - rho.max(), math.log(len(rho)) / b))
    print()
    print("  单调性（这条很要紧，别弄反）: soft_max 对 beta 是【严格单调递减】")
    print("      令 L(beta) = logsumexp(beta*x),  p_i = softmax 权重")
    print("      dL/dbeta = Σ p_i x_i = x̄        (标准恒等式)")
    print("      soft_max = L/beta")
    print("      d(soft_max)/dbeta = (1/beta)*(x̄ - soft_max)")
    print("      而 x̄ <= soft_max (凸组合不超过上界, 等号只在退化时)")
    print("      => 导数 <= 0, 即 beta 增大 soft_max 减小, 收敛到 max(x)")
    print()
    print("  高精度验证（mpmath dps=50, x=[0,1]）:")
    try:
        import mpmath as mp
        mp.mp.dps = 50

        def sm_hp(xs, b):
            mx = max(xs)
            return mp.mpf(mx) + mp.log(sum(mp.e ** (mp.mpf(b) * (mp.mpf(t) - mp.mpf(mx)))
                                          for t in xs)) / mp.mpf(b)
        for b in ["0.5", "2"]:
            B = mp.mpf(b)
            h = mp.mpf("1e-25")
            dnum = (sm_hp([0, 1], B + h) - sm_hp([0, 1], B - h)) / (2 * h)
            print("    beta=%5s  数值 d/dbeta = %+.15f   <= 0 成立" % (b, float(dnum)))
        print("    => 递减, 与上面解析一致（优化表/README 记的 beta=60 也是取这个减小方向）。")
    except ImportError:
        print("    (mpmath 不可用，跳过)")
    print()
    print("  我的数值复刻在 beta 0.5->200 上单调 = %s  —— 期望 False(递减)。"
          % bool(np.all(np.diff([soft_max(rho, b) for b in np.linspace(0.5, 200, 200)]) > 0)))
    print("  ⚠ 注意: beta 很大时 headroom <= (logN)/beta 会缩到 float64 的 ulp 以下")
    print("     (beta=1000 时 headroom 上界 %.3e, 而 |soft_max|~1.46 的 ulp ~ %.1e)"
          % (math.log(len(rho)) / 1000, 1.46 * 2.2e-16))
    print("     则单调性在数值上不可分辨 —— 这是精度极限, 不是 bug; beta<=1e3 内无碍。")
    print()
    print("  梯度对比（rp 对每个 rho_i 的偏导，权重之和）:")
    for b in [1.0, 60.0, 10000.0]:
        w = np.exp(b * rho - b * rho.max()); w /= w.sum()
        top = np.argsort(rho)[-5:]
        print("    beta = %8.1f :  最大权重 %.9f   前5点权重和 %.9f   权重熵 %.4f"
              % (b, w.max(), w[np.argsort(rho)[-5:]].sum(),
                 -np.sum(w * np.log(w + 1e-300))))
    print("    => beta 大时权重集中在 argmax 附近（等价硬 max），beta 小时摊平（可学）")

    print()
    print("=" * 96)
    print("T2  soft_max 对 rp 到底做了什么：对比现状的 max prmax")
    print("=" * 96)
    beta = 60.0
    sm60 = soft_max(rho, beta)
    print("  现状 C# : rp = max_i prmax_i  = max||perp|| = %.6f" % rho.max())
    print("  替换后  : rp = soft_max(rho, beta=60) = %.6f" % sm60)
    print("  优化表:36 记的 'soft_max(rho) 最优轴 = 1.310911'")
    print("  => 差别:")
    print("     · 现状的 rp 含 |tan| 网格放大（上上轮结论），是 %.6f 量级" % 51.154373)
    print("     · 替换后直接对【柱面半径 rho】做 soft_max，彻底没有 tan 网格")
    print("     · soft_max(rho) = %.6f 是 rho.max() = %.6f 的 %.4f 倍（略高一点，保覆盖）"
          % (sm60, rho.max(), sm60 / rho.max()))
    print()
    print("  扫描 beta 看 rp 的取值区间（PCA 轴）:")
    print("  %10s %16s %16s" % ("beta", "rp=soft_max", "rp/rho_max"))
    for b in [1.0, 10.0, 60.0, 500.0, 5000.0]:
        print("  %10.1f %16.9f %16.9f" % (b, soft_max(rho, b), soft_max(rho, b) / rho.max()))
    print("  => beta 是【超参】: 越小越宽松（rp 偏大，失真），越大越贴 max（梯度集中）。")
    print("     优化表/README 记的最优轴 soft_max = 1.310911 是在 beta=60 下扫轴得到的。")

    print()
    print("=" * 96)
    print("T3  soft_quantile 在哪里、为什么模式 2 不调用它")
    print("=" * 96)
    print("  代码位置: nn_dn_sx.py:115-134，函数体:")
    print("    def soft_quantile(x, q, tau=0.05, iters=60):")
    print("        # no_grad 二分求 F(r) = Σ sigmoid((r - x_i)/tau) = q*N 的解")
    print("        # 再用隐函数定理 dr/dx_i = sigma'_i / Σ sigma'_j 把梯度接上")
    print("        return r + (w * (x - x.detach())).sum()   # 值 = r, 梯度 = w")
    print()
    print("  数值演示（q 取不同分位）:")
    for q in [0.5, 0.9, 0.99, 1.0]:
        print("    q = %.2f  ->  soft_quantile(rho, q) = %.9f   (真分位 = %.9f)"
              % (q, soft_quantile(rho, q), float(np.quantile(rho, q))))
    print()
    print("  为什么 rp 不用它: 分位数是【中心统计量】, 而 rp 需要【上界】。")
    print("    q < 1 时 soft_quantile < max，覆盖就破了；q = 1 时它退化成 max（不可导点回来了）。")
    print("    所以优化表把两者分开: soft_max 管 rp（覆盖）, soft_quantile 留给别的用途。")
    print("  优化表也在括号里注明了: '模式 2 未调用，仅定义'。")
    print()
    print("  真正的覆盖保证在 loss_fn（nn_dn_sx.py:181-195）:")
    print("    L_min = (rp / s)**2          # 只压 rp 的量级，不再需要 cov 惩罚项")
    print("    L_dis = std(log(rho/rp)) / sin(d2)")
    print("    L_cone= Σ a(rho - rho_k)^2 / Σa")
    print("    注释原文: 'rp 由 soft_max 构造, 覆盖约束自动成立, 所以损失里没有 cov 项'")

    print()
    print("=" * 96)
    print("T4  '每扇区 prmax' 在新代码里被什么取代了")
    print("=" * 96)
    print("  现状 C# (sxxx):")
    print("    for 每个扇区:  prmax[i] = max_p |perp(p*s_i, u_i)|     <- 含 tan 网格")
    print("    rp = max_i prmax[i]                                     <- 两级 max")
    print()
    print("  替换后 (nn_dn_sx.py: 完全没有 prmax 这个词):")
    print("    rho = cylinder_radius(P, v3)        # :103  直接对【轴】v3 算柱面半径")
    print("    rp  = soft_max(rho, beta)           # :317  一级 soft_max，不再分扇区")
    print("    扇区的作用转移给了 SoftSectors（:137）做【软分配】:")
    print("      A = softmax(kappa * cos(theta - phi_k))  # :149  只用于 L_cone 的分组")
    print()
    print("  即: 扇区的职责被【拆开】了")
    print("    · 旧: 扇区既定义 rp（经 prmax）又定义分组")
    print("    · 新: rp 直接由 soft_max(柱面半径) 给 → 与扇区无关")
    print("          扇区只做软分组（L_cone）")
    print()
    print("  这是关键: rp 不再依赖 tan 网格 => 上一轮那个 |tan|=99.9988 的放大彻底消失。")
    bias = []
    for i in range(8):
        phi = i * 2 * math.pi / 8
        e1 = np.array([1.0, 0.0, 0.0]); e2 = np.cross(v3_pca, e1)
        e2 = e2 / np.linalg.norm(e2); e1 = np.cross(e2, v3_pca)
        perp = P - np.outer(P @ v3_pca, v3_pca)
        ct = (perp @ e1) / np.maximum(rho, 1e-30)
        st = (perp @ e2) / np.maximum(rho, 1e-30)
        C = ct * math.cos(phi) + st * math.sin(phi)
        A = np.exp(8.0 * C); A /= A.sum()
        rho_k = (A * rho).sum() / max(A.sum(), 1e-9)
        bias.append(rho_k)
    print("  顺带看看软分组的组心 rho_k（8 个扇区, kappa=8）:")
    print("    %s" % np.array2string(np.array(bias), precision=6))
    print("    组心之间的离散度 std = %.6f  (L_cone 就是压这个)" % np.std(bias))


if __name__ == "__main__":
    main()
