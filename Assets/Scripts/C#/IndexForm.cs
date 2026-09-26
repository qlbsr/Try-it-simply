// IndexForm.cs —— Jacobi 场二阶变分（Morse 指标形式），独立于 uvs / 透镜链
//
// 从 C#/v2sjy.cs 的 LensVolumeSimple 里搬出来（那边只留 V/ABCDE 用得到的部分）。
// 输入是【两条曲线】（弧的折线点列）+ 球半径，不依赖任何 uvs 语义。
// 用 UnityEngine.Vector3 的约定（magnitude / sqrMagnitude / normalized / Vector3.Dot）。
//
// 数学口径
// --------
//   能量泛函      E(gam) = ½∫|gam'|²ds
//   二阶变分      d²E = ∫ [ |grad_s V|² − <R(V,gam')gam', V> ] ds   （gam 为测地线时）
//   球面（半径 R_s，K = 1/R_s²）： R(V,gam')gam' = K·V_perp  =>  <...> = |V_perp|²/R_s²
//   于是          I(V,V) = ∫ [ |grad_s V_perp|² − |V_perp|²/R_s² ] ds
//
// 三条必须知道的限制（全部实测过，见 log 11.29 / 11.29b / 11.29c）
//   1. **只对法向场取规范**：指标形式在 V -> V + f(s)·gam' 下【不是】不变的。
//      实测（大圆、端点为零的切向分量）：I 从 1.4992 变成 2.9396。
//      所以本实现一律先投到法向：V -> V_perp = V − <V,gam'>gam'。
//      （"端点为零就规范无关"的说法是错的，已更正。）
//   2. **基准曲线必须是测地线**，指标形式才是能量泛函的 Hessian。弧不是测地线时，
//      这个量只能当"类 Hessian 诊断"，不是严格的二阶变分。
//   3. **最近点对应可能退化**：在弧的渐屈线附近最近点映射的 dv*/ds 会爆，
//      实测 |grad_s V|² 尖峰比 6868×、积分被最大的 5 个点占 64% => 数值不可用。
//      所以本实现同时输出三项质量指标，调用方必须自己检查。
using System;
using System.Collections.Generic;
using UnityEngine;

public static class IndexForm
{
    /// <summary>两条曲线的点对应方式</summary>
    public enum Correspondence
    {
        /// <summary>按各自归一化弧参数对应（两曲线共享端点时端点残差为 0）</summary>
        SameParameter = 0,
        /// <summary>最近点（法向）对应。可能不光滑，看 SpikeRatio</summary>
        NearestPoint = 1,
    }

    public struct Result
    {
        public bool Ok;
        public string Note;

        // ---- 二阶变分 ----
        public double IFlat;        // 环境 = R^3（曲率项 0）
        public double ISphere;      // 环境 = 半径 R_s 球面
        public double Kinetic;      // ∫|grad_s V_perp|² ds
        public double Potential;    // ∫−|V_perp|²/R_s² ds

        // ---- 逐点（长度 = 基准曲线点数）----
        public double[] S;
        public double[] D;          // |V|
        public double[] Jperp2;     // |V_perp|²
        public double[] Key;        // |grad_s V_perp|²
        public double[] UJacobi;    // −|V_perp|²/R_s²
        public double[] Cumulative; // 累加 I(s)

        // ---- ★ 直接喂给 totalGrad 第 4 槽的两个场 ----
        /// <summary>|U_Jacobi| = |V_perp|²/R_s²（已取幅值，恒 >= 0）</summary>
        public double[] UJacobiAbs;
        /// <summary>LogNormalize(UJacobiAbs)，排除两端后压到 [0,1]。可直接进 totalGrad。</summary>
        public double[] WjNorm;
        /// <summary>归一化用的对数跨度，供诊断：跨度极小 ⇒ 该场近似常数 ⇒ 加进去等于加常数</summary>
        public double WjLogSpan;

        // ---- 质量指标（调用方必须看这三个）----
        public double EndStart;          // |V(t=0)|，应 ~0
        public double EndEnd;            // |V(t=1)|，应 ~0
        public double TangentRatio;      // 投影【前】的 |V_par|max / |V|max
        public double SpikeRatio;        // |grad_s V|²max / 中位，应 < ~10
        public double Top5Concentration; // 积分里最大的 5 个点占比，应 < ~0.3
        public int ZeroCrossings;        // 累加 I(s) 的零点数（共轭点）
        public double DMinInterior;      // d(s) 内部最小值（≈0 表示穿零 => 共轭/焦散）
    }

    /// <summary>
    /// 计算二阶变分。arcA 是基准曲线（点列），arcB 是相邻曲线。
    /// scale = 球半径 R_s（曲面环境的曲率 K = 1/R_s^2）。
    /// </summary>
    public static Result Compute(IList<Vector3> arcA, IList<Vector3> arcB,
                                 double scale, Correspondence corr = Correspondence.SameParameter)
    {
        var r = new Result();
        if (arcA == null || arcB == null || arcA.Count < 3 || arcB.Count < 3)
        {
            r.Note = "点数不足（需 >= 3）";
            return r;
        }
        int N = arcA.Count;

        var PA = new Vector3[N];
        for (int i = 0; i < N; i++) PA[i] = arcA[i];
        var s = new double[N];
        for (int i = 1; i < N; i++) s[i] = s[i - 1] + (PA[i] - PA[i - 1]).magnitude;
        if (s[N - 1] <= 1e-15) { r.Note = "基准曲线退化为一点"; return r; }

        // ---- 对应：取 J[i] ----
        var J = new Vector3[N];
        if (corr == Correspondence.SameParameter)
        {
            for (int i = 0; i < N; i++)
            {
                double u = (double)i / (N - 1);
                double f = u * (arcB.Count - 1);
                int k0 = (int)Math.Floor(f);
                int k1 = Math.Min(k0 + 1, arcB.Count - 1);
                double w = f - k0;
                J[i] = (arcB[k0] * (float)(1 - w) + arcB[k1] * (float)w) - PA[i];
            }
        }
        else
        {
            // 最近点：暖启动 + 局部窗，避免全局 argmin 在渐屈线附近跳变
            int M = Math.Max(arcB.Count, 16) * 8;
            var PB = new Vector3[M];
            for (int j = 0; j < M; j++)
            {
                double u = (double)j / (M - 1);
                double f = u * (arcB.Count - 1);
                int k0 = (int)Math.Floor(f);
                int k1 = Math.Min(k0 + 1, arcB.Count - 1);
                double w = f - k0;
                PB[j] = arcB[k0] * (float)(1 - w) + arcB[k1] * (float)w;
            }
            double vh = 1.0 / (M - 1);
            double win = 60.0 * vh;
            int iPrev = 0;
            for (int i = 0; i < N; i++)
            {
                double uMid = (double)iPrev / (M - 1);
                int lo = (int)Math.Max(0, Math.Round((uMid - win) * (M - 1)));
                int hi = (int)Math.Min(M - 1, Math.Round((uMid + win) * (M - 1)));
                int best = lo; double bd = double.MaxValue;
                for (int j = lo; j <= hi; j++)
                {
                    double dd = (PB[j] - PA[i]).sqrMagnitude;
                    if (dd < bd) { bd = dd; best = j; }
                }
                iPrev = best;
                J[i] = PB[best] - PA[i];
            }
        }

        // ---- 切向 / 法向分解 ----
        var gam = new Vector3[N];
        for (int i = 0; i < N; i++)
        {
            int a = Math.Max(i - 1, 0), b = Math.Min(i + 1, N - 1);
            Vector3 g = PA[b] - PA[a];
            gam[i] = (g.magnitude > 1e-15f) ? g.normalized : Vector3.zero;
        }
        var Jperp = new Vector3[N];
        double tanMax = 0, dMax = 0;
        for (int i = 0; i < N; i++)
        {
            double pr = Vector3.Dot(J[i], gam[i]);
            Vector3 par = gam[i] * (float)pr;
            Jperp[i] = J[i] - par;
            double pn = par.magnitude;
            double dn = J[i].magnitude;
            if (pn > tanMax) tanMax = pn;
            if (dn > dMax) dMax = dn;
        }
        r.TangentRatio = (dMax > 0) ? tanMax / dMax : 0;

        // ---- grad_s V_perp（沿基准曲线差分后再投影掉切向）----
        var gJ = new Vector3[N];
        for (int i = 0; i < N; i++)
        {
            int a = Math.Max(i - 1, 0), b = Math.Min(i + 1, N - 1);
            double h = s[b] - s[a];
            if (h <= 1e-15) { gJ[i] = Vector3.zero; continue; }
            Vector3 d = (Jperp[b] - Jperp[a]) * (float)(1.0 / h);
            gJ[i] = d - gam[i] * (float)Vector3.Dot(d, gam[i]);
        }

        // ---- 逐点量 ----
        double K = 1.0 / Math.Max(scale * scale, 1e-30);
        r.S = s;
        r.D = new double[N];
        r.Jperp2 = new double[N];
        r.Key = new double[N];
        r.UJacobi = new double[N];
        r.Cumulative = new double[N];
        for (int i = 0; i < N; i++)
        {
            r.D[i] = J[i].magnitude;
            r.Jperp2[i] = Jperp[i].sqrMagnitude;
            r.Key[i] = gJ[i].sqrMagnitude;
            r.UJacobi[i] = -K * r.Jperp2[i];
        }

        // ---- 积分（梯形）----
        double kin = 0, pot = 0;
        for (int i = 1; i < N; i++)
        {
            double w = s[i] - s[i - 1];
            kin += 0.5 * (r.Key[i] + r.Key[i - 1]) * w;
            pot += 0.5 * (r.UJacobi[i] + r.UJacobi[i - 1]) * w;
            r.Cumulative[i] = r.Cumulative[i - 1]
                            + 0.5 * (r.Key[i] + r.Key[i - 1]) * w
                            + 0.5 * (r.UJacobi[i] + r.UJacobi[i - 1]) * w;
        }
        r.Kinetic = kin; r.Potential = pot;
        r.IFlat = kin;
        r.ISphere = kin + pot;

        // ---- ★ 给 totalGrad 第 4 槽用的两个场 ----
        r.UJacobiAbs = new double[N];
        for (int i = 0; i < N; i++) r.UJacobiAbs[i] = Math.Abs(r.UJacobi[i]);
        r.WjNorm = LogNormalizeInterior(r.UJacobiAbs, 0.02, 0.98);
        r.WjLogSpan = InteriorLogSpan(r.UJacobiAbs, 0.02, 0.98);

        // ---- 质量指标 ----
        r.EndStart = r.D[0];
        r.EndEnd = r.D[N - 1];
        var sortedKey = new double[N];
        Array.Copy(r.Key, sortedKey, N);
        Array.Sort(sortedKey);
        double med = sortedKey[N / 2];
        r.SpikeRatio = (med > 1e-300) ? sortedKey[N - 1] / med : 0;

        var contrib = new double[N - 1];
        double tot = 0;
        for (int i = 1; i < N; i++)
        {
            contrib[i - 1] = 0.5 * (r.Key[i] + r.Key[i - 1]) * (s[i] - s[i - 1]);
            tot += contrib[i - 1];
        }
        Array.Sort(contrib);
        double top5 = 0;
        for (int i = Math.Max(0, contrib.Length - 5); i < contrib.Length; i++) top5 += contrib[i];
        r.Top5Concentration = (tot > 1e-300) ? top5 / tot : 0;

        int zc = 0;
        for (int i = 1; i < N; i++) if (r.Cumulative[i] * r.Cumulative[i - 1] < 0) zc++;
        r.ZeroCrossings = zc;

        double dmin = double.MaxValue;
        for (int i = 1; i < N - 1; i++) if (r.D[i] < dmin) dmin = r.D[i];
        r.DMinInterior = (N > 2) ? dmin : 0;

        r.Ok = true;
        r.Note = string.Format(
            "{0}: I_sphere={1:E4} (kin {2:E4} + pot {3:E4}); ends {4:E2}/{5:E2} spike {6:E1} top5 {7:P0}",
            corr, r.ISphere, kin, pot, r.EndStart, r.EndEnd, r.SpikeRatio, r.Top5Concentration);
        return r;
    }

    // =================================================================
    //  归一化工具（给 totalGrad 第 4 槽用）
    // =================================================================

    /// <summary>
    /// 内部对数跨度：只取 [qLo, qHi] 分位之间的值。跨度极小意味着该场近似常数。
    /// </summary>
    public static double InteriorLogSpan(double[] v, double qLo = 0.02, double qHi = 0.98)
    {
        if (v == null || v.Length < 3) return 0.0;
        double lo, hi;
        QuantileRange(v, qLo, qHi, out lo, out hi);
        return hi - lo;
    }

    static void QuantileRange(double[] v, double qLo, double qHi, out double lo, out double hi)
    {
        int N = v.Length;
        var t = new double[N];
        for (int i = 0; i < N; i++) t[i] = Math.Log(Math.Max(Math.Abs(v[i]), 1e-30));
        Array.Sort(t);
        int iLo = (int)Math.Floor(qLo * (N - 1));
        int iHi = (int)Math.Ceiling(qHi * (N - 1));
        if (iLo < 0) iLo = 0;
        if (iHi > N - 1) iHi = N - 1;
        if (iHi <= iLo) iHi = Math.Min(N - 1, iLo + 1);
        lo = t[iLo]; hi = t[iHi];
    }

    /// <summary>
    /// Log 归一化到 [0,1]，尺度取自 **[qLo, qHi] 分位**（默认 2%~98%），超出的截断到端点。
    ///
    /// ⚠ 为什么不能只用 min/max：
    ///   1. V_perp 在两端严格为 0（实测 4e-34）；若把这两个 0 计入 log 尺度，
    ///      跨度被拉开 30+ 个数量级 ⇒ 内部点全被压到同一端 ⇒ 归一化后近似常数
    ///      ⇒ 加进 totalGrad 等于加常数。（本项目第一版就踩了这个坑，输出全 0。）
    ///   2. 但**只排除最端点那一个点也不够**：像 sin² 型的场在靠近端点处仍然极小，
    ///      跨度还是很大（实测 14.3），归一化后均值 0.90 —— 绝大多数点挤到 1 附近。
    ///      用分位数才稳。
    /// 跨度极小（< 1e-12）时返回全 0.5，可由 WjLogSpan 检测到。
    /// </summary>
    public static double[] LogNormalizeInterior(double[] v, double qLo = 0.02, double qHi = 0.98)
    {
        if (v == null) return null;
        int N = v.Length;
        var o = new double[N];
        if (N == 0) return o;
        if (N < 3) { for (int i = 0; i < N; i++) o[i] = 0.5; return o; }

        double lo, hi;
        QuantileRange(v, qLo, qHi, out lo, out hi);
        if (hi - lo < 1e-12) { for (int i = 0; i < N; i++) o[i] = 0.5; return o; }

        for (int i = 0; i < N; i++)
        {
            double t = (Math.Log(Math.Max(Math.Abs(v[i]), 1e-30)) - lo) / (hi - lo);
            o[i] = (t < 0) ? 0 : (t > 1 ? 1 : t);
        }
        return o;
    }

    /// <summary>
    /// double[] 场 → Complex[]（虚部 0），供 totalGrad 的第 4 槽直接用：
    ///     sjy.jacobiTerm = IndexForm.ToComplex(idx.WjNorm);
    /// </summary>
    public static System.Numerics.Complex[] ToComplex(double[] v)
    {
        if (v == null) return null;
        var o = new System.Numerics.Complex[v.Length];
        for (int i = 0; i < v.Length; i++) o[i] = new System.Numerics.Complex(v[i], 0.0);
        return o;
    }
}
