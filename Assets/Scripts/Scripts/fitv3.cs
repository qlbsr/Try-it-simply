using System;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
using Vector3 = UnityEngine.Vector3;
public static class FastLattice
{
    /// <summary>预归约：外部对固定 tau 调一次，之后用 NearestLatticePointFast 避免重复查缓存。</summary>
    public static (Complex b1, Complex b2) Prepare(Complex tau) => GetReducedBasis(tau);

    /// <summary>用预归约基求最近格点，无缓存开销。</summary>
    /// 
    private static (Complex b1, Complex b2) GetReducedBasis(Complex tau)
    {
        Complex b1 = Complex.One;
        Complex b2 = tau;

        for (int iter = 0; iter < 100; iter++)
        {
            // 1. 保证 |b1| ≤ |b2|
            if (b2.Magnitude < b1.Magnitude)
            {
                var tmp = b1; b1 = b2; b2 = tmp;
            }

            // 2. 尺寸约减系数 μ = Re(b1 · conj(b2)) / |b1|²
            //    ★ 修正：第二项是 b2.Imaginary，不是 b2.Real
            double dot = b1.Real * b2.Real + b1.Imaginary * b2.Imaginary;
            double nrm = b1.Real * b1.Real + b1.Imaginary * b1.Imaginary;
            if (nrm < 1e-30) break;            // b1 退化，停止

            double mu = dot / nrm;
            double muRound = Math.Round(mu);
            Complex b2New = b2 - muRound * b1;

            // 3. 停止条件：无位移、|μ| ≤ 1/2、|b1| ≤ |b2|
            bool noShift = (b2New - b2).Magnitude < 1e-12;
            bool muSmall = Math.Abs(mu) <= 0.5;
            bool ordered = b1.Magnitude <= b2.Magnitude;
            if (noShift && muSmall && ordered) break;

            b2 = b2New;
        }

        return (b1, b2);
    }
    public static Complex NearestLatticePointFast(Complex z, Complex b1, Complex b2)
    {
        double det = b1.Real * b2.Imaginary - b1.Imaginary * b2.Real;
        if (Math.Abs(det) < 1e-15) return Complex.Zero;

        double x1 = (z.Real * b2.Imaginary - z.Imaginary * b2.Real) / det;
        double x2 = (b1.Real * z.Imaginary - b1.Imaginary * z.Real) / det;

        int n1 = (int)Math.Round(x1);
        int n2 = (int)Math.Round(x2);

        Complex best = Complex.Zero;
        double bestDist = double.MaxValue;

        for (int d1 = -1; d1 <= 1; d1++)
            for (int d2 = -1; d2 <= 1; d2++)
            {
                Complex lambda = (n1 + d1) * b1 + (n2 + d2) * b2;
                double dx = z.Real - lambda.Real;
                double dy = z.Imaginary - lambda.Imaginary;
                double dist = dx * dx + dy * dy;   // 用平方，省 sqrt
                if (dist < bestDist) { bestDist = dist; best = lambda; }
            }
        return best;
    }
    public static Complex NearestLatticePoint(Complex z, Complex tau)
    {
        var (b1, b2) = GetReducedBasis(tau);
        return NearestLatticePointFast(z, b1, b2);
    }
}
public struct gl
{
    public v3j v3j;
    public float gegl, tygl, ysgl;
    private float _e, _eys;

    public gl(v3j v, float g, float t, float ys, float e, float eys)
    {
        v3j = v; gegl = g; tygl = t; ysgl = ys;
        _e = e; _eys = eys;
    }

    public float E => _e;
    public float Eys => _eys;
    public bool IsFit(float tol = 0.1f) => Math.Abs(_e) < tol;
    public bool Ysv3Better => Math.Abs(_eys) < Math.Abs(_e);
}
public class fitv3
{
    public Vector3 sysv3;
    public List<gl> gls;
    public Rpv3 rpv3;

    public double s1, s2;          // 格侧 RMS（联合概率归一化）
    public double sigmaLap;        // ★ lap 的标准差，椭球侧二次型归一化

    Complex t30, t45;
    Complex b1_30, b2_30, b1_45, b2_45;

    public fitv3(Rpv3 rpv3, Complex t30, Complex t45)
    {
        this.rpv3 = rpv3;
        this.t30 = t30; this.t45 = t45;
        var (a1, a2) = FastLattice.Prepare(t30);
        var (b1, b2) = FastLattice.Prepare(t45);
        b1_30 = a1; b2_30 = a2;
        b1_45 = b1; b2_45 = b2;

        this.sysv3 = solve();
        RefreshAll();
    }

    // ============================================================
    //  公用概率 1：lap（三维点 → 椭圆概率，一次型原始量）
    //  lap = 1 在椭球面；<1 内部；>1 外部
    // ============================================================
    public float tygl(Vector3 p)
    {
        float d2Rad = rpv3.d2 * Mathf.Deg2Rad;
        double h = rpv3.rp * Math.Cos(d2Rad);
        double a = rpv3.rp * (1 + Math.Sin(d2Rad)) / 2;
        Vector3 ax = rpv3.welzv3.sqrMagnitude > 1e-12f
            ? rpv3.welzv3.normalized : Vector3.up;

        Vector3 f1 = rpv3.C + 0.5f * (float)h * ax;
        Vector3 f2 = rpv3.C - 0.5f * (float)h * ax;

        double d1 = Vector3.Distance(p, f1);
        double d2f = Vector3.Distance(p, f2);
        return (float)((d1 + d2f) / (2 * a));
    }

    /// <summary>
    /// 椭球侧二次型惩罚：(lap−1)²/(2σ²)
    ///   lap = 1（椭球面）→ 0（典型）
    ///   偏离椭球面越多，惩罚越大
    ///   与 gauss（格侧联合概率负对数）都是二次型，量纲统一
    /// </summary>
    public double tyglSq(double lap)
    {
        if (sigmaLap <= 1e-12) return 0.0;
        double d = lap - 1.0;
        return d * d / (2.0 * sigmaLap * sigmaLap);
    }

    // ============================================================
    //  公用概率 2：gauss（UV → 格侧联合概率负对数）
    //  ★ p1·p2 = (1/(2πs1s2)) exp(−gauss)
    //    gauss = −log(p1·p2) − log(2πs1s2)
    //  RMS 归一化后 E[gauss] = 1（二次型）
    // ============================================================
    public float gegl(Complex z)
    {
        var l1 = FastLattice.NearestLatticePointFast(z, b1_30, b2_30);
        var l2 = FastLattice.NearestLatticePointFast(z, b1_45, b2_45);
        double g1 = (z - l1).Magnitude;
        double g2 = (z - l2).Magnitude;
        double sv1 = Math.Max(1e-12, s1);
        double sv2 = Math.Max(1e-12, s2);
        return (float)(g1 * g1 / (2 * sv1 * sv1) + g2 * g2 / (2 * sv2 * sv2));
    }
    public float gegl(Vector2 v2) => gegl(new Complex(v2.x, v2.y));

    // ============================================================
    //  solve：球面搜索 fitv3
    //  e = gauss − (lap−1)²/(2σ²)  （二次型 − 二次型）
    // ============================================================
    public Vector3 solve(int coarse = 20, int refine = 5)
    {
        var v3Js = rpv3.v3Js;
        if (v3Js == null || v3Js.Count == 0) return rpv3.welzv3.normalized;
        int n = v3Js.Count;

        // ── 1. 预计算原始 lap（一次型，只依赖 rpv3） ──
        double[] lapRaw = new double[n];
        for (int i = 0; i < n; i++) lapRaw[i] = tygl(v3Js[i].csv3);

        // ── 2. 算 σ = std(lap)（只依赖 rpv3，常量，不随候选变） ──
        double lapMean = 0;
        for (int i = 0; i < n; i++) lapMean += lapRaw[i];
        lapMean /= n;
        double lapVar = 0;
        for (int i = 0; i < n; i++)
        {
            double d = lapRaw[i] - lapMean;
            lapVar += d * d;
        }
        this.sigmaLap = Math.Max(1e-6, Math.Sqrt(lapVar / n));

        // ── 3. 转换成二次型 lapSq[i] = (lap−1)²/(2σ²) ──
        double[] lapSq = new double[n];
        double inv2s2 = 1.0 / (2.0 * sigmaLap * sigmaLap);
        for (int i = 0; i < n; i++)
        {
            double d = lapRaw[i] - 1.0;
            lapSq[i] = d * d * inv2s2;
        }

        // ── 4. 搜索 ──
        Vector3 best = rpv3.welzv3.sqrMagnitude > 1e-12f
            ? rpv3.welzv3.normalized : Vector3.up;
        double bestRes = Evaluate(best, v3Js, lapSq, out _, out _);

        for (int la = 0; la <= coarse; la++)
        {
            double latAng = Math.PI * la / coarse;
            float sinLat = (float)Math.Sin(latAng);
            float cosLat = (float)Math.Cos(latAng);
            for (int lo = 0; lo < coarse * 2; lo++)
            {
                double lonAng = 2 * Math.PI * lo / (coarse * 2);
                Vector3 v = new Vector3(
                    sinLat * (float)Math.Cos(lonAng),
                    cosLat,
                    sinLat * (float)Math.Sin(lonAng));
                double r = Evaluate(v, v3Js, lapSq, out _, out _);
                if (r < bestRes) { bestRes = r; best = v; }
            }
        }

        for (int round = 0; round < refine; round++)
        {
            double step = Math.PI / coarse / Math.Pow(2, round + 1);
            Vector3 center = best;
            for (int t = -3; t <= 3; t++)
                for (int p = -3; p <= 3; p++)
                {
                    if (t == 0 && p == 0) continue;
                    Vector3 v = RotateOnSphere(center, t * step, p * step);
                    double r = Evaluate(v, v3Js, lapSq, out _, out _);
                    if (r < bestRes) { bestRes = r; best = v; }
                }
        }

        Evaluate(best, v3Js, lapSq, out s1, out s2);
        return best.normalized;
    }

    // ============================================================
    //  Evaluate：e = gauss − lapSq（二次型 − 二次型）
    // ============================================================
    private double Evaluate(Vector3 axis, List<v3j> v3Js, double[] lapSq,
                            out double s1out, out double s2out)
    {
        int n = v3Js.Count;
        var g1 = new double[n];
        var g2 = new double[n];

        for (int i = 0; i < n; i++)
        {
            Vector2 uv = v3Js[i].ComputeUV(axis);
            var z = new Complex(uv.x, uv.y);
            var l1 = FastLattice.NearestLatticePointFast(z, b1_30, b2_30);
            var l2 = FastLattice.NearestLatticePointFast(z, b1_45, b2_45);
            g1[i] = (z - l1).Magnitude;
            g2[i] = (z - l2).Magnitude;
        }

        // RMS（联合概率归一化，E[gauss]=1）
        double ss1 = 0, ss2 = 0;
        for (int i = 0; i < n; i++)
        {
            ss1 += g1[i] * g1[i];
            ss2 += g2[i] * g2[i];
        }
        s1out = Math.Max(1e-12, Math.Sqrt(ss1 / n));
        s2out = Math.Max(1e-12, Math.Sqrt(ss2 / n));

        // e = gauss − lapSq
        double sumE2 = 0;
        for (int i = 0; i < n; i++)
        {
            double gauss = g1[i] * g1[i] / (2 * s1out * s1out)
                         + g2[i] * g2[i] / (2 * s2out * s2out);
            double e = gauss - lapSq[i];
            sumE2 += e * e;
        }
        return sumE2 / n;
    }

    // ============================================================
    //  RefreshAll
    // ============================================================

    public void RefreshAll()
    {
        if (rpv3.v3Js == null) return;
        int n = rpv3.v3Js.Count;
        if (n == 0) return;

        // ── 1. 重算 sigmaLap（只依赖 rpv3） ──
        double[] lapRaw = new double[n];
        for (int i = 0; i < n; i++) lapRaw[i] = tygl(rpv3.v3Js[i].csv3);

        double lapMean = 0;
        for (int i = 0; i < n; i++) lapMean += lapRaw[i];
        lapMean /= n;

        double lapVar = 0;
        for (int i = 0; i < n; i++)
        {
            double d = lapRaw[i] - lapMean;
            lapVar += d * d;
        }
        this.sigmaLap = Math.Max(1e-6, Math.Sqrt(lapVar / n));

        // ── 2. 预计算 lapSq（供 Evaluate 用） ──
        double inv2s2 = 1.0 / (2.0 * sigmaLap * sigmaLap);
        double[] lapSqArr = new double[n];
        for (int i = 0; i < n; i++)
        {
            double d = lapRaw[i] - 1.0;
            lapSqArr[i] = d * d * inv2s2;
        }

        // ── 3. 用当前 sysv3 重算 s1/s2（RMS） ──
        Evaluate(sysv3, rpv3.v3Js, lapSqArr, out s1, out s2);

        // ── 4. 同步 v3j ──
        foreach (var v in rpv3.v3Js) v.Refresh(sysv3);

        // ── 5. 重建 gls ──
        if (gls == null) gls = new List<gl>(n);

        for (int i = 0; i < n; i++)
        {
            var v = rpv3.v3Js[i];

            float g = gegl(v.mapgezb);
            float t = tygl(v.csv3);
            float ys = tygl(v.ysv3);

            float lapSq_i = (float)((t - 1.0) * (t - 1.0) * inv2s2);
            float ysSq_i = (float)((ys - 1.0) * (ys - 1.0) * inv2s2);
            float e = g - lapSq_i;
            float eys = g - ysSq_i;

            var item = new gl(v, g, t, ys, e, eys);   // ★ 确认 gl 构造函数参数语义

            if (i < gls.Count) gls[i] = item;
            else gls.Add(item);
        }
        while (gls.Count > n) gls.RemoveAt(gls.Count - 1);
    }
    // ============================================================
    //  工具
    // ============================================================
    private static Vector3 RotateOnSphere(Vector3 v, double dTheta, double dPhi)
    {
        Vector3 east = Vector3.Cross(v, Vector3.up).normalized;
        if (east.sqrMagnitude < 1e-8f)
            east = Vector3.Cross(v, Vector3.forward).normalized;
        Vector3 north = Vector3.Cross(v, east).normalized;
        Vector3 delta = (float)(dTheta * Math.Cos(dPhi)) * east
                      + (float)(dTheta * Math.Sin(dPhi)) * north;
        return (v + delta).normalized;
    }

    public static bool TryGetUnifiedK(Vector3 fitv3, float d2Deg, out float k)
    {
        float ny = Mathf.Abs(fitv3.normalized.y);
        float cosD2 = Mathf.Cos(d2Deg * Mathf.Deg2Rad);
        float sinD2 = Mathf.Sin(d2Deg * Mathf.Deg2Rad);

        if (ny <= sinD2 + 1e-7f) { k = float.NaN; return false; }

        k = Mathf.Sqrt(Mathf.Max(0f, 1f - ny * ny)) / Mathf.Max(1e-12f, cosD2);
        k = Mathf.Clamp(k, 0f, 1f - 1e-7f);
        return true;
    }
}