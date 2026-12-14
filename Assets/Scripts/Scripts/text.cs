using System;
using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector3 = UnityEngine.Vector3;

public class text : MonoBehaviour
{

   
        
        void Start()
        {
            // ── 1. 读点集 ──
            var vlist = JsonVectorParser.jsonpy("points");
            List<Vector3> points = vlist.Vector3List;
            float d2 = 44.7135272767f;

            // ── 2. 格参数 + 圆柱拟合 + 概率拟合 ──
            var (t30, t45) = ComputeTaus();
            var rp = new Rpv3().welizsolve(d2, points);
            if (rp.rp <= 1e-9f) { Debug.LogError("[text] weliz 失败"); return; }
            var fv = new fitv3(rp, t30, t45);
        float gMin = float.MaxValue, gMax = float.MinValue;
        float tMin = float.MaxValue, tMax = float.MinValue;
        double gSum = 0;
        foreach (var g in fv.gls)
        {
            if (g.gegl < gMin) gMin = g.gegl;
            if (g.gegl > gMax) gMax = g.gegl;
            if (g.tygl < tMin) tMin = g.tygl;
            if (g.tygl > tMax) tMax = g.tygl;
            gSum += g.gegl;
        }
        double gMean = gSum / fv.gls.Count;

        Debug.Log($"[RMS] s1={fv.s1:F4}  s2={fv.s2:F4}");
        Debug.Log($"[RMS] gauss: mean={gMean:F4}  range=[{gMin:F4}, {gMax:F4}]  宽={gMax - gMin:F4}");
        Debug.Log($"[RMS] lap:   range=[{tMin:F4}, {tMax:F4}]  宽={tMax - tMin:F4}");
        Debug.Log($"[RMS] 宽比={(gMax - gMin) / Mathf.Max(1e-6f, tMax - tMin):F2}");












        // ── 3. 清空可视化 ──
        VisualRegistry.Clear();

            // ── 4. 关键几何量 ──
            Vector3 n = rp.welzv3.sqrMagnitude > 1e-12f ? rp.welzv3.normalized : Vector3.up;
            float h = rp.rp * Mathf.Cos(d2 * Mathf.Deg2Rad);   // ★ 完整锥高 = rp·cos d2
            float rhoBase = rp.rp * Mathf.Sin(d2 * Mathf.Deg2Rad);  // ★ 底面半径 = rp·sin d2
            Vector3 f1 = rp.C + 0.5f * h * n;   // 上锥顶点 / 下锥底面圆心
            Vector3 f2 = rp.C - 0.5f * h * n;   // 下锥顶点 / 上锥底面圆心

            Debug.Log($"[text] rp={rp.rp:F4}  d2={d2:F4}°  h={h:F4}  rhoBase={rhoBase:F4}");
            Debug.Log($"[text] C=({rp.C.x:F4},{rp.C.y:F4},{rp.C.z:F4})  n=({n.x:F4},{n.y:F4},{n.z:F4})");
            Debug.Log($"[text] f1=({f1.x:F4},{f1.y:F4},{f1.z:F4})  f2=({f2.x:F4},{f2.y:F4},{f2.z:F4})");
            Debug.Log($"[text] |f1−f2|={Vector3.Distance(f1, f2):F4}  (应 = h = {h:F4})");
            Debug.Log($"[text] f1 到原点距离={f1.magnitude:F4}  f2 到原点距离={f2.magnitude:F4}");

            // ── 5. 锥 1：fitv3 轴，原点为锥顶 ──
            VisualRegistry.AddCone(
                apex: Vector3.zero,
                axis: fv.sysv3,
                d2Deg: d2,
                rp: rp.rp,
                color: Color.yellow);

            // ── 6. 双锥：上锥 apex=f1 axis=−n 底圆心=f2；下锥 apex=f2 axis=+n 底圆心=f1 ──
            VisualRegistry.AddCone(
                apex: f1,
                axis: -n,         // ★ 开口朝下，指向 f2
                d2Deg: d2,
                rp: rp.rp,
                color: Color.cyan);

            VisualRegistry.AddCone(
                apex: f2,
                axis: n,          // ★ 开口朝上，指向 f1
                d2Deg: d2,
                rp: rp.rp,
                color: Color.magenta);

            // ── 7. 标记关键点 ──
            VisualRegistry.AddPoint(f1, Color.cyan, 0.04f);
            VisualRegistry.AddPoint(f2, Color.magenta, 0.04f);
            VisualRegistry.AddPoint(rp.C, Color.white, 0.05f);

            // ── 8. 原始点和 nth4 反推点 ──
            foreach (var v in rp.v3Js)
            {
                VisualRegistry.AddPoint(v.csv3, Color.white, 0.02f);
                VisualRegistry.AddPoint(v.ysv3, Color.green, 0.015f);
            }

            Debug.Log($"[Vis] {VisualRegistry.Cones.Count} 锥  {VisualRegistry.Points.Count} 点");
















            // ── 9. 双锥几何验证 ──
            ValidateDoubleCone(rp, fv, d2, n, h);
        PrintNth4Points(rp, fv, d2, n, h);
        // 直接看 t 的分布（不经过 phi）
        var tAll = new List<float>();
        foreach (var v in rp.v3Js)
        {
            float t = Mathf.Atan2(v.mapgezb.y, v.mapgezb.x);
            if (t < 0) t += 2 * Mathf.PI;
            tAll.Add(t * Mathf.Rad2Deg);
        }
        tAll.Sort();
        Debug.Log($"[t] min={tAll[0]:F2}° max={tAll[tAll.Count - 1]:F2}°  " +
                  $"P10={tAll[tAll.Count / 10]:F2}° P90={tAll[tAll.Count * 9 / 10]:F2}°");
        foreach (var v in rp.v3Js)
        {
            float c2 = v.csv3.magnitude;
            float H = Mathf.PI * rp.rp * Mathf.Sin(d2 * Mathf.Deg2Rad);
            double theta2_point = Math.Acos(Math.Min(1.0, Math.Abs(v.csv3.normalized.y)));
            Map.ComputeEllipseParams(c2, H, theta2_point, out double k, out double a_ell, out _);
            float u = (float)(c2 / a_ell);
            float t = Mathf.Atan2(v.mapgezb.y, v.mapgezb.x) * Mathf.Rad2Deg;
            Debug.Log($"[u-t] c2={c2:F4} a_ell={a_ell:F4} u={u:F4} t={t:F2}°");
        }









    }

        // ============================================================
        //  双锥验证：ysv3 是否在 rpv3 双锥面上
        // ============================================================
        static void ValidateDoubleCone(Rpv3 rp, fitv3 fv, float d2, Vector3 n, float h)
        {
            float tanD2 = Mathf.Tan(d2 * Mathf.Deg2Rad);
            int onCone = 0, offCone = 0, insideFinite = 0, beyondBase = 0;
            float maxRatioErr = 0f;

            // 双锥顶点
            Vector3 f1 = rp.C + 0.5f * h * n;
            Vector3 f2 = rp.C - 0.5f * h * n;

            foreach (var v in rp.v3Js)
            {
                // 上锥（sign≥0）：顶点 f1，开口朝 −n
                // 下锥（sign<0）：顶点 f2，开口朝 +n
                Vector3 tip = (v.sign >= 0) ? f1 : f2;
                Vector3 axis = (v.sign >= 0) ? -n : n;

                Vector3 u = v.ysv3 - tip;
                float axial = Vector3.Dot(u, axis);                  // 沿开口方向
                float radial = (u - axial * axis).magnitude;          // 垂直轴

                // 校验：radial/axial 应 = tan d2（在无限锥面上）
                float ratio = radial / Mathf.Max(1e-6f, axial);
                float err = Mathf.Abs(ratio - tanD2);
                if (err < 1e-2f) onCone++; else offCone++;
                if (err > maxRatioErr) maxRatioErr = err;

                // 校验：axial ≤ h（在有限双锥内）还是 > h（超出底面圆）
                if (axial <= h * 1.001f) insideFinite++;
                else beyondBase++;
            }

            Debug.Log($"[DoubleCone] 在锥面上: {onCone}/{rp.v3Js.Count}  偏离: {offCone}  max|ratio−tan|={maxRatioErr:E2}");
            Debug.Log($"[DoubleCone] 在有限双锥内(axial≤h): {insideFinite}/{rp.v3Js.Count}  超出底面圆: {beyondBase}");

            if (onCone == rp.v3Js.Count)
                Debug.Log("[DoubleCone] ✅ 所有 ysv3 在无限锥面上");
            else
                Debug.LogWarning("[DoubleCone] ⚠️ 有 ysv3 不在锥面上，检查 nth4 的旋转/平移");

            // 双锥对接点 C 检查
            Vector3 baseCenterUpper = f1 - (h * n);   // 上锥底面圆心 = f1 − h·n = f2
            Debug.Log($"[DoubleCone] 上锥底面圆心={baseCenterUpper} 应等于 f2={f2}");
            Vector3 baseCenterLower = f2 + (h * n);   // 下锥底面圆心 = f2 + h·n = f1
            Debug.Log($"[DoubleCone] 下锥底面圆心={baseCenterLower} 应等于 f1={f1}");

            // lap 分布：看锥上点的椭球概率
            int lapInside = 0, lapOn = 0, lapOutside = 0;
            float minLap = float.MaxValue, maxLap = float.MinValue;
            foreach (var v in rp.v3Js)
            {
                float lap = fv.tygl(v.ysv3);
                if (lap < 0.99f) lapInside++;
                else if (lap > 1.01f) lapOutside++;
                else lapOn++;
                if (lap < minLap) minLap = lap;
                if (lap > maxLap) maxLap = lap;
            }
            Debug.Log($"[DoubleCone] lap(ysv3): 椭球内={lapInside}  面上≈1={lapOn}  椭球外={lapOutside}  lap∈[{minLap:F4}, {maxLap:F4}]");








        }

    static void PrintNth4Points(Rpv3 rp, fitv3 fv, float d2, Vector3 n, float h)
    {
        float tanD2 = Mathf.Tan(d2 * Mathf.Deg2Rad);
        Vector3 f1 = rp.C + 0.5f * h * n;
        Vector3 f2 = rp.C - 0.5f * h * n;

        // 打包所有点，按 Rs 排序（串会聚在一起）
        var items = new List<(int idx, float Rs, float t, float sign, Vector3 csv3, Vector3 ysv3,
                              float axial, float radial, float phi)>();
        for (int i = 0; i < rp.v3Js.Count; i++)
        {
            var v = rp.v3Js[i];
            float Rs = v.mapgezb.magnitude;
            float t = Mathf.Atan2(v.mapgezb.y, v.mapgezb.x);
            if (t < 0) t += 2 * Mathf.PI;

            Vector3 tip = (v.sign >= 0) ? f1 : f2;
            Vector3 axis = (v.sign >= 0) ? -n : n;
            Vector3 u = v.ysv3 - tip;
            float axial = Vector3.Dot(u, axis);
            float radial = (u - axial * axis).magnitude;
            // 方位角（在垂直于 axis 的平面内）
            Vector3 e1 = Vector3.Cross(axis, Vector3.up);
            if (e1.sqrMagnitude < 1e-8f) e1 = Vector3.Cross(axis, Vector3.right);
            e1.Normalize();
            Vector3 e2 = Vector3.Cross(axis, e1).normalized;
            float phi = Mathf.Atan2(Vector3.Dot(u, e2), Vector3.Dot(u, e1));
            if (phi < 0) phi += 2 * Mathf.PI;

            items.Add((i, Rs, t, v.sign, v.csv3, v.ysv3, axial, radial, phi));
        }

        items.Sort((a, b) => a.Rs.CompareTo(b.Rs));

        // ── 表头 ──
        Debug.Log("[Nth4] ===== 按 Rs 排序 =====");
        Debug.Log("[Nth4] idx | Rs | t(deg) | sign | csv3 | ysv3 | axial | radial | phi(deg)");

        // ── 逐行打印 ──
        foreach (var it in items)
        {
            Debug.Log($"[Nth4] {it.idx,3} | Rs={it.Rs:F4} | t={it.t * Mathf.Rad2Deg:F2}° | " +
                      $"sign={it.sign:+0;-0} | " +
                      $"csv3=({it.csv3.x:F3},{it.csv3.y:F3},{it.csv3.z:F3}) | " +
                      $"ysv3=({it.ysv3.x:F3},{it.ysv3.y:F3},{it.ysv3.z:F3}) | " +
                      $"axial={it.axial:F3} | radial={it.radial:F3} | phi={it.phi * Mathf.Rad2Deg:F1}°");
        }

        // ── 按 Rs 分桶，看是否有“几串” ──
        // 用 Rs 的间隔自动检测聚簇
        var rsSorted = new List<float>();
        foreach (var it in items) rsSorted.Add(it.Rs);
        Debug.Log($"[Nth4] Rs 区间: [{rsSorted[0]:F4}, {rsSorted[rsSorted.Count - 1]:F4}]");

        // 检测“串”：相邻 Rs 的差
        var gaps = new List<(int idx, float rs, float gap)>();
        for (int k = 1; k < rsSorted.Count; k++)
        {
            float gap = rsSorted[k] - rsSorted[k - 1];
            if (gap > 0.01f)   // 只记大于 0.01 的间隔
                gaps.Add((k, rsSorted[k], gap));
        }
        if (gaps.Count > 0 && gaps.Count < 30)
        {
            Debug.Log($"[Nth4] Rs 明显间隔（{gaps.Count} 个）：");
            foreach (var g in gaps)
                Debug.Log($"[Nth4]   在第 {g.idx} 个点后，Rs 从 {rsSorted[g.idx - 1]:F4} 跳到 {g.rs:F4}（gap={g.gap:F4}）");
        }
        else if (gaps.Count >= 30)
        {
            Debug.Log($"[Nth4] Rs 间隔多（{gaps.Count} 个），分布较连续");
        }
        else
        {
            Debug.Log($"[Nth4] Rs 无明显间隔——所有点 Rs 几乎相同（连续分布）");
        }

        // ── 按 t 分桶 ──
        var tSorted = new List<float>();
        foreach (var it in items) tSorted.Add(it.t * Mathf.Rad2Deg);
        tSorted.Sort();
        Debug.Log($"[Nth4] t 区间: [{tSorted[0]:F2}°, {tSorted[tSorted.Count - 1]:F2}°]");

        // ── 按 phi 分桶（锥上点的方位角）──
        var phiSorted = new List<float>();
        foreach (var it in items) phiSorted.Add(it.phi * Mathf.Rad2Deg);
        phiSorted.Sort();
        Debug.Log($"[Nth4] phi(锥面方位角) 区间: [{phiSorted[0]:F2}°, {phiSorted[phiSorted.Count - 1]:F2}°]");

        // ── 检测：phi 是否只在几个值附近（格子状）──
        // 把 phi 量化到 5° 的 bin，看分布
        int[] phiHist = new int[72];   // 360/5 = 72
        foreach (var p in phiSorted)
        {
            int bin = Mathf.Clamp((int)(p / 5f), 0, 71);
            phiHist[bin]++;
        }
        int peakBins = 0;
        for (int k = 0; k < 72; k++)
            if (phiHist[k] > rp.v3Js.Count / 10) peakBins++;   // 超过 10% 视为“峰”
        Debug.Log($"[Nth4] phi 直方图（5° 分桶）：{peakBins} 个 bin 超过 10% 的点——" +
                  $"{(peakBins > 0 ? "方位角集中，可能存在格子结构" : "方位角分散")}");

        // 打印 phi 直方图峰值
        if (peakBins > 0 && peakBins < 20)
        {
            Debug.Log($"[Nth4] phi 峰值 bin：");
            for (int k = 0; k < 72; k++)
                if (phiHist[k] > rp.v3Js.Count / 10)
                    Debug.Log($"[Nth4]   [{k * 5}°, {(k + 1) * 5}°]: {phiHist[k]} 点");
        }
    }

    public static (Complex tau1, Complex tau2) ComputeTaus()
    {
        // n = 2  →  k = 1/2，k' = √3/2
        double k1 = 0.5;
        double kp1 = Math.Sqrt(1.0 - k1 * k1);   // = √3/2
        double K1 = Carlsonfk.K(k1);
        double Kp1 = Carlsonfk.K(kp1);
        Complex tau1 = new Complex(0.0, Kp1 / K1);

        // n = √2 →  k = 1/√2，k' = 1/√2
        double k2 = 1.0 / Math.Sqrt(2.0);
        double kp2 = Math.Sqrt(1.0 - k2 * k2);   // = 1/√2
        double K2 = Carlsonfk.K(k2);
        double Kp2 = Carlsonfk.K(kp2);
        Complex tau2 = new Complex(0.0, Kp2 / K2);

        // τ 的虚部天然 > 0，不需要修正
        return (tau1, tau2);
    }

}
