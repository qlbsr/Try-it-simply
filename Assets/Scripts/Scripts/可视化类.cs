using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// 圆锥可视化：顶点 + 轴向 + 半顶角 + 大小参数。
/// 锥高 = 0.5·rp·cos(d2)，底面半径 = 0.5·rp·sin(d2)（与双锥一半一致）。
/// </summary>
public class ConeVisual
{
    public Vector3 apex;
    public Vector3 axis;
    public float d2Deg;
    public float rp;
    public Color color;

    // ★ 高 = rp·cos d2（= h），不是 0.5·rp·cos d2
    public float Height => rp * Mathf.Cos(d2Deg * Mathf.Deg2Rad);
    // ★ 底面半径 = rp·sin d2（= h·tan d2）
    public float BaseRadius => rp * Mathf.Sin(d2Deg * Mathf.Deg2Rad);
    public Vector3 BaseCenter => apex + Height * axis.normalized;
}
/// <summary>点标记：位置 + 大小 + 颜色。</summary>
public class PointVisual
{
    public Vector3 position;
    public float size = 0.03f;
    public Color color = Color.white;
}

/// <summary>
/// 全局可视化注册表。在任意代码 AddCone/AddPoint，
/// 场景里的 VisualGizmoDrawer 在 OnDrawGizmos 时统一绘制。
/// </summary>
public static class VisualRegistry
{
    public static readonly List<ConeVisual> Cones = new List<ConeVisual>();
    public static readonly List<PointVisual> Points = new List<PointVisual>();

    public static ConeVisual AddCone(Vector3 apex, Vector3 axis, float d2Deg, float rp, Color color)
    {
        var v = new ConeVisual
        {
            apex = apex,
            axis = axis.sqrMagnitude > 1e-12f ? axis.normalized : Vector3.up,
            d2Deg = d2Deg,
            rp = rp,
            color = color
        };
        Cones.Add(v);
        return v;
    }

    public static PointVisual AddPoint(Vector3 p, Color color, float size = 0.03f)
    {
        var v = new PointVisual { position = p, color = color, size = size };
        Points.Add(v);
        return v;
    }

    public static void Clear()
    {
        Cones.Clear();
        Points.Clear();
    }
}
public class VisualGizmoDrawer : MonoBehaviour
{
    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void AutoSetup()
    {
        if (FindObjectOfType<VisualGizmoDrawer>() != null) return;
        var go = new GameObject("[VisualGizmoDrawer]");
        go.AddComponent<VisualGizmoDrawer>();
        DontDestroyOnLoad(go);
    }

    void OnDrawGizmos()
    {
        foreach (var c in VisualRegistry.Cones) DrawCone(c);
        foreach (var p in VisualRegistry.Points) DrawPoint(p);
    }

    static void DrawCone(ConeVisual c)
    {
        Vector3 axis = c.axis.sqrMagnitude > 1e-12f ? c.axis.normalized : Vector3.up;
        Vector3 baseCenter = c.BaseCenter;
        float baseRadius = c.BaseRadius;
        if (baseRadius < 1e-6f) return;

        // 垂直轴的两个基向量
        Vector3 e1 = Vector3.Cross(axis, Vector3.up);
        if (e1.sqrMagnitude < 1e-6f) e1 = Vector3.Cross(axis, Vector3.right);
        e1.Normalize();
        Vector3 e2 = Vector3.Cross(axis, e1).normalized;

        Gizmos.color = c.color;

        // 底圆（32 段）
        int seg = 32;
        Vector3 prev = baseCenter + baseRadius * e1;
        for (int i = 1; i <= seg; i++)
        {
            float ang = 2f * Mathf.PI * i / seg;
            Vector3 cur = baseCenter + baseRadius * (Mathf.Cos(ang) * e1 + Mathf.Sin(ang) * e2);
            Gizmos.DrawLine(prev, cur);
            prev = cur;
        }

        // 8 条母线
        for (int i = 0; i < 8; i++)
        {
            float ang = 2f * Mathf.PI * i / 8f;
            Vector3 edge = baseCenter + baseRadius * (Mathf.Cos(ang) * e1 + Mathf.Sin(ang) * e2);
            Gizmos.DrawLine(c.apex, edge);
        }

        // 轴（白色）
        Gizmos.color = Color.white;
        Gizmos.DrawLine(c.apex, baseCenter);

        // 锥顶和底面圆心用小球标记
        Gizmos.color = c.color;
        Gizmos.DrawSphere(c.apex, 0.02f);
        Gizmos.DrawSphere(baseCenter, 0.015f);
    }

    static void DrawPoint(PointVisual p)
    {
        Gizmos.color = p.color;
        Gizmos.DrawSphere(p.position, p.size);
    }
}