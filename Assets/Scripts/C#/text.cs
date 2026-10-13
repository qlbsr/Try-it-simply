using HeckeAlgebra;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Quaternion = UnityEngine.Quaternion;
using Vector3 = UnityEngine.Vector3;
using Vector4 = UnityEngine.Vector4;

public class text : MonoBehaviour
{
    public Vector4 vector4;
    public Vector3 vector3;
    float rp;
    float d2;


    void Start()
    {
        List<Vector3> points = new List<Vector3>();
        points.Add(vector3);
        Complex uvs = sjyzc.nth4(vector3,d2,rp);
        double[] s = new double[4];
    }
    public static Complex[] ApplyHecke(Complex[] complexes, HeckeOperator a,int b)
    {
        return complexes;
    }
    public static bool IsHeckeClosed(Complex[] fCoeffs, int weight, int n, double tol = 1e-8)
    {
        // 1. 构造 T_n
        var T = new HeckeOperator(n);

        // 2. 作用在 f 上
        var Tf = ApplyHecke(fCoeffs, T, weight);

        // 3. 检查 Tf = λ·f
        Complex lambda = Complex.Zero;
        for (int m = 1; m < fCoeffs.Length; m++)
        {
            if (fCoeffs[m].Magnitude > tol)
            {
                lambda = Tf[m] / fCoeffs[m];
                break;
            }
        }
        if (lambda.Magnitude < tol) return false;

        // 4. 验证所有系数
        for (int m = 1; m < fCoeffs.Length; m++)
            if ((Tf[m] - lambda * fCoeffs[m]).Magnitude > tol)
                return false;

        return true;
    }

    public static double[] QuaternionToLie(Quaternion q)
    {
        float w = Mathf.Clamp(q.w, -1f, 1f);
        float theta = 2f * Mathf.Acos(w);

        Vector3 axis = new Vector3(q.x, q.y, q.z);
        float axisLen = axis.magnitude;
        if (axisLen < 1e-9f) return new double[3];
        axis /= axisLen;

        return new double[]
        {
        theta * axis.x,
        theta * axis.y,
        theta * axis.z
        };
    }












}
