using System.Collections;
using System.Collections.Generic;
using System.Numerics;
using UnityEngine;
using Vector2 = UnityEngine.Vector2;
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
    public Complex[] onecomplex(double[] s)
    {
        Complex[] s1 = new Complex[s.Length];
        for (int i = 0; i < s.Length; i++)
        {
            s1[i] = new Complex(s[i], 1);
        }
        return s1;
    }

}
