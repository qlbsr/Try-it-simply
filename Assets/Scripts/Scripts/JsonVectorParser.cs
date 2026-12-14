using Newtonsoft.Json;
using Newtonsoft.Json.Linq;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using UnityEngine;

public static class JsonVectorParser
{
    public static void SavePoints(List<Vector3> points, string filename)
    {
        // 转换为嵌套浮点列表
        List<List<float>> data = new List<List<float>>();
        foreach (Vector3 p in points)
        {
            data.Add(new List<float> { p.x, p.y, p.z });
        }

        string json = JsonConvert.SerializeObject(data, Formatting.Indented);
        string path = Path.Combine(Application.persistentDataPath, filename + ".json");
        File.WriteAllText(path, json);
        Debug.Log($"点集已保存至 {path}");
    }
    public static object ParseVector(JObject obj)
    {
        var keys = new HashSet<string>(obj.Properties().Select(p => p.Name));

        // 注意：优先匹配高维度（6维 → 5维 → 4维 → 3维 → 2维）
        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") &&
            keys.Contains("w") && keys.Contains("h") && keys.Contains("i"))
        {
            return new Vector6(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"],
                (float)obj["h"],
                (float)obj["i"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") &&
            keys.Contains("w") && keys.Contains("h"))
        {
            return new Vector5(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"],
                (float)obj["h"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z") && keys.Contains("w"))
        {
            return new Vector4(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"],
                (float)obj["w"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y") && keys.Contains("z"))
        {
            return new Vector3(
                (float)obj["x"],
                (float)obj["y"],
                (float)obj["z"]
            );
        }

        if (keys.Contains("x") && keys.Contains("y"))
        {
            return new Vector2(
                (float)obj["x"],
                (float)obj["y"]
            );
        }

        Debug.LogWarning($"无法匹配类型，字段: {string.Join(", ", keys)}");
        return null;
    }
    public static VectorList jsonpy(string filename)
    {
#if DSH_VERIFY_HARNESS
        // 独立校验用：直接从磁盘读（不参与 Unity 编译，见 Assets/Scripts/C#/_tmp_verify）
        string jsonText = File.ReadAllText(filename);
#else
        UnityEngine.TextAsset jsonText = Resources.Load<UnityEngine.TextAsset>(filename);
#endif
        JArray jArray = JArray.Parse(jsonText.text);
        VectorList relist = new VectorList();
        foreach (var item in jArray)  // item 是 JToken 类型
        {
            if (item is JArray arr)  // 当前数据是三维坐标数组
            {
                float x = (float)arr[0];
                float y = (float)arr[1];
                float z = (float)arr[2];
                relist.Vector3List.Add(new Vector3(x, y, z));
            }
            else // 如果是对象，按原逻辑
            {
                JObject obj = (JObject)item;
                object result = ParseVector(obj);

                if (result is Vector2 v2)
                {
                    relist.Vector2List.Add(v2);
                }
                else if (result is Vector3 v3)
                {
                    relist.Vector3List.Add(v3);
                }
                else if (result is Vector4 v4)
                {
                    relist.Vector4List.Add(v4);
                }
                else if (result is Vector5 v5)
                {
                    relist.Vector5List.Add(v5);
                }
                else if (result is Vector6 v6)
                {
                    relist.Vector6List.Add(v6);
                }
                else
                {
                    Debug.LogWarning("无法识别的类型");
                }
            }
        }
        return relist;
    }
}
public class VectorList
{
    public List<Vector2> Vector2List { get; private set; } = new List<Vector2>();
    public List<Vector3> Vector3List { get; private set; } = new List<Vector3>();
    public List<Vector4> Vector4List { get; private set; } = new List<Vector4>();
    public List<Vector5> Vector5List { get; private set; } = new List<Vector5>();
    public List<Vector6> Vector6List { get; private set; } = new List<Vector6>();
}
public struct Vector5
{
    public float x, y, z, w, h;

    public Vector5(float x, float y, float z, float w, float h)
    {
        this.x = x; this.y = y; this.z = z; this.w = w; this.h = h;
    }

    public override string ToString() => $"({x}, {y}, {z}, {w}, {h})";
}

// Vector6 结构体
[System.Serializable]
public struct Vector6
{
    public float x, y, z, w, h, i;

    public Vector6(float x, float y, float z, float w, float h, float i)
    {
        this.x = x; this.y = y; this.z = z; this.w = w; this.h = h; this.i = i;
    }

    public override string ToString() => $"({x}, {y}, {z}, {w}, {h}, {i})";
}
