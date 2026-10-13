using System.Collections;
using System.Collections.Generic;
using UnityEngine;

using UnityEngine;
using System.IO;
using System.Text;
using System;

public class LogToFile : MonoBehaviour
{
    private static string logPath;
    private static StringBuilder buffer = new StringBuilder();
    private static bool initialized = false;

    void Awake()
    {
        if (initialized) return;
        initialized = true;

        logPath = Path.Combine(Application.persistentDataPath, "textlog.txt");

        // 清空旧文件（如果你想追加，删掉这行）
        File.WriteAllText(logPath, "");

        Application.logMessageReceived += OnLog;
        Debug.Log($"日志文件：{logPath}");
    }

    void OnDestroy()
    {
        Flush();
        Application.logMessageReceived -= OnLog;
    }

    void OnApplicationQuit()
    {
        Flush();
    }

    private static void OnLog(string message, string stackTrace, LogType type)
    {
        string line = $"[{DateTime.Now:HH:mm:ss.fff}] [{type}] {message}";
        buffer.AppendLine(line);

        // 出错时把堆栈也写上
        if (type == LogType.Error || type == LogType.Exception || type == LogType.Assert)
            buffer.AppendLine(stackTrace);

        // 每 100 条刷一次盘，避免频繁 IO
        if (buffer.Length > 4096)
            Flush();
    }

    private static void Flush()
    {
        if (buffer.Length == 0) return;
        File.AppendAllText(logPath, buffer.ToString());
        buffer.Clear();
    }

    /// <summary>
    /// 手动写入额外内容（比如 JSON）
    /// </summary>
    public static void WriteCustom(string text)
    {
        File.AppendAllText(logPath, text + "\n");
    }
}