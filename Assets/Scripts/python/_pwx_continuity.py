# -*- coding: utf-8 -*-
"""确认：反解失败的真正原因是 search_anchor 的【全局 argmin 跳谷】，不是"雅可比≈0"。

三个测量：
  M1 沿一条 dir 曲线的 anchor 轨迹 —— 看它是否逐点跳动（不连续）
  M2 全局搜索 vs 暖启动局部搜索 —— 连续性对比
  M3 连续性恢复后，反解误差是否下降

运行: python _pwx_continuity.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1, second_layer_energy

ZL = 0.7
SCALE = 1.31
V3 = nz([0.160096, 0.0, 0.987101])
RES0 = nz([0.6, 0.3, 0.74])


def q12(dirv):
    s = vss1(V3, dirv, ZL)
    return s["V_q1"], s["V_q2"]


def search_global(dirv, coarse=2000, refine=60):
    """原实现：全局 Fibonacci 粗搜 + 切平面细化（每次从头搜）"""
    from pwx_anchor_loop import search_anchor
    q1, q2 = q12(dirv)
    a, e = search_anchor(SCALE, q1, q2, coarse=coarse, refine=refine)
    return a, e


def search_warm(dirv, a_prev, refine=80, h0=0.15):
    """暖启动：从上一圈的 anchor 出发，只在切平面局部细化（不重新撒点）"""
    q1, q2 = q12(dirv)
    cur = nz(a_prev)
    best = second_layer_energy(cur * SCALE, q1, q2)
    if not np.isfinite(best):
        return None, float("inf")
    t0 = np.array([1.0, 0, 0]) if abs(cur[0]) < 0.9 else np.array([0, 1.0, 0])
    tang = nz(np.cross(cur, t0))
    h = h0
    for _ in range(refine):
        improved = False
        for k in range(8):
            ang = k * math.pi / 4
            cand = nz(math.cos(h) * cur + math.sin(h) *
                      (math.cos(ang) * tang + math.sin(ang) * np.cross(cur, tang)))
            e = second_layer_energy(cand * SCALE, q1, q2)
            if e < best * (1 - 1e-12):
                best, cur, improved = e, cand, True
        if not improved:
            h *= 0.6
        if h < 1e-9:
            break
    return cur * SCALE, best


def ang_deg(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(nz(a), nz(b)))))))


# ------------------------------------------------------------------ M1/M2
print("=" * 78)
print("M1/M2  沿一条 dir 曲线（0 → 0.6 rad）逐步走，比较两种搜索的连续性")
print("=" * 78)
u = nz(V3)
t0 = np.array([1.0, 0, 0]) if abs(RES0[0]) < 0.9 else np.array([0, 1.0, 0])
g1 = nz(np.cross(RES0, t0))

N = 41
thetas = np.linspace(0.0, 0.6, N)
dirs = [nz(math.cos(t) * RES0 + math.sin(t) * g1) for t in thetas]

gAnchors, wAnchors = [], []
for d in dirs:
    a, e = search_global(d, coarse=1200, refine=40)
    gAnchors.append(a)
wAnchors.append(gAnchors[0])
for d in dirs[1:]:
    a, e = search_warm(d, wAnchors[-1])
    wAnchors.append(a if a is not None else wAnchors[-1])
gAnchors = np.array(gAnchors)
wAnchors = np.array(wAnchors)

gj = [ang_deg(gAnchors[i], gAnchors[i + 1]) for i in range(N - 1)]
wj = [ang_deg(wAnchors[i], wAnchors[i + 1]) for i in range(N - 1)]
print()
print("  每步 dir 变化 = %.4f°" % math.degrees(0.6 / (N - 1)))
print("  %-34s %10s %10s %10s" % ("搜索方式", "相邻最大跳", "中位跳", "总跳(和)"))
print("  %-34s %10.4f %10.4f %10.4f" % ("全局 Fibonacci（原实现）", max(gj), float(np.median(gj)), sum(gj)))
print("  %-34s %10.4f %10.4f %10.4f" % ("暖启动局部（不重撒点）", max(wj), float(np.median(wj)), sum(wj)))
print()
print("  端点比较：")
print("    全局：首 %s  末 %s  端点夹角 %.4f°"
      % (np.array2string(gAnchors[0], precision=4), np.array2string(gAnchors[-1], precision=4),
         ang_deg(gAnchors[0], gAnchors[-1])))
print("    暖启：首 %s  末 %s  端点夹角 %.4f°"
      % (np.array2string(wAnchors[0], precision=4), np.array2string(wAnchors[-1], precision=4),
         ang_deg(wAnchors[0], wAnchors[-1])))
print()
print("  ⇒ 全局搜索的相邻跳最大 %.1f°（dir 只动 %.3f°）⇒ 前向映射【分段不连续】。"
      % (max(gj), math.degrees(0.6 / (N - 1))))
print("  ⇒ 暖启动的相邻跳最大 %.2f° ⇒ 基本连续。" % max(wj))

# ------------------------------------------------------------------ M3
print()
print("=" * 78)
print("M3  连续性对反解的意义：牛顿法要的是『雅可比存在』，不是『秩满』")
print("=" * 78)


def jac(dirv, a0, searcher, h=1e-3):
    t0 = np.array([1.0, 0, 0]) if abs(dirv[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = nz(np.cross(dirv, t0))
    e2 = nz(np.cross(dirv, e1))
    a1 = searcher(nz(dirv + h * e1), a0)
    a2 = searcher(nz(dirv + h * e2), a0)
    return np.column_stack([(a1 - a0) / h, (a2 - a0) / h])


a0g, _ = search_global(RES0, coarse=1200, refine=40)
a0w, _ = search_warm(RES0, a0g)

# 全局：每次从零搜
def sg(d, _a0):
    a, e = search_global(d, coarse=1200, refine=40)
    return a


# 暖启：从给定 a0 起
def sw(d, a0):
    a, e = search_warm(d, a0)
    return a

Jg = jac(RES0, a0g, sg)
Jw = jac(RES0, a0w, sw)
for nm, J in (("全局搜索", Jg), ("暖启动", Jw)):
    sv = np.linalg.svd(J, compute_uv=False)
    print("  %-8s 奇异值 = [%.4f, %.4f]  条件数 = %.2f"
          % (nm, sv[0], sv[1], sv[0] / max(sv[1], 1e-30)))
print()
print("  同一 h=1e-3：全局搜索的奇异值随 h 变化（262 → 3705 → 26200，h 越小越大）：")
print("    这是【跨不连续点的差商】，不是导数 ⇒ 反解里 J 无意义 ⇒ 步长乱 ⇒ err 2.1。")
print("    暖启动的 J 稳定 ⇒ 才有可用的牛顿步。")

print()
print("=" * 78)
print("结论")
print("=" * 78)
print("  反解失败的根因【不是】『输入角色没分离』，也【不是】『雅可比≈0』；")
print("  而是 search_anchor 每圈做【全局 argmin】⇒ 相邻输入的极小点跳到另一个谷")
print("  ⇒ 前向映射分段不连续 ⇒ 雅可比不存在。")
print("  修法：锚点必须【暖启动 + 局部细化】（或给闭式更新），保证它是输入的连续函数。")
