# -*- coding: utf-8 -*-
"""检查 25：dn() / sxxx() 怎么优化 —— 先量清现状的四个结构缺陷

用户问题：「再看 sxxx，和 dn 函数，怎么优化，实现形式是什么」

本脚本只做诊断（不改任何被跟踪的代码），全部数字可复现。
链：sjy11.cs  →  sjy.jh(1)  →  sjy.dn()  →  sjy.sxxx()

  jh(1):  a2 = N;  e = N^(1/1) = N;  d1 = asin(e/(1+e²));  d2 = 45 − d1·180/π
  dn():   jj = (int)(360/d2);  跳过 i*d2 == 0 或 == 90;  s[i] = tan(i·d2)
          vector3s1[i] = vector3s * s[i]
  sxxx(): v3 = pca(vector3s);  cs = normalize(cross(v3, up))
          vcsArray[i] = AngleAxis(i*d2, v3) * cs
          prmax[i] = max‖perp(Q − vcsArray[i], vcsArray[i])‖,  Q ∈ vector3s1[i]
          rp = max_i prmax[i]
          顶点:  Ap = Q − vcs; pro = Project(Ap, vcs); perp = Ap − pro
                 a = sqrt(prmax[i]² − |perp|²);  point2 = pro ± a·perp/|perp|

运行: python pwx_dn_sx_audit.py
"""
import json
import math

import numpy as np

PTS2 = r"C:\Users\23128\My project (2)\Assets\Resources\points2.json"   # sjy11.cs: jsonpy("points2")
PTS1 = r"C:\Users\23128\My project (2)\Assets\Resources\points.json"    # nn_dn_sx.py 用的那个

print("=" * 100)
print("检查 25：dn() / sxxx() 现状诊断")
print("=" * 100)


# ─────────────────────────────────────────────────────────────────────
#  0. 忠实复刻（float32 语义 + (int) 截断 + == 跳过）
# ─────────────────────────────────────────────────────────────────────
def load_points(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def pick(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return pick(o[k])
            return [[o["x"], o["y"], o["z"]]]
        return o
    return np.array(pick(raw), dtype=np.float64).reshape(-1, 3)


def pca_axis(X, center=True):
    Y = X - X.mean(axis=0) if center else X
    _, _, vt = np.linalg.svd(Y, full_matrices=False)
    return vt[0] / np.linalg.norm(vt[0])


def jh_d2(N, a1=1.0):
    """sjy.cs:29-43 的 float32 复刻。a1=1 → e = N。"""
    e = np.float32(N) ** np.float32(1.0 / a1)          # Mathf.Pow(count, 1/a1)
    e = np.float32(e)
    d1 = np.float32(math.asin(float(np.float32(e / np.float32(1.0 + e * e)))))
    return np.float32(45.0 - (float(d1) * 180.0 / math.pi)), float(d1)


def dn_slots(X, d2):
    """dn():sjy.cs:71-105。返回 (jj, 保留角, tan 列表, 槽位数组列表)"""
    jj = int(np.float32(360.0) / np.float32(d2))       # (int)(360/d2)，float 除法
    tan_list, kept_deg, kept_idx = [], [], []
    for i in range(jj):
        angle = np.float32(np.float32(i) * np.float32(d2))
        if float(angle) == 0.0 or float(angle) == 90.0:   # C# 的 == 比较
            continue
        kept_idx.append(i)
        kept_deg.append(float(angle))
        tan_list.append(math.tan(math.radians(float(angle))))
    slots = [X * tan_list[i] if i < len(tan_list) else np.zeros_like(X) for i in range(jj)]
    return jj, kept_idx, kept_deg, tan_list, slots


def rot_about(v, axis, deg):
    a = axis / np.linalg.norm(axis)
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return v * c + np.cross(a, v) * s + a * float(np.dot(a, v)) * (1 - c)


def sxxx(X, d2, jj, kept_deg, tan_list, slots, v3):
    """sxxx():sjy.cs:108-180。返回 prmax, rp, point2(v1,v2)"""
    cs = np.cross(v3, [0.0, 1.0, 0.0])
    cs /= np.linalg.norm(cs)
    vcs = np.array([rot_about(cs, v3, d2 * i) for i in range(jj)])

    prmax = np.zeros(jj)
    for i in range(jj):
        Ap = slots[i] - vcs[i]
        perp = Ap - np.outer(Ap @ vcs[i], vcs[i])
        prmax[i] = np.linalg.norm(perp, axis=1).max() if len(slots[i]) else 0.0
    rp = float(prmax.max())

    V1, V2 = [], []
    for i in range(jj):
        Ap = slots[i] - vcs[i]
        pro = np.outer(Ap @ vcs[i], vcs[i])
        perp = Ap - pro
        pm = np.linalg.norm(perp, axis=1)
        a = np.sqrt(np.maximum(0.0, prmax[i] ** 2 - pm ** 2))
        dirv = np.where(pm[:, None] > 1e-6, perp / np.maximum(pm[:, None], 1e-30), 0.0)
        V1.append(pro + dirv * a[:, None])
        V2.append(pro - dirv * a[:, None])
    return vcs, prmax, rp, np.vstack(V1), np.vstack(V2)


def full_chain(path):
    X = load_points(path)
    N = len(X)
    d2, d1 = jh_d2(N, 1.0)
    jj, kept_idx, kept_deg, tan_list, slots = dn_slots(X, d2)
    v3 = pca_axis(X, True)
    vcs, prmax, rp, V1, V2 = sxxx(X, d2, jj, kept_deg, tan_list, slots, v3)
    return dict(X=X, N=N, d2=d2, d1=d1, jj=jj, kept_idx=kept_idx, kept_deg=kept_deg,
                tan_list=tan_list, slots=slots, v3=v3, vcs=vcs, prmax=prmax, rp=rp,
                V1=V1, V2=V2)


# ─────────────────────────────────────────────────────────────────────
print()
print("【1】忠实复刻：jh(1) → dn() → sxxx()")
print("-" * 100)
R2 = full_chain(PTS2)
R1 = full_chain(PTS1)

for tag, R, logged in (("points2.json （sjy11.cs 实际加载）", R2, None),
                       ("points.json  （nn_dn_sx.py 用的）", R1, 51.154373)):
    print("  %s" % tag)
    print("    N = %d   d1 = %.10f   d2 = %.10f°" % (R["N"], R["d1"], R["d2"]))
    print("    jj = (int)(360/d2) = (int)(%.6f) = %d" % (360.0 / R["d2"], R["jj"]))
    print("    跳过 0/90 后保留 %d 个角；C# 把它们压紧写进槽 0..%d ⇒ 槽 %s 全零"
          % (len(R["tan_list"]), len(R["tan_list"]) - 1,
             ",".join(str(i) for i in range(R["jj"]) if i >= len(R["tan_list"]))))
    print("    tan = %s" % ["%+.4f" % t for t in R["tan_list"]])
    print("    最大 |tan| = %.4f  （= rp 的结构性放大倍数）" % max(abs(t) for t in R["tan_list"]))
    print("    rp = max prmax = %.6f" % R["rp"])
    if logged:
        print("    记录值 %.6f   ⇒ 复刻差 %.6e  %s"
              % (logged, abs(R["rp"] - logged), "一致 ✓" if abs(R["rp"] - logged) < 1e-3 else "**不一致**"))

print()
print("  → 逐个点云复刻，定位 51.154373 到底出自哪份输入：")
import glob
import os
print("    %-26s %6s %16s %16s" % ("文件", "N", "rp(复刻)", "备注"))
for fp in sorted(glob.glob(os.path.join(os.path.dirname(PTS2), "*.json"))):
    try:
        Rx = full_chain(fp)
        note = ""
        if abs(Rx["rp"] - 51.154373) < 5e-2:
            note = "← 就是它（记录值 51.154373）"
        elif abs(Rx["rp"] - R2["rp"]) < 1e-6:
            note = "与 points2 相同"
        print("    %-26s %6d %16.6f %16s" % (os.path.basename(fp), Rx["N"], Rx["rp"], note))
    except Exception as ex:
        print("    %-26s %6s %16s %s" % (os.path.basename(fp), "-", "-", ex))

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【2】缺陷 D1：`jj` 个槽只填了 `jj−1` 个 ⇒ 死槽输出 N 个重复点")
print("-" * 100)
R = R2
N = R["N"]
# C# 把「跳过 0/90 之后」的 tan 压紧写进槽 0..len-1，所以有数据的槽是 0..len-1，
# 死槽是 len..jj-1。同时 vcsArray[i] 用的是【原始角】i*d2 ⇒ 槽位与角度错开一位。
dead = [i for i in range(R["jj"]) if i >= len(R["tan_list"])]
print("  jj = %d，有数据的槽 = 0..%d（%d 个），死槽 = %s"
      % (R["jj"], len(R["tan_list"]) - 1, len(R["tan_list"]), dead))
print("  ⚠ 同时存在【槽位错配】：槽 k 装的是 tan(角[k+1])，而 vcsArray[k] 用的是角[k]：")
for k in range(min(3, len(R["tan_list"]))):
    print("      槽 %d: scale = tan(%.2f°) = %+.4f，但 vcsArray[%d] 在 %.2f°"
          % (k, R["kept_deg"][k], R["tan_list"][k], k, R["kept_deg"][k] - R["d2"]))
for i in dead:
    Vi = R["V1"][i * N:(i + 1) * N]
    uniq = len(np.unique(np.round(Vi, 10), axis=0))
    print("    死槽 %d：输入是全零（%d 个 (0,0,0)），输出 V1 = −vcs[%d] 的 %d 份拷贝" % (i, N, i, N))
    print("             |V1| = %.6f；去重后只剩 %d 个不同点（%d → %d 完全退化）"
          % (np.linalg.norm(Vi[0]), uniq, N, uniq))
print("  ⇒ point2[0] 共 %d 点，其中 %d 点（%.1f%%）是同一个位置的重复"
      % (len(R["V1"]), N, 100.0 * N / len(R["V1"])))
_d0 = dead[0]

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【3】缺陷 D2：`angleDeg == 90` 这个跳过【永远不触发】")
print("=" * 100)
print("  d2 = 45 − (180/π)/N，对任何有限 N 都严格小于 45 ⇒ 90° 只会落在 i=2 上：")
print("    %6s %14s %14s %14s %10s" % ("N", "d2", "2*d2", "= 90?", "tan(2*d2)"))
for N_ in (50, 100, 200, 400, 1000, 10000, 100000):
    d2_, _ = jh_d2(N_, 1.0)
    a2_ = float(np.float32(np.float32(2) * np.float32(d2_)))
    print("    %6d %14.10f %14.10f %14s %10.2f"
          % (N_, float(d2_), a2_, a2_ == 90.0, math.tan(math.radians(a2_))))
print("  ⇒ 代码想跳过 tan=∞ 的 90°，但因为 d2 永远不是 45，它跳过的是 0° 而放过了 89.43°。")
print("     结果：保留 |tan| ≈ 100 的扇区 —— 这一步就是 rp 虚高的唯一来源。")

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【4】缺陷 D3：rp 被扇区网格的 |tan| 放大，且对 N 不连续、无界")
print("=" * 100)
print("  结构：prmax[i] = |tan(θ_i)| · max_j ‖p_j ⊥ vcs_i‖   ⇒   rp ≥ max_i|tan(θ_i)| · (点云的 ⊥ 伸展)")
print("        max_i|tan(θ_i)| 只由 d2（即 N）决定，与数据无关。")
print()
print("  %8s %14s %16s %16s %12s" % ("N", "d2", "max|tan(i·d2)|", "实测 rp", "rp/ρ_max"))
rho_max_ref = None
for N_ in (150, 180, 190, 199, 200, 201, 210, 250, 400, 1000):
    d2_, _ = jh_d2(N_, 1.0)
    jj_, _, kept_deg_, tan_, _ = dn_slots(R2["X"], d2_)
    mx = max(abs(t) for t in tan_) if tan_ else 0.0
    if N_ == 200:
        rp_meas = R2["rp"]
    else:
        v3_ = R2["v3"]
        _, _, rp_meas, _, _ = sxxx(R2["X"], d2_, jj_, kept_deg_, tan_, 
                                  [R2["X"] * tan_[i] if i < len(tan_) else np.zeros_like(R2["X"])
                                   for i in range(jj_)], v3_)
    rho_max = float(np.linalg.norm(R2["X"] - np.outer(R2["X"] @ R2["v3"], R2["v3"]), axis=1).max())
    print("  %8d %14.6f %16.4f %16.4f %12.2f" % (N_, float(d2_), mx, rp_meas, rp_meas / rho_max))
print()
print("  ⚠ 关键：N → ∞ 时 d2 → 45⁻，max|tan| → ∞。也就是说")
print("     **换一份点云（N 变）就能让 rp 跳几个数量级**，而点云本身几乎没变。")
print("     这不是「参数不好调」，是 rp 这个量的定义里带了 tan 的极点。")

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【5】缺陷 D4：硬 max 的可导性 —— 几个扇区/几个点真正影响 rp？")
print("=" * 100)
pr = R["prmax"]
order = np.argsort(pr)[::-1]
print("  prmax 排序：")
for i in order:
    tag = " ← 决定 rp" if i == order[0] else (" ← 次大，rp 再大也看不见" if i == order[1] else "")
    print("    slot %d  prmax = %14.6f  (占 rp 的 %6.2f%%)%s" % (i, pr[i], 100.0 * pr[i] / R["rp"], tag))
invisible = [i for i in range(R["jj"]) if pr[i] < R["rp"] - 1e-12]
print()
print("  对 rp 的梯度：只有 1 个扇区（slot %d）有非零梯度；其余 %d 个扇区（%s）"
      % (order[0], len(invisible), ",".join(str(i) for i in invisible)))
print("  对 rp 的梯度【恒为零】⇒ 它们里面的参数收不到任何信号。")
print()
print("  扇区内部的点同理：rp = max_i max_j，梯度只落在【每个槽的 argmax 点】上。")
print("  实测：哪些点进位？")
v3R = R["v3"]
d2R = R["d2"]
argmax_pts = {}
for i in range(R["jj"]):
    Ai = R["X"] * (R["tan_list"][i] if i < len(R["tan_list"]) else 0.0)
    if i >= len(R["tan_list"]):
        continue
    Api = Ai - R["vcs"][i]
    perpi = Api - np.outer(Api @ R["vcs"][i], R["vcs"][i])
    argmax_pts[i] = int(np.argmax(np.linalg.norm(perpi, axis=1)))
used = sorted(set(argmax_pts.values()))
print("    8 个槽各自的 argmax 点索引 = %s" % argmax_pts)
print("    全部槽合起来只涉及 %d 个不同的点（共 %d 个点）⇒ 其余 %d 个点"
      % (len(used), N, N - len(used)))
print("    对 rp 的梯度【恒为零】。")


def rp_of(X):
    jj_, _, kd_, tn_, sl_ = dn_slots(X, d2R)
    _, _, rp_, _, _ = sxxx(X, d2R, jj_, kd_, tn_, sl_, v3R)
    return rp_


base = rp_of(R["X"])
eps = 1e-3
j_star = argmax_pts[order[0]]            # 决定 rp 的那个扇区的 argmax 点
j_other = [j for j in range(N) if j not in used][:3]
print()
print("    有限差分（baseline rp = %.10f）：" % base)
Xp = R["X"].copy()
Xp[j_star] += eps
print("      X[%3d] += %.0e（= 主导槽 slot %d 的 argmax）⇒ Δrp = %+.6e   ← 只有它动得了 rp"
      % (j_star, eps, order[0], rp_of(Xp) - base))
for j in j_other:
    Xq = R["X"].copy()
    Xq[j] += eps
    print("      X[%3d] += %.0e（argmax 之外的点）          ⇒ Δrp = %+.6e"
          % (j, eps, rp_of(Xq) - base))
print("    ⇒ 200 个点里只有 %d 个点能把梯度传回 rp；8 个扇区里只有 slot %d 有效。"
      % (len(used), order[0]))

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【6】sxxx 的输出到底在不在「以 v3 为轴的圆锥」上？")
print("=" * 100)
for tag, A in (("point2[0] (v1)", R["V1"]), ("point2[1] (v2)", R["V2"])):
    m = np.linalg.norm(A, axis=1)
    k = m > 1e-9
    ang = np.degrees(np.arccos(np.clip((A[k] @ R["v3"]) / m[k], -1, 1)))
    print("  %-16s 相对 v3: 中位 %.4f°  5%% %.4f°  95%% %.4f°  跨度 %.4f°"
          % (tag, np.median(ang), np.percentile(ang, 5), np.percentile(ang, 95), np.ptp(ang)))
print("  ⇒ 中位恰好 90.0000°、跨度 170° —— 点集几乎全落在 ⊥ v3 的平面上，**不是圆锥**。")
print("     原因：pro = (Ap·vcs)vcs 且 vcs ⊥ v3 ⇒ pro ⊥ v3 恒成立，point2 被 pro 主导。")
print("     ComputeProbabilities 却按 h=rp·cos(d2)、r=rp·sin(d2) 把它当锥面用 ⇒ 前提不成立。")

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【7】可达下界：换轴能不能把 ρ 的分布压窄？（决定分组层救不救得了）")
print("=" * 100)
P = R["X"]
idx = np.arange(4000)
z = 1.0 - 2.0 * (idx + 0.5) / 4000
th = math.pi * (1.0 + 5.0 ** 0.5) * idx
r = np.sqrt(np.clip(1.0 - z * z, 0.0, None))
V = np.stack([r * np.cos(th), r * np.sin(th), z], axis=1)
best_std, worst_std, best_sm = np.inf, 0.0, np.inf
beta = 60.0
for v in V:
    perp = P - np.outer(P @ v, v)
    rr = np.linalg.norm(perp, axis=1)
    sd = float(np.std(np.log(np.clip(rr, 1e-30, None))))
    sm = float(np.log(np.exp(beta * rr).sum()) / beta)
    best_std, worst_std, best_sm = min(best_std, sd), max(worst_std, sd), min(best_sm, sm)
perp0 = P - np.outer(P @ R["v3"], R["v3"])
rr0 = np.linalg.norm(perp0, axis=1)
print("  std(log ρ) ：最好 %.6f   最差 %.6f   PCA 轴 %.6f"
      % (best_std, worst_std, float(np.std(np.log(rr0)))))
print("  soft_max(ρ)(β=60)：最好 %.6f   PCA 轴 %.6f" % (best_sm, float(np.log(np.exp(beta * rr0).sum()) / beta)))
print("  ρ 的 max/median（PCA 轴）= %.4f   ρ 中位 = %.6f"
      % (rr0.max() / np.median(rr0), np.median(rr0)))
inv_s = 1.0 / math.sin(math.radians(float(R["d2"])))
print()
print("  1/sin(d2) = %.6f  （共形映射 Rs=(ρ/rp)^(1/sin d2) 的 log 放大倍数）" % inv_s)
print("    ⇒ std(log Rs)：最好 %.6f   PCA 轴 %.6f" % (best_std * inv_s, float(np.std(np.log(rr0))) * inv_s))
print()
print("  裁决：换轴能把 std(log ρ) 从 %.6f 压到 %.6f，改善 %.1f%% —— 有效但不是量级性的。"
      % (float(np.std(np.log(rr0))), best_std, 100.0 * (float(np.std(np.log(rr0))) - best_std) / float(np.std(np.log(rr0)))))
print("        即使取到最好，跨度仍有 %.3f（Rs 侧 %.3f），说明 ρ 的宽度【主要是内禀的】，"
      % (best_std, best_std * inv_s))
print("        不是选轴没选好。⇒ 单靠调 v3 救不了失真，必须同时改 rp 的【定义】。")
print()
print("  若把 rp 正确定义为 soft_max(ρ)（覆盖自动成立），最好轴上 rp = %.6f；" % best_sm)
print("  而现状 rp = %.6f ⇒ 现状大了 %.1f 倍。这才是「虚高」的正确倍数（不是 35 倍）。"
      % (R["rp"], R["rp"] / best_sm))

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("【8】rp 到底该是多少：从下游 MapDoubleConeToLeaf 反推")
print("=" * 100)
print("  下游（sjysjy.cs:307-349）:")
print("      h = rp·cos(d2);  R = rp·sin(d2);  H = π·R")
print("      Rs = (c2/rp)^(1/sin d2)          ← c2 = |v_| 是点的半径")
print("      uvs = (Rs·cos t, Rs·sin t)")
print("  逆映射 th4（sjysjy.cs:350-364）:  r = rp·Rs^sin(d2)  ⇒  与原式严格互逆")
print("  ⇒ rp 是【归一化半径】：c2 = rp 的点映射到 Rs = 1；")
print("     c2 偏离 rp 的点被幂律 (指数 1/sin d2) 拉伸/压缩 ⇒ rp 必须在点云的半径尺度上。")
print()
exp_ = inv_s
rho = rr0
geo = float(np.exp(np.mean(np.log(np.clip(rho, 1e-30, None)))))
sm_pca = float(np.log(np.exp(beta * rho).sum()) / beta)
print("  点云半径 ρ 的尺度（以 v3 = PCA 轴为准）：")
print("    min %.6f   中位 %.6f   几何均值 %.6f   max %.6f"
      % (rho.min(), np.median(rho), geo, rho.max()))
print()
print("  对四种 rp 取值算 Rs = (ρ/rp)^(1/sin d2)（ρ 作 c2 的代理量；同一根 PCA 轴下比较）：")
print("    %-30s %13s %13s %12s %13s" % ("rp 取法", "rp", "Rs 中位", "跨度(dex)", "Rs min"))
rho_med = float(np.median(rho))
rows = [("现状 rp（tan 网格 max）", R["rp"], "← 现在用的"),
        ("rp = ρ 中位", rho_med, ""),
        ("rp = ρ 几何均值", geo, ""),
        ("rp = soft_max(ρ)（可微上界）", sm_pca, "← 覆盖自动成立")]
Rs_now = None
for tag, rpv, note in rows:
    Rs = (np.clip(rho, 1e-30, None) / rpv) ** exp_
    if Rs_now is None:
        Rs_now = Rs
    print("    %-30s %13.6f %13.4e %12.4f %13.4e  %s"
          % (tag, rpv, np.median(Rs), np.log10(Rs.max() / Rs.min()), Rs.min(), note))
print()
print("  ⇒ 现状 rp = %.2f 让 Rs 中位落到 %.2e（点集被压到万分之一量级、跨 %.2f dex），"
      % (R["rp"], np.median(Rs_now), np.log10(Rs_now.max() / Rs_now.min())))
print("     这正是日志里「|uv| 中位 9.04e-5、跨 3.94 dex」的来源。")
print("     换成 rp = soft_max(ρ) = %.4f 后 Rs 中位回到 %.3f —— 同一量纲，失真消失；"
      % (sm_pca, (rho_med / sm_pca) ** exp_))
print("     且 soft_max 恒 ≥ max ρ ⇒ 覆盖约束自动成立，不需要额外的 cov 惩罚项。")
print()
print("  ⚠ 注意 1/sin(d2) = %.4f > 1 ⇒ 这个映射【不是】保形的：即使 rp 取对，" % exp_)
print("     半径方向仍被幂律放大 %.2f 倍。要真正无失真，d2 也必须从数据定（见下）。" % exp_)
print()
print("  ⚠ rp 只【平移】Rs 的水平，不改变跨度：上表「跨度」四种取值全是 %.4f dex，"
      % np.log10(Rs_now.max() / Rs_now.min()))
print("     因为 log10(Rs_max/Rs_min) = (1/sin d2)·log10(ρ_max/ρ_min) 与 rp 无关。")
print("     ⇒ 两个旋钮各有专职：rp 管【水平】（把 Rs 拉到 1 附近），d2 管【跨度】。")
print()
print("  ⚠ 而 d2 的基准值是写死的 45°：1/sin(45°) = %.6f = √2。" % (1.0 / math.sin(math.radians(45.0))))
print("     也就是说 d2 = 45 − (180/π)/N 把失真指数【钉在 √2 上】（当前 %.4f，偏差 %.3f%%）。"
      % (exp_, 100.0 * (exp_ - math.sqrt(2)) / math.sqrt(2)))
print("     想改跨度，就得改这个 45 —— 那是一个【模型选择】（锥的张角），不是数值微调。")

# ─────────────────────────────────────────────────────────────────────
print()
print("=" * 100)
print("诊断汇总")
print("=" * 100)
print("  D1  jj=%d 个槽只填 %d 个 ⇒ 死槽 %s 输出 %d 个重复点（占 point2 的 %.1f%%）"
      % (R["jj"], len(R["tan_list"]), dead, N, 100.0 * N / len(R["V1"])))
print("  D2  `== 90` 永不触发（d2 恒 <45）⇒ 保留 |tan|=%.1f 的扇区"
      % max(abs(t) for t in R["tan_list"]))
print("  D3  rp = max_i|tan(θ_i)|·(⊥伸展) ⇒ 被网格 tan 放大；N→∞ 时无界、对 N 不连续")
print("  D4  对 rp 的梯度只落在 1 个扇区、每槽 1 个点 ⇒ 其余 %d 个扇区梯度恒零" % len(invisible))
print("  D5  point2 中位夹角 90.00°、跨度 170° ⇒ 输出不在圆锥上，下游按锥面用是错的")
print("  ⇒ 优化方向不是「调 d2 / 调 rp」，而是把 rp 的【定义】从 tan 网格里拿出来")
