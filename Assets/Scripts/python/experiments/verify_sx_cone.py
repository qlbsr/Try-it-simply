# -*- coding: utf-8 -*-
"""严格复刻 dn() + sxxx()（sjy.cs 71-180 行），检验"经过 sx 后点集就是以 v3 为轴的圆锥上"。

C# 原文（注意它的索引：写的是 vector3s1[i]，而 s[i] 是"跳过 0/90 之后"的第 i 个 tan）：
  dn():   jj = (int)(360/d2) = 8
          保留角 = {i*d2 : i*d2 != 0 且 != 90} = {44.71, 89.43, ..., 312.99}（7 个）
          slot i (i<7) :  point1s[i] = vector3s * tan(保留角[i])
          slot 7       :  全零（没有第 8 个 tan 去填）
  sxxx(): v3 = nsjy.pca(vector3s)（点云主轴）；cs = normalize(cross(v3, up))
          vcsArray[i] = AngleAxis(i*d2, v3) * cs        ← 扇区方向用它自己的 i
          prmax[i]    = max |q_perp(vcsArray[i])|,  q in point1s[i]
          rp          = max_i prmax[i]
          Ap = q - vcs ; pro = Project(Ap, vcs) ; perp = Ap - pro ; pm = |perp|
          a = sqrt(prmax[i]^2 - pm^2) ; dir = perp/pm ; point2[0] = pro + dir*a
"""
import json
import math
import numpy as np

D2 = 44.7135272767
PTS = r"C:\Users\23128\My project (2)\Assets\Resources\points2.json"   # sjy11.cs: jsonpy("points2")


def load_points(path=PTS):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    def pick(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return pick(o[k])
            return [[o["x"], o["y"], o["z"]]]
        return o
    return np.array(pick(raw), dtype=float).reshape(-1, 3)


def pca_axis(X, center=True):
    Y = X - X.mean(axis=0) if center else X
    _, _, vt = np.linalg.svd(Y, full_matrices=False)
    return vt[0] / np.linalg.norm(vt[0])


def rot_about(v, axis, deg):
    a = axis / np.linalg.norm(axis)
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return v * c + np.cross(a, v) * s + a * float(np.dot(a, v)) * (1 - c)


def main():
    X = load_points()
    N = len(X)
    jj = int(360 / D2)
    angles = [i * D2 for i in range(jj)]
    kept = [i for i in range(jj) if not (angles[i] == 0 or angles[i] == 90)]
    tan_kept = [math.tan(math.radians(angles[i])) for i in kept]

    print("N = %d, d2 = %.6f°, jj = %d" % (N, D2, jj))
    print("扇区角 i*d2 = %s" % ["%.2f" % a for a in angles])
    print("dn() 保留（跳过 0/90）= %s" % ["%.2f" % angles[i] for i in kept])
    print("对应 tan = %s" % ["%.4f" % t for t in tan_kept])

    v3c = pca_axis(X, True)
    v3u = pca_axis(X, False)
    print("\nPCA(中心化) v3 = (%+.6f, %+.6f, %+.6f)" % tuple(v3c))
    print("PCA(不中心) v3 = (%+.6f, %+.6f, %+.6f)" % tuple(v3u))

    # ---- dn() 的槽位：slot i (i<7) 用 tan_kept[i]；slot 7 全零 ----
    slots = [(X * tan_kept[i]) if i < len(tan_kept) else np.zeros((N, 3)) for i in range(jj)]
    print("\ndn() 槽位: " + ", ".join(
        "slot%d←tan(%.2f°)=%+.4f" % (i, angles[i], tan_kept[i]) if i < len(tan_kept)
        else "slot%d←全零" % i for i in range(jj)))

    v3 = v3c
    cs = np.cross(v3, [0.0, 1.0, 0.0]); cs /= np.linalg.norm(cs)
    vcs = np.array([rot_about(cs, v3, angles[i]) for i in range(jj)])

    prmax = np.zeros(jj)
    for i in range(jj):
        Q = slots[i]
        Ap = Q - vcs[i]
        perp = Ap - np.outer(Ap @ vcs[i], vcs[i])
        prmax[i] = np.linalg.norm(perp, axis=1).max()
    rp = prmax.max()
    print("\nprmax = %s" % ["%.4f" % v for v in prmax])
    print("rp = max prmax = %.4f" % rp)

    parts, ang_v3 = [], []
    for i in range(jj):
        Q = slots[i]
        Ap = Q - vcs[i]
        pro = np.outer(Ap @ vcs[i], vcs[i])
        perp = Ap - pro
        pm = np.linalg.norm(perp, axis=1)
        a = np.sqrt(np.maximum(0.0, prmax[i] ** 2 - pm ** 2))
        dirv = np.where(pm[:, None] > 1e-6, perp / np.maximum(pm[:, None], 1e-30), 0.0)
        V = pro + dirv * a[:, None]
        parts.append(V)
    V = np.vstack(parts)
    mag = np.linalg.norm(V, axis=1)
    ok = mag > 1e-9
    print("\npoint2[0]: %d 点（8 槽 × %d）；|p| 范围 [%.4f, %.4f]，其中 |p|<1e-9 的有 %d 个" %
          (len(V), N, mag[ok].min(), mag[ok].max(), int((~ok).sum())))

    print("\n--- 是否以 v3 为轴的圆锥：锥面上该夹角必须恒定 ---")
    for nm, ax in (("PCA(中心化)", v3c), ("PCA(不中心)", v3u)):
        ang = np.degrees(np.arccos(np.clip(V[ok] @ ax / mag[ok], -1, 1)))
        print("相对 %-12s: 中位 %.4f°，5%% %.4f°，95%% %.4f°，跨度 %.4f°" %
              (nm, np.median(ang), np.percentile(ang, 5), np.percentile(ang, 95), np.ptp(ang)))

    print("\n--- 各槽内部：相对该槽自己的 vcsArray[i] 的夹角 ---")
    for i in range(jj):
        Vi = parts[i]
        mi = np.linalg.norm(Vi, axis=1)
        k = mi > 1e-9
        if k.sum() == 0:
            print("  slot %d: 全为原点" % i); continue
        ang = np.degrees(np.arccos(np.clip((Vi[k] @ vcs[i]) / mi[k], -1, 1)))
        print("  slot %d (scale %+9.4f, prmax %9.4f): 中位 %.4f°，跨度 %.4f°" %
              (i, tan_kept[i] if i < len(tan_kept) else 0.0, prmax[i], np.median(ang), np.ptp(ang)))


if __name__ == "__main__":
    main()
