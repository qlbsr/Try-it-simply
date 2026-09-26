# -*- coding: utf-8 -*-
"""直接看 Resources 里几个 json 是什么，并对点集做"是否在以主轴为轴的圆锥上"的判定。

在锥面上：点与轴夹角 = 常数。判定量 = 夹角跨度。
"""
import json
import glob
import os
import numpy as np

RES = r"C:\Users\23128\My project (2)\Assets\Resources"


def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def as_points(raw):
    def walk(o):
        if isinstance(o, dict):
            for k in ("points", "vertices", "data"):
                if k in o:
                    return walk(o[k])
            if all(k in o for k in ("x", "y", "z")):
                return [o["x"], o["y"], o["z"]]
            return None
        if isinstance(o, list):
            return o
        return None
    got = walk(raw)
    if got is None:
        return None
    try:
        A = np.array(got, dtype=float)
        if A.ndim == 2 and A.shape[1] == 3:
            return A
        if A.ndim > 2:
            return A.reshape(-1, A.shape[-1])
    except Exception:
        return None
    return None


def pca_axis(X):
    Y = X - X.mean(axis=0)
    _, _, vt = np.linalg.svd(Y, full_matrices=False)
    return vt[0] / np.linalg.norm(vt[0])


def main():
    for path in sorted(glob.glob(os.path.join(RES, "*.json"))):
        raw = load(path)
        P = as_points(raw)
        nm = os.path.basename(path)
        if P is None:
            print("%-28s 非点集（%s）" % (nm, type(raw).__name__))
            continue
        print("%-28s N=%-6d 形状 %s" % (nm, len(P), P.shape))
        if len(P) < 4:
            continue
        mag = np.linalg.norm(P, axis=1)
        ax = pca_axis(P)
        ang = np.degrees(np.arccos(np.clip(P @ ax / np.maximum(mag, 1e-30), -1, 1)))
        print("     |p| ∈ [%.4f, %.4f]（%.2f 数量级） 主轴 = (%+.4f,%+.4f,%+.4f)" %
              (mag.min(), mag.max(), np.log10(mag.max() / max(mag.min(), 1e-30)), ax[0], ax[1], ax[2]))
        print("     与主轴夹角: 中位 %.4f°，5%% %.4f°，95%% %.4f°，跨度 %.4f°  =>  %s" %
              (np.median(ang), np.percentile(ang, 5), np.percentile(ang, 95), np.ptp(ang),
               "在锥面上（跨度小）" if np.ptp(ang) < 2.0 else "不在任何以主轴为轴的锥面上"))


if __name__ == "__main__":
    main()
