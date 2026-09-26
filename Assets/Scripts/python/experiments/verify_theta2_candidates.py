"""verify_theta2_candidates.py — 各候选 theta2 在闭合假设下的残差对照"""
import numpy as np
from verify_sjysjy_map import load_points

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
rp = float(np.abs(P_).mean())
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
al = np.radians(d2)
h = rp * np.cos(al); H = np.pi * rp * np.sin(al)
Y = P_[:, 1]; s = np.linalg.norm(P_, axis=1)
tgt = np.sin(al) ** 2

def k_marden(u, w, g):
    p = u * u + w * w; q = u * w
    S = np.sqrt(np.maximum(p * p - 2 * p * q * g + q * q * (4 * g * g - 3), 0.0))
    return 2 * S / (p - q * g + S)

lines = [f"target k_cone = sin^2(d2) = {tgt:.6f}   d2 = {d2:.4f} deg   rp = {rp:.4f}",
         f"{'theta2(deg)':>12s} {'1/sin':>9s} {'k_mard 中位':>12s} {'残差中位':>12s} "
         f"{'残差std':>10s} {'|res|<0.01':>11s} {'y 中位':>9s}"]
for tdeg in (9.188, 30.0, 63.8793, 66.9341, 90.0, 103.2132):
    t = np.radians(tdeg); st, ct = np.sin(t), np.cos(t)
    h1 = 2 * np.sqrt(np.arctan(Y / st) ** 2 + (Y / st * ct) ** 2)
    y = h1 / h
    u = s * y; w = y * H
    r = k_marden(u, w, np.cos(t)) - tgt
    lines.append(f"{tdeg:12.4f} {1/st:9.4f} {np.median(r)+tgt:12.6f} {np.median(r):+12.4e} "
                 f"{np.std(r):10.4e} {int(np.sum(np.abs(r)<0.01)):>7d}/{N} {np.median(y):9.4f}")
open("verify_theta2_candidates_out.txt", "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("written")
