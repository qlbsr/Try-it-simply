"""verify_theta2_crossings.py — 细扫闭合残差的零点"""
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
Y = P_[:, 1]; s = np.linalg.norm(P_, axis=1); tgt = np.sin(al) ** 2

def med_res(tdeg):
    t = np.radians(tdeg); st, ct = np.sin(t), np.cos(t)
    h1 = 2 * np.sqrt(np.arctan(Y / st) ** 2 + (Y / st * ct) ** 2)
    y = h1 / h
    u = s * y; w = y * H; g = np.cos(t)
    p = u * u + w * w; q = u * w
    S = np.sqrt(np.maximum(p * p - 2 * p * q * g + q * q * (4 * g * g - 3), 0.0))
    return np.median(2 * S / (p - q * g + S) - tgt)

g1 = np.arange(28.0, 40.0, 0.05)
v1 = np.array([med_res(t) for t in g1])
i1 = int(np.where(np.diff(np.sign(v1)) != 0)[0][0])
t1 = g1[i1] - v1[i1] * 0.05 / (v1[i1 + 1] - v1[i1])
g2 = np.arange(98.0, 106.0, 0.05)
v2 = np.array([med_res(t) for t in g2])
i2 = int(np.where(np.diff(np.sign(v2)) != 0)[0][0])
t2 = g2[i2] - v2[i2] * 0.05 / (v2[i2 + 1] - v2[i2])

L = [f"d2 = {d2:.4f} deg   rp = {rp:.4f}   target = sin^2(d2) = {tgt:.6f}",
     "闭合残差(中位)的两个零点:",
     f"   零点 1: theta2 = {t1:.4f} deg   1/sin = {1/np.sin(np.radians(t1)):.6f}",
     f"   零点 2: theta2 = {t2:.4f} deg   1/sin = {1/np.sin(np.radians(t2)):.6f}",
     f"   双锥闭合角 30.0000 deg   1/sin = 2.000000   (与零点1 相差 {abs(t1-30):.3f} deg)",
     "",
     "在零点1 附近的残差:",
     ]
for t in (28.0, 29.0, 30.0, 31.0, 32.0, t1, 34.0, 35.0, 36.0, 40.0):
    L.append(f"   theta2 = {t:8.4f} deg   中位残差 {med_res(t):+12.4e}")
open("verify_theta2_crossings_out.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written")
