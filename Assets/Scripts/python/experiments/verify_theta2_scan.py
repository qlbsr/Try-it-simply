"""verify_theta2_scan.py — 闭合残差随 theta2 的整条曲线, 找所有局部极小"""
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

def resid(tdeg):
    t = np.radians(tdeg); st, ct = np.sin(t), np.cos(t)
    h1 = 2 * np.sqrt(np.arctan(Y / st) ** 2 + (Y / st * ct) ** 2)
    y = h1 / h
    return k_marden(s * y, y * H, np.cos(t)) - tgt

L = []
L.append(f"d2 = {d2:.4f} deg,  rp = {rp:.4f},  target = sin^2(d2) = {tgt:.6f}")
L.append(f"({'theta2':>8s} {'1/sin':>8s} {'中位残差':>12s} {'std':>10s} {'|res|<0.01':>10s})")
grid = np.arange(5.0, 179.0, 5.0)
vals = []
for tdeg in grid:
    r = resid(tdeg)
    m = np.median(r)
    vals.append((tdeg, m, np.std(r), int(np.sum(np.abs(r) < 0.01)), 1 / np.sin(np.radians(tdeg))))
for tdeg, m, sd, cnt, inv in vals:
    L.append(f"({tdeg:8.1f} {inv:8.4f} {m:+12.4e} {sd:10.4e} {cnt:>7d}/{N})")
# 局部极小
L.append("")
L.append("局部极小(theta2, 中位残差, 1/sin, 几何含义):")
for i in range(1, len(vals) - 1):
    if abs(vals[i][1]) <= abs(vals[i - 1][1]) and abs(vals[i][1]) <= abs(vals[i + 1][1]):
        L.append(f"   {vals[i][0]:7.1f} deg   {vals[i][1]:+.4e}   1/sin = {vals[i][4]:.4f}")
# 指定候选
L.append("")
L.append("指定候选:")
for nm, tdeg in (("双锥闭合 4pi sin t=2pi", 30.0), ("90 - d2 (数据轴与 v3 的夹角)", 90.0 - d2),
                 ("d2 本身", d2), ("2*d2-90", 2 * d2 - 90.0), ("90", 90.0),
                 ("闭合最优 103.2", 103.2132)):
    r = resid(tdeg)
    L.append(f"   {nm:26s} theta2={tdeg:9.4f} deg  1/sin={1/np.sin(np.radians(tdeg)):7.4f}  "
             f"中位 {np.median(r):+12.4e}  std {np.std(r):10.4e}  "
             f"|res|<0.01 {int(np.sum(np.abs(r)<0.01)):3d}/{N}")
open("verify_theta2_scan_out.txt", "w", encoding="utf-8").write("\n".join(L) + "\n")
print("written")
