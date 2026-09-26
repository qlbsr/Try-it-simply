"""
verify_complex_to_angle.py
--------------------------
用户指的"把复数转为角的函数" = legacy/sjy112.cs 里的

    public static class ComplexToAngle
        TauToAngle(Complex tau)                 -> lambda(tau).Phase
        AngleToTau(double angle)                -> 反解 tau
        Jd2ToAngleRadius(Complex jd2)           -> (jd2.Phase, jd2.Magnitude)   <-- 直接的"复数->角"
        AngleRadiusToJd2(angle, radius)         -> FromPolarCoordinates
        ComputeComplexJd2(d1, d2)               -> Complex.Asin(sj)*180/pi
        Jd2ToAngles(jd2)                        -> 反推 (d1,d2)

于是 theta2 的正确定法不是"要求虚部为 0", 而是:
    解出【复数根】  ->  取它的 .Phase 当角度   (Jd2ToAngleRadius)

本脚本: 对当前数据把这条链算出来, 并和仓库里已有的 16.0002deg = asin(cos30/pi) 对照。
"""
import numpy as np
from verify_sjysjy_map import find_solutions, eq, th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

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

canon = math_asin = np.degrees(np.arcsin(np.cos(np.radians(30.0)) / np.pi))

P("=" * 78)
P(f"d2 = {d2:.6f} deg   rp = {rp:.6f}")
P(f"仓库里的参考角: asin(cos30/pi) = {canon:.6f} deg   (= {np.radians(canon):.10f} rad)")
P(f"                cos30/pi        = {np.cos(np.radians(30.0))/np.pi:.10f}  (rad 数值)")
P("=" * 78)

P("")
P("1. 复数根 -> (角度, 半径)   [ComplexToAngle.Jd2ToAngleRadius]")
P("=" * 78)
sols = find_solutions(al)
P(f"   {'复数根 theta':>26s} {'|F|':>10s} {'Phase(rad)':>12s} {'Phase(deg)':>12s} {'Magnitude':>11s}")
roots = []
for z in sols:
    res = abs(eq(z, al))
    if res > 1e-9:
        continue
    ph = np.angle(z); mg = abs(z)
    roots.append((z, ph, mg))
    P(f"   {z.real:+.6f}{z.imag:+.6f}i {res:10.2e} {ph:+12.8f} {np.degrees(ph):+12.6f} {mg:11.6f}")

P("")
P("2. 取哪一支 ?  (相位成 +- 对出现)")
P("=" * 78)
pos = [r for r in roots if r[1] > 0]
neg = [r for r in roots if r[1] < 0]
P(f"   正相位: " + ", ".join(f"{np.degrees(r[1]):+.6f} deg" for r in pos))
P(f"   负相位: " + ", ".join(f"{np.degrees(r[1]):+.6f} deg" for r in neg))
if pos:
    th_c2a = float(pos[0][1])
    P(f"   => theta2 = |Phase| = {np.degrees(th_c2a):.6f} deg = {th_c2a:.10f} rad")
    P(f"      1/sin(theta2) = {1/np.sin(th_c2a):.6f}")
    P(f"      与 asin(cos30/pi) 差 {np.degrees(th_c2a)-canon:+.6f} deg "
      f"({abs(np.degrees(th_c2a)-canon)/canon*100:.4f} %)")
    P(f"      相位(rad) = {th_c2a:.10f}   vs   cos30/pi = "
      f"{np.cos(np.radians(30.0))/np.pi:.10f}   差 "
      f"{abs(th_c2a-np.cos(np.radians(30.0))/np.pi)/(np.cos(np.radians(30.0))/np.pi)*100:.4f} %")

P("")
P("3. 相位角随 d2 怎么变 ?  (看它是不是就是那个 16 度)")
P("=" * 78)
P(f"   {'d2(deg)':>9s} {'复数根实部':>12s} {'虚部':>12s} {'Phase(deg)':>12s} {'1/sin':>9s}")
for dd in (20.0, 30.0, 45.0, 60.0, 63.8793, 75.0, 85.0):
    s_ = find_solutions(np.radians(dd))
    cand = [z for z in s_ if abs(eq(z, np.radians(dd))) < 1e-9]
    cand = sorted(cand, key=lambda z: (np.angle(z) if np.angle(z) > 0 else 9))
    if not cand:
        continue
    z = cand[0]; ph = np.angle(z)
    P(f"   {dd:9.4f} {z.real:+12.6f} {z.imag:+12.6f} {np.degrees(ph):12.6f} "
      f"{1/np.sin(ph):9.6f}")
P(f"   (参考: asin(cos30/pi) = {canon:.6f} deg —— 看哪一个 d2 的相位正好落在它上面)")

P("")
P("=" * 78)
P("4. theta2 = 相位角 时的表现 (对比其它候选)")
P("=" * 78)
def chain(th):
    up = np.array([0.0, 1.0, 0.0])
    c1, c2 = th2(th, H); v3 = (c1 - c2); v3 = v3 / np.linalg.norm(v3)
    rat = np.full(N, np.nan); u2s = np.zeros((N, 3)); fb = 0
    for i in range(N):
        u, w = th2(th, P_[i][1])
        h1 = np.linalg.norm(u - w); y = h1 / h
        Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
        u2 = (u - w); u2 = u2 / np.linalg.norm(u2); u2s[i] = u2
        if np.linalg.norm(np.cross(v3, u2)) < 1e-12:
            fb += 1
        q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y)
        C = np.array([0.0, y * H, 0.0])
        c2_ = np.linalg.norm(v_); c3_ = dd2(np.zeros(3), C, v_)[0]
        t1 = (c3_ / c2_) ** 2 - 1; t2 = (c3_ / h1) ** 2 - 1
        if t1 < 0 or t2 < 0 or Vc <= 0:
            continue
        cax = abs(h1 * np.sqrt(t2) - h1 * np.sqrt(t1)) / (2 * np.pi)
        rat[i] = np.pi * cax * cax * c3_ / Vc
    return rat, v3, u2s, fb
cands = [("复根相位 15.8157deg", th_c2a if pos else np.radians(15.8157)),
         ("16.0002deg (asin cos30/pi)", np.radians(canon)),
         ("包络角 85.5377deg", np.pi / 2 - float(np.arctan2(0.5 * h, H))),
         ("30deg (双锥闭合)", np.radians(30.0)),
         ("fzj 4.4623deg", float(np.arctan2(0.5 * h, H)))]
for nm, th in cands:
    rat, v3, u2s, fb = chain(th)
    nu2 = len(np.unique(np.round(u2s, 8), axis=0))
    P(f"   {nm:28s} theta2 = {np.degrees(th):9.4f} deg  1/sin = {1/np.sin(th):8.4f}")
    P(f"   {'':28s} v3 = {np.round(v3,6)}  u2 方向数 {nu2}  兜底 {fb}  "
      f"ratio 中位 {np.nanmedian(rat):.4f}")

with open("verify_complex_to_angle_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_complex_to_angle_out.txt")
