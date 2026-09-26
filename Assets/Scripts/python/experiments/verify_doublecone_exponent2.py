"""
verify_doublecone_exponent2.py
------------------------------
用户的想法: 指数 = 2 不是"凑"出来的, 而是因为整个共形展开是【双锥】展开 —— 锥体有两个。

推论链:
  1. 单锥(半顶角 a): 锥面上斜距 s 处的圆, 周长 = 2*pi*s*sin(a);
     等距展开成平面扇形(半径保持 s) => 扇形角 Phi = 2*pi*sin(a)
  2. 双锥 = 两瓣, 各 Phi = 2*pi*sin(a)  => 总展开角 = 4*pi*sin(a)
  3. 闭合条件: 两瓣正好无缝无叠地铺满一整张平面(不做覆盖)
        4*pi*sin(a) = 2*pi   =>   sin(a) = 1/2   =>   a = 30 deg
  4. 共形幂指数 = 一整圈 / 单瓣展开角 = 2*pi / (2*pi*sin a) = 1/sin(a)
        a = 30 deg  =>  sin a = 1/2  =>  指数 = 2
  5. 于是 rho = (底数)^2

那么 ② (锥域: r(s) = s*sin a, s = |p|) 要求 rho = C*|p|^(1/sin a) = C*|p|^2
  =>  底数 必须【正比于 |p|】(斜率恰好 1, 且是 |p| 的纯函数)
这一步就把"底数该是什么"变成一个可判定的问题: 扫一遍链里的所有候选底数。
"""
import numpy as np
from verify_sjysjy_map import th2, dd2, q_from_to, q_rot, load_points

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P_ = load_points(r"C:\Users\23128\My project (2)\Assets\Resources\points.json")
N = len(P_)
mu = P_.mean(0)
ev, evec = np.linalg.eigh(np.cov((P_ - mu).T))
o = np.argsort(ev)[::-1]; evec = evec[:, o]
pc1 = evec[:, 0].copy()
if pc1[1] < 0:
    pc1 = -pc1
d2 = float(np.degrees(np.arccos(np.clip(pc1[1], -1, 1))))
rp = float(np.abs(P_).mean())
al = np.radians(d2)
h = rp * np.cos(al); R = rp * np.sin(al); H = np.pi * R

P("=" * 78)
P("1. 双锥闭合条件: 4*pi*sin(a) = 2*pi  =>  a = 30 deg  =>  指数 = 1/sin a = 2")
P("=" * 78)
P(f"  {'a(deg)':>8s} {'单瓣展开角 2pi sin a':>22s} {'双锥总展开角 4pi sin a':>24s} "
  f"{'相对 2pi':>12s} {'指数 1/sin a':>14s}")
for adeg in (15.0, 20.0, 25.0, 29.0, 30.0, 31.0, 35.0, 45.0, 63.8793, 90.0):
    a = np.radians(adeg)
    one = 2 * np.pi * np.sin(a); two = 4 * np.pi * np.sin(a)
    tag = "  <== 闭合" if abs(two - 2 * np.pi) < 1e-9 else ""
    P(f"  {adeg:8.4f} {one:22.10f} {two:24.10f} {two/(2*np.pi):12.8f} "
      f"{1/np.sin(a):14.8f}{tag}")
P(f"  4*pi*sin(30 deg) = {4*np.pi*np.sin(np.radians(30.0)):.15f}   2*pi = {2*np.pi:.15f}")
P("  (两瓣各张开 pi, 合起来正好 2pi = 一整张平面 => 双锥无锥顶曲率亏损;")
P("   与仓库里那句 'd2 = 30 deg => 4pi sin(d2) = 2pi (flat unroll)' 是同一件事)")

P("")
P("=" * 78)
P("2. 于是 ② 变成一句可判定的话: 底数必须 ∝ |p|")
P("=" * 78)
P("   ② (锥域, s=|p|, r(s)=s*sin a) 要求 rho = C|p|^(1/sin a);")
P("   指数=2 时 =>  rho = C|p|^2  =>  底数 = sqrt(rho/C) 必须 ∝ |p|")
P("   判据: log(底数) ~ log|p| 的斜率 = 1.000000 且 R^2 = 1.000000")

# ---- 逐点链 (与 C# 相同; ratio 与 theta2 无关, 任取非退化角)
th = np.radians(30.0)
a1, b1 = th2(th, H); v3 = a1 - b1; v3 = v3 / np.linalg.norm(v3)
up = np.array([0.0, 1.0, 0.0])
s = np.linalg.norm(P_, axis=1)
cols = {k: np.full(N, np.nan) for k in
        ("h1", "y", "Vc", "c2", "c3", "x", "w1", "w2", "cAxis", "vabc", "ratio")}
for i in range(N):
    a, b = th2(th, P_[i][1])
    h1 = np.linalg.norm(a - b); y = h1 / h
    Vc = y ** 3 * (1 / 3) * np.pi * H * 0.25 * h * h
    u2 = (a - b); u2 = u2 / np.linalg.norm(u2)
    q = q_from_to(v3, u2); v_ = q_rot(q, P_[i] * y); C = np.array([0.0, y * H, 0.0])
    c2 = np.linalg.norm(v_); c3 = dd2(np.zeros(3), C, v_)[0]
    t1 = (c3 / c2) ** 2 - 1; t2 = (c3 / h1) ** 2 - 1
    cols["h1"][i] = h1; cols["y"][i] = y; cols["Vc"][i] = Vc
    cols["c2"][i] = c2; cols["c3"][i] = c3; cols["x"][i] = c3 / c2
    if t1 < 0 or t2 < 0:
        continue
    w1 = np.sqrt(t1); w2 = np.sqrt(t2)
    cax = abs(h1 * w2 - h1 * w1) / (2 * np.pi)
    cols["w1"][i] = w1; cols["w2"][i] = w2; cols["cAxis"][i] = cax
    cols["vabc"][i] = np.pi * cax * cax * c3
    cols["ratio"][i] = np.pi * cax * cax * c3 / Vc

cand = {
    "|p|  (母线长=理论答案)": s,
    "2|p|/sqrt(h^2/4+H^2) (老半径)": 2 * s / np.sqrt(h * h + 4 * H * H),
    "c2 = y|p|": cols["c2"],
    "c3 = 椭圆周长(椭圆积分!)": cols["c3"],
    "c2/c3  (归一化弧长 u)": cols["c2"] / cols["c3"],
    "c3/c2 = 1/u": cols["x"],
    "1/w1 = 1/sqrt((c3/c2)^2-1)": 1 / cols["w1"],
    "1/w2 = 1/sqrt((c3/h1)^2-1)": 1 / cols["w2"],
    "w1": cols["w1"],
    "w2": cols["w2"],
    "h1": cols["h1"],
    "y": cols["y"],
    "cAxis": cols["cAxis"],
    "vabc = pi*cAxis^2*c3": cols["vabc"],
    "vabc/Vc  (现在的底数)": cols["ratio"],
    "sqrt(vabc/Vc)": np.sqrt(cols["ratio"]),
}
ls = np.log(s)
P("")
P(f"  {'候选底数':34s} {'斜率':>10s} {'R^2(poly1)':>12s} {'R^2(poly6)':>12s} "
  f"{'∝|p|?':>8s}")
rows = []
for nm, B in cand.items():
    m = np.isfinite(B) & (B > 0)
    lb = np.log(B[m]); u = ls[m]
    V1 = np.vander(u, 2); c1, *_ = np.linalg.lstsq(V1, lb, rcond=None)
    r1 = lb - V1 @ c1
    R1 = 1 - np.sum(r1 ** 2) / np.sum((lb - lb.mean()) ** 2)
    V6 = np.vander(u, 7); c6, *_ = np.linalg.lstsq(V6, lb, rcond=None)
    r6 = lb - V6 @ c6
    R6 = 1 - np.sum(r6 ** 2) / np.sum((lb - lb.mean()) ** 2)
    ok = "✅" if (abs(c1[0] - 1) < 1e-3 and R1 > 0.9999) else ""
    P(f"  {nm:34s} {c1[0]:10.4f} {R1:12.6f} {R6:12.6f} {ok:>8s}")
    rows.append((nm, c1[0], R1, R6))

P("")
P("=" * 78)
P("3. 读法")
P("=" * 78)
P("  · 只有 |p| 自己和老半径 2|p|/sqrt(h^2/4+H^2) 是严格的 ∝|p| (它们本来就是 |p| 的常数倍)")
P("  · 链里的量全部不是: 它们要么带局部相似因子 y, 要么是含 p.y 的形状量")
P("  · 换句话说: 双锥闭合给出指数 2 之后, ② 转而要求底数是一个【正比于 |p| 的长度】,")
P("    而链给的是【无量纲的体积比】+【形状依赖】—— 量纲和结构都对不上。")
P("  · 椭圆积分 (c3 = 椭圆周长 = 4aE(e); SolveTFromE 反演 E(phi,k)) 正好是【长度】那把尺,")
P("    所以它是能提供'长度类'底数的唯一来源; 但它度量的恰恰是'母线不是直线'的那部分弯曲,")
P("    而 ② 成立当且仅当母线是过原点的直线(域真的是锥) —— 两者天生对立。")

with open("verify_doublecone_exponent2_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_doublecone_exponent2_out.txt")
