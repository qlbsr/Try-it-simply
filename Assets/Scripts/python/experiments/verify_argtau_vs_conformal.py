"""
verify_argtau_vs_conformal.py
-----------------------------
用户方案: 舍弃体积比(cAxis 无意义), 改用 arg tau = atan2(b cos t, -a sin t) 算切向。

先确认 arg tau 是什么:
    椭圆 z(t) = a cos t + i b sin t
    dz/dt = -a sin t + i b cos t      <-- 切向(速度)向量
    arg tau = arg(dz/dt) = atan2(b cos t, -a sin t)     <-- 用户给的式子 ✓ 确实是切向方向角

再查它是不是共形角:
    椭圆的共形参数是 Joukowski 参数 t  (z = ((a+b)/2) w + ((a-b)/2)/w,  w = e^{it} 全纯)
    所以共形角 = t;  arg tau 是 t 的【非线性】重参数化。
本脚本量化两者的角偏差, 并与"弧长坐标"对照。
"""
import numpy as np

OUT = []
def P(*a):
    OUT.append(" ".join(str(x) for x in a))

P("=" * 78)
P("1. 先确认 arg tau = atan2(b cos t, -a sin t) 是切向方向角")
P("=" * 78)
a_, b_ = 1.0, 0.5
for t in (0.0, np.pi/6, np.pi/4, np.pi/3, np.pi/2):
    z = a_*np.cos(t) + 1j*b_*np.sin(t)
    dz = -a_*np.sin(t) + 1j*b_*np.cos(t)
    # 数值切向
    h = 1e-7
    dz_num = ((a_*np.cos(t+h) + 1j*b_*np.sin(t+h)) - (a_*np.cos(t-h) + 1j*b_*np.sin(t-h)))/(2*h)
    P(f"   t={np.degrees(t):6.1f}deg   arg(dz/dt)={np.degrees(np.angle(dz)):+9.4f}deg   "
      f"数值切向={np.degrees(np.angle(dz_num)):+9.4f}deg   一致? "
      f"{abs(np.angle(dz)-np.angle(dz_num))<1e-6}")

P("")
P("=" * 78)
P("2. arg tau 与【共形角 t】差多少度 ?   (同时给出弧长坐标对照)")
P("=" * 78)
tt = np.linspace(0, 2*np.pi, 200001)
P(f"   {'b/a':>7s} {'e':>8s} {'max|arg tau - pi/2 - t|':>25s} {'弧长版 u(t) 偏差':>18s}")
for r in (1.0, 0.9, 0.7, 0.5, 0.38, 0.2):
    a = 1.0; b = r
    e = np.sqrt(max(0.0, 1 - r*r))
    argtau = np.arctan2(b*np.cos(tt), -a*np.sin(tt))
    # t = 0 时 arg tau = pi/2 (a=b 时 arg tau = t + pi/2) => 比较 arg tau - pi/2 与 t
    d1 = np.angle(np.exp(1j*(argtau - np.pi/2 - tt)))
    dev1 = np.degrees(np.max(np.abs(d1)))
    if abs(r - 1.0) < 1e-12:
        dev2 = 0.0
    else:
        # 弧长版: 用参数化的弧长比 (闭式近似用不完全第二类; 这里用数值积分)
        dss = np.sqrt(a*a*np.sin(tt)**2 + b*b*np.cos(tt)**2)
        cum = np.concatenate([[0.0], np.cumsum(0.5*(dss[1:]+dss[:-1])*np.diff(tt))])
        u = cum/cum[-1]
        d2 = np.angle(np.exp(1j*2*np.pi*(u - tt/(2*np.pi))))
        dev2 = np.degrees(np.max(np.abs(d2)))
    P(f"   {r:7.2f} {e:8.4f} {dev1:25.4f} {dev2:18.4f}")
P("")
P("   数据里局部椭圆的偏心率: 中位 0.9232 => b/a ~ 0.38 => 上面那两列都很大")
P("   => arg tau 把角度扭转 ~26 度, 比弧长那版(~15 度)更差")

P("")
P("=" * 78)
P("3. 一般结论: 切向/法向角坐标系只在【常曲率(圆)】下共形")
P("=" * 78)
P("   沿法向平移的度规(平行曲线):  ds^2 = dn^2 + (1 - n*kappa)^2 * rho_c^2 d(theta_t)^2")
P("   其中 theta_t = 切向角, rho_c = 曲率半径。要与 d(theta_t)^2 共形, 必须 kappa = const")
P("   => 只有圆满足; 椭圆(kappa 逐点变)不满足 ✗")
P("   这与数值结果一致: b/a = 1(圆) 时偏差 0, 越扁越大。")

P("")
P("=" * 78)
P("4. 那么正确的角是什么 ?")
P("=" * 78)
P("   · 圆的环族  ->  共形角 = 方位角(线性)            ✓ 不需要椭圆积分")
P("   · 椭圆的环族 ->  共形角 = 椭圆参数 t (Joukowski)   ✓ 不是 arg tau, 也不是弧长")
P("                   但必须先满足【椭圆环 ⊥ 子午线】(上轮实测中位偏 6.56 度 => 不满足)")
P("   · 共焦椭圆族(环带) -> 共形角 ∝ F(·,k) (第一类)     ✓ 这才是椭圆积分当共形角的场合")
P("   · arg tau / 弧长 u(t) -> 只能当【标签】, 当角度都不对 ✗")

with open("verify_argtau_vs_conformal_out.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(OUT) + "\n")
print("written verify_argtau_vs_conformal_out.txt")
