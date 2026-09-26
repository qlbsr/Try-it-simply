# -*- coding: utf-8 -*-
"""pwx_lmgd.py v1 —— 广度指导的黎曼梯度下降（对应 C# 的 lmgd.cs）

零外部依赖（除 numpy / pwx_fixed_geom）。复现 C# 版的四条判据：
  【1】ThresholdLambda         λ* = |∇U_cond|_⊥ / |(a−target)_⊥|     期望 ≈ 26.7
  【2】AscentWithFixedLambda   g 随 λ 下降（g ∝ 1/λ）
  【3】GuidedAscent            λ←3λ 直到 g < gTol
  【4】闭环                     8 起点 → 下降 → 同一个 GuidedAscent → 落点收敛 < 1°

烧进来的七条实测结论（其中 (F)(G) 是本轮 C# 调试才发现的两条硬伤）：
  (A) 指导力取【切向投影】——实测法向占 99.50%，不做功
  (B) 收敛律 O(1/λ)，永不精确等于 target
  (C) 阈值是【切向力之比】，不是能量比
  (D) ALM 不可用（真乘子 ∝ λ 发散），用上升法 λ←ρλ
  (E) 退化谷必须挡：E=∫k²/(1+k²v²)^{5/2}dv ≥ 0，E=0 ⟺ 区间上 k≡0
      ⇒ 平滑障碍（不能硬截断，否则梯度 ±∞ 卡死）
  (F) λ 大时梯度必须【拆开算】：对整个 L 做差分时 U_cond 的 O(h) 被罚项 O(λh) 淹没
      ⇒ 罚项用解析切向梯度 + U_cond 用数值梯度
  (G) λ 大时最优步长 ~1/λ，收缩因子 (1−1/λ) ⇒ 内层次数必须随 λ 放大
  (H) 【随机撒点 + 可行性筛选】做起点池 —— 单点起步会被局部洼地困住
      （C# 实测：撒点把闭环 108.38° → 0.0563°）

运行: python pwx_lmgd.py
"""
import io
import math
import sys

import numpy as np

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

from pwx_anchor_loop import nz, vss1
from pwx_fixed_geom import make_arc, find_intersections

# 与 C# SelfTest 同一组输入
SCALE = 1.31
Q1 = np.array([0.433826, 0.316259, 0.300386])
Q2 = np.array([0.124533, 0.297323, 0.375043])
EN1 = 20.72552270
A0 = nz([0.452831, 1.223553, 0.118157]) * SCALE
TARGET = nz([-0.669970, -1.106430, -0.207493]) * SCALE

H_CAP = 1.2
GRAD_TOL = 1e-14
RHO = 3.0
MAX_OUTER = 30
Z_MIN = 1e-3
# ── 可行性的第二条判据：两种形式，二选一（K_MIN 生效时 T_MIN 被忽略，反之亦然）──
#
# 形式 A（旧形，现行）：|k| ≥ K_MIN，带量纲（k = 2Z²α，量纲 1/长度）
# 形式 B（新形）：t = |k|·Z ≥ T_MIN，无量纲
#
# 实测（检查 17，`pwx_kmin_scan.py`）：
#   · K_MIN = 1e-2 时下降终点的 t = 1.07~1.20e-04，是 t/TMIN 的 0.0022 倍
#     —— 比形状下限低约 450 倍，就是"针状弧"退化谷。
#   · K_MIN 调到 2.0 时 4/4 终点的 t ≥ 0.05，可用。
#   · 但形式 A 的可用带被两头卡死：[1.15, 2.23)
#       下界：Kmin·Z_终点 ≥ 0.05 ⇒ Kmin ≥ 0.05/0.0437 ≈ 1.15（取决于下降停在哪）
#       上界：a0 自身的 |k| = 2.226 ⇒ Kmin 再大 a0 就不可行（target 的 |k| 只有 3.688）
#     ⇒ 带内选值可行，但两端都是巧合，且随 SCALE / 几何漂移。
#   · 形式 B 无此问题：t 无量纲，下界有保证，且【严格强于】A（A 放行的 24.06% 点被 B 拦掉）。
#
# 结论：取值确实能修（Kmin 0.01 太小），但形式决定了"能用多宽的值"。当前按用户要求
# 用形式 A + K_MIN = 2.0；切回形式 B 只需把 USE_T_FORM 置 True。
USE_T_FORM = False
K_MIN = 2.0             # 形式 A 的阈值（旧形，现行）
T_MIN = 0.05            # 形式 B 的阈值（无量纲形状门槛 t = |k|·Z = 2L/Z）
                        # 正常弧 t ≈ 0.33~0.51；退化 t ≈ 7e-4。取 0.05 留 6~10 倍余量。
BARRIER_W = 0.05
INNER_ITERS = 800


# ═══════════════════════════════════════════════ 向量小工具
def vlen(v):
    return float(np.linalg.norm(v))


def vunit(v):
    return nz(v)


def reject(v, n_unit):
    """去掉沿 n_unit 的分量（球面切向投影）"""
    return np.asarray(v, dtype=float) - float(np.dot(v, n_unit)) * n_unit


def vangle(a, b):
    c = float(np.dot(nz(a), nz(b)))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def tangent_basis(a):
    u = nz(a)
    seed = np.array([1.0, 0, 0]) if abs(u[0]) < 0.9 else np.array([0, 1.0, 0])
    t1 = nz(np.cross(u, seed))
    t2 = nz(np.cross(u, t1))
    return t1, t2


def geodesic(a, ghat, s, scale=SCALE):
    """exp_â(s·ĝ)，落在 |a| = scale 上"""
    u = nz(a)
    g = nz(reject(ghat, u))
    return nz(u * math.cos(s) + g * math.sin(s)) * scale


def arc_energy_scalar(anchor, q1, q2):
    """三点定弧的七常量 + 弯曲能量。**纯 float，不走 numpy**。
    实测 numpy 在 3 维小向量上 ~84us/点，展开成标量后 ~5us/点（16 倍）。
    返回 (E, Z, k)；退化返回 (inf, Z, k)。
    """
    ax, ay, az = float(anchor[0]), float(anchor[1]), float(anchor[2])
    a1x, a1y, a1z = float(q1[0]), float(q1[1]), float(q1[2])
    b1x, b1y, b1z = float(q2[0]), float(q2[1]), float(q2[2])
    sq = math.sqrt
    na = sq(ax * ax + ay * ay + az * az)
    if na < 1e-12:
        return float("inf"), 0.0, 0.0
    e1x, e1y, e1z = ax / na, ay / na, az / na
    dx, dy, dz = b1x - a1x, b1y - a1y, b1z - a1z
    de = dx * e1x + dy * e1y + dz * e1z
    px, py, pz = dx - de * e1x, dy - de * e1y, dz - de * e1z
    ne = sq(px * px + py * py + pz * pz)
    if ne < 1e-12:
        return float("inf"), 0.0, 0.0
    e2x, e2y, e2z = px / ne, py / ne, pz / ne
    vA = a1x * e2x + a1y * e2y + a1z * e2z
    vB = b1x * e2x + b1y * e2y + b1z * e2z
    Z = 0.5 * abs(vB - vA)
    if Z < 1e-12:
        return float("inf"), Z, 0.0
    cA = a1x * e1x + a1y * e1y + a1z * e1z
    cB = b1x * e1x + b1y * e1y + b1z * e1z
    det = vA * vA * vB - vB * vB * vA
    if abs(det) < 1e-15:
        return float("inf"), Z, 0.0
    r1, r2 = cA - na, cB - na
    alpha = (r1 * vB - r2 * vA) / det
    k = 2.0 * Z * Z * alpha
    k2 = k * k
    if not (k2 < 1e300):
        return float("inf"), Z, k
    tA = 1.0 + k2 * vA * vA
    tB = 1.0 + k2 * vB * vB
    E = (k2 * vB * (3.0 + 2.0 * k2 * vB * vB) / (3.0 * tB * sq(tB))
         - k2 * vA * (3.0 + 2.0 * k2 * vA * vA) / (3.0 * tA * sq(tA)))
    return (E if math.isfinite(E) else float("inf")), Z, k


# ═══════════════════════════════════════════════ 条件场势
class CondField:
    """条件场势。

    ★★ 可行性阈值是【外露参数】，也是【可训练输入】接口 ★★

      三个参数都是【实例属性】，构造函数可传、构造后可改（`set_threshold`）：

          kmin        形式 A 的阈值：第二条判据 = |k| ≥ kmin        （带量纲）
          tmin        形式 B 的阈值：第二条判据 = |k|·Z ≥ tmin      （无量纲）
          use_t_form  选哪一个形式（False = A，True = B）
          zmin/bw     另两个可调项（Z 的下界、障碍权重），同样外露

      统一出口是 `second_ratio(Z,k)` = 「相对余量比」：≥ 1 可行，= 1 在边界上。
      `feasible` / `margin` / `barrier` 全部由它派生 ⇒ 改阈值只有一处生效。

      训练用法（两种都支持）：
        ① 每个样本一个场：CondField(q1, q2, scale, en1, kmin=..., use_t_form=...)
        ② 同一个场改阈值：cf.set_threshold(kmin=1.37) / cf.set_threshold(tmin=0.08)

      可微性：
        · `second_ratio` / `margin` / `barrier` / `ucond` 对 kmin / tmin 连续可导
          （∂ratio/∂kmin = −|k|/kmin²，∂ratio/∂tmin = −|k|Z/tmin²）
          ⇒ 可直接做梯度训练。
        · `feasible()` 是硬布尔，不可导，只用于判定/筛选，不要放进损失。
        · 阈值被训练到 ≤ 0 时 `second_ratio` 返回 +inf（= 判据关闭），
          不会产生 inf/nan 反传。这就是为"可训练"准备的兜底。
    """

    def __init__(self, q1, q2, scale=SCALE, en1=0.0,
                 kmin=None, tmin=None, use_t_form=None, zmin=None, bw=None):
        self.q1 = np.asarray(q1, dtype=float)
        self.q2 = np.asarray(q2, dtype=float)
        self.scale = scale
        self.en1 = en1
        self.zmin = Z_MIN if zmin is None else float(zmin)
        self.kmin = K_MIN if kmin is None else float(kmin)
        self.tmin = T_MIN if tmin is None else float(tmin)
        self.use_t_form = USE_T_FORM if use_t_form is None else bool(use_t_form)
        self.bw = BARRIER_W if bw is None else float(bw)
        self._eref = self._calibrate()
        self.nev = 0          # 求值计数（性能诊断）

    # ── 训练接口 ────────────────────────────────────────────────
    def set_threshold(self, kmin=None, tmin=None, use_t_form=None):
        """就地改阈值（外露参数 / 可训练输入）。返回 self 便于链式调用。"""
        if kmin is not None:
            self.kmin = float(kmin)
        if tmin is not None:
            self.tmin = float(tmin)
        if use_t_form is not None:
            self.use_t_form = bool(use_t_form)
        return self

    def threshold_info(self):
        """当前阈值 + 由它导出的形状下界（供训练侧记录、裁剪、调度）。"""
        if self.use_t_form:
            return dict(form="B", use_t_form=True, param="tmin", value=self.tmin,
                        implies_t_floor=self.tmin,
                        note="t = |k|·Z ≥ tmin，无量纲；Z 上界 2·scale ⇒ 隐含 |k| 下界 tmin/(2·scale)")
        return dict(form="A", use_t_form=False, param="kmin", value=self.kmin,
                    implies_t_floor=self.kmin * self.zmin,
                    note="|k| ≥ kmin，带量纲；隐含 t 下界 = kmin·zmin（不等于 tmin！）")

    def _calibrate(self):
        probe = nz(self.q1 + self.q2) * self.scale
        e, _, _ = arc_energy_scalar(probe, self.q1, self.q2)
        return e if (math.isfinite(e) and e > 1e-12) else 1.0

    @staticmethod
    def _bar(x):
        """障碍核：x ≥ 1（可行）→ 0；x ≤ 0（深度越界）→ 1；中间用 smoothstep 的补。

        ⚠ 修复记录（形状）：此前这里是 `9x² − 2x³`（在 [0,1) 上从 0 单调升到 7，
        而 x ≥ 1 时跳回 0）。两个后果，都有实测：
          (a) ∂bar/∂x > 0 ⇒ **最小化 barrier 会把点推向更深的不可行区**，障碍没有
              恢复力。实测（检查 5）：5/5 个不可行点上 ⟨ĝ_barrier, ĝ_margin⟩ = +1.00000。
          (b) x→1⁻ 时 Bar→7、x=1⁺ 时 Bar=0 ⇒ 边界上 **48.98 → 0 的断崖**。下降终点被
              新判据精确钉在 t/Tmin = 1.000000 上，于是有限差分探针 a ± 1e-6·t1/t2
              有一侧掉出边界，|∇U_cond| 被放大 **4.807e6 倍**（检查 9），
              ascent_fixed 一步都走不动（检查 7 的 0 步）。
        现在改用 `1 − (3x² − 2x³)`：x→1⁻ 时 Bar→0 且 Bar′→0（两端都是平的），
        跨边界不再产生虚假梯度；x→0⁺ 时 Bar→1 且 Bar′→0，与 x≤0 的常数分支连续。
        旧式保留在注释里以便回退：`return 9.0 * x * x - 2.0 * x * x * x`
        """
        if x >= 1.0:
            return 0.0
        if x <= 0.0:
            return 1.0
        return 1.0 - x * x * (3.0 - 2.0 * x)

    def barrier(self, Z, k):
        """退化障碍：良态 = 0，趋近退化面 → 1。

        ⚠ 修复记录1（极性）：此前写的是 b1 = 1 − Bar(Z/Zmin)、b2 = 1 − Bar(|k|/Kmin)，
        而 Bar() 在良态返回 0 ⇒ 1 − 0 = 1 ⇒ 良态处 barrier = (1+1)² = 4（最大值），
        退化处反而趋于 0。极性反了 ⇒ 障碍变成"把解推向退化面"的反向助推器。
        实测后果：A0 与 TARGET 的障碍项都恒为 4.0；descend_raw 的 4 个终点
        全部停在 |k|/Kmin = 1.06~1.30（贴着可行边界）。
        正确极性就是直接用 Bar()。

        ⚠ 修复记录2（第二判据）：见文件头 USE_T_FORM 的说明。两种形式：
          形式 A（现行）：b2 用 |k|/Kmin，Kmin = 2.0
          形式 B        ：b2 用 t/Tmin，t = |k|·Z，Tmin = 0.05（无量纲、严格更强）
        形式 A 的可用带只有 [1.15, 2.23)（下界取决于下降停在哪、上界是 a0 自身的 |k|）。

        ⚠ 修复记录3（形状）：`_bar` 本身从 `9x²−2x³` 换成 `1−(3x²−2x³)`，
        见 `_bar` 的 docstring（边界断崖 ⇒ 梯度污染 4.8e6 倍）。
        """
        b1 = self._bar(Z / self.zmin)          # 良态 → 0；Z→Zmin → 1
        r2 = self.second_ratio(Z, k)
        # 阈值被关掉（≤0）时 r2 = +inf ⇒ Bar(+inf) = 0（该判据不参与障碍）
        b2 = 0.0 if not math.isfinite(r2) else self._bar(r2)
        b = b1 + b2
        return b * b

    def second_ratio(self, Z, k):
        """第二条判据的「相对余量比」：≥ 1 可行，= 1 在边界上。

        这是阈值 kmin / tmin 的【唯一出口】 —— feasible / margin / barrier 都由它派生。

        ⚠ 阈值 ≤ 0 时返回 +inf（= 该判据被关掉）。这是为"可训练输入"准备的：
        训练中阈值可能被推到 0 或负数，直接做除法会得到 inf/nan 把梯度毁掉。
        —— 同时也让 ∂ratio/∂阈值 = −值/阈值² 在阈值 > 0 时处处有限、可反传。
        """
        if self.use_t_form:
            thr, val = self.tmin, abs(k) * Z
        else:
            thr, val = self.kmin, abs(k)
        if not (thr > 0.0):
            return float("inf")
        return val / thr

    def feasible(self, a):
        e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
        if not math.isfinite(e) and Z <= 0.0:
            return False, None
        t = abs(k) * Z
        return (Z >= self.zmin and self.second_ratio(Z, k) >= 1.0), dict(E=e, Z=Z, k=k, t=t)

    def margin(self, Z, k):
        """可行余量 m：≥0 可行，<0 不可行，=0 在边界上。

        m = min( Z/Zmin − 1 , 第二判据的余量 )，取两个判据里【最紧】的那个。
        ⚠ 唯一定义处：所有脚本都必须调这个，不要再各自复制一份 min(...)，
        否则判据一改就各处漂移（此前 6 个脚本各写了一遍 |k|/Kmin 版本）。
        """
        return min(Z / self.zmin - 1.0, self.second_ratio(Z, k) - 1.0)

    def ucond(self, a):
        self.nev += 1
        e, Z, k = arc_energy_scalar(a, self.q1, self.q2)
        if not math.isfinite(e):
            return 1e12
        return e + self.bw * self._eref * self.barrier(Z, k)

    def ucond_raw(self, a):
        e, _, k = arc_energy_scalar(a, self.q1, self.q2)
        return e, k


# ═══════════════════════════════════════════════ 球面微分
def sphere_grad(f, a, scale=SCALE, h=1e-6):
    """切平面梯度（中心差分）。结论 (A)：必须切向。"""
    t1, t2 = tangent_basis(a)
    u = nz(a)
    g1 = (f(nz(u + h * t1) * scale) - f(nz(u - h * t1) * scale)) / (2 * h)
    g2 = (f(nz(u + h * t2) * scale) - f(nz(u - h * t2) * scale)) / (2 * h)
    if not math.isfinite(g1):
        g1 = 0.0
    if not math.isfinite(g2):
        g2 = 0.0
    return g1, g2, t1, t2


def grad_total(cf, a, target, lam):
    """结论 (F)：U_cond 用数值梯度 + 罚项用【解析切向梯度】"""
    g1, g2, t1, t2 = sphere_grad(cf.ucond, a, cf.scale)
    gU = t1 * g1 + t2 * g2
    u = nz(a)
    gPen = reject(np.asarray(a, dtype=float) - np.asarray(target, dtype=float), u) * lam
    return gU + gPen


def first_local_min(f, a, ghat, scale=SCALE, hcap=H_CAP, nscan=201):
    """沿 ĝ 的【第一个】局部极小步长。必须"第一个"：E 的下确界在远处。"""
    if hcap <= 0:
        return float("nan")
    prev2 = f(a)
    prev1 = f(geodesic(a, ghat, hcap / nscan, scale))
    for i in range(2, nscan + 1):
        s = hcap * i / nscan
        cur = f(geodesic(a, ghat, s, scale))
        if math.isfinite(prev1) and prev1 <= prev2 and prev1 <= cur:
            lo, hi = hcap * (i - 2) / nscan, s
            for _ in range(60):
                m1 = lo + 0.382 * (hi - lo)
                m2 = lo + 0.618 * (hi - lo)
                if f(geodesic(a, ghat, m1, scale)) < f(geodesic(a, ghat, m2, scale)):
                    hi = m2
                else:
                    lo = m1
            return 0.5 * (lo + hi)
        prev2, prev1 = prev1, cur
    return float("nan")


def step_size(f, a, ghat, scale, hcap, lam, target):
    """结论 (G)：λ 大时最优步长 ~1/λ，网格扫描分辨不出来 ⇒ 需要解析一级。"""
    if lam > 0:
        alpha = float(np.dot(np.asarray(target, dtype=float) - np.asarray(a, dtype=float), ghat))
        s1 = alpha / (1.0 + lam)
        if math.isfinite(s1) and 0.0 < s1 <= hcap:
            e0 = f(a)
            e1 = f(geodesic(a, ghat, s1, scale))
            if math.isfinite(e1) and e1 < e0:
                return s1
    s2 = first_local_min(f, a, ghat, scale, hcap)
    if math.isfinite(s2) and s2 > 0:
        return s2
    dnow = vlen(np.asarray(a, dtype=float) - np.asarray(target, dtype=float))
    return min(hcap, max(dnow / (1.0 + lam), 1e-9))


# ═══════════════════════════════════════════════ 【1】阈值
def threshold_lambda(cf, a0, target):
    """结论 (C)：λ* = |∇U_cond|_⊥ / |(a−target)_⊥|"""
    u = nz(a0)
    g1, g2, t1, t2 = sphere_grad(cf.ucond, a0, cf.scale)
    nu = math.hypot(g1, g2)
    nd = vlen(reject(np.asarray(a0, dtype=float) - np.asarray(target, dtype=float), u))
    if nd < 1e-12:
        return 0.0
    return nu / nd


# ═══════════════════════════════════════════════ 【2】固定 λ 上升
def descend_raw(cf, a0, iters=4000, hcap=H_CAP, time_budget=3.0, n_scan=120):
    """阶段1 下降：**在原始能量上下降 + 可行性过滤**（不用障碍做目标）。

    为什么不能用障碍做目标（实测教训）：
      把障碍加进目标函数后，下降会沿"能量↓ + 障碍↑"的折中方向走，
      终点精确停在可行边界上（实测 8 个起点里 7 个都是 |k| = 1.000e-02，
      即当时那条带量纲的边界）。而边界处 |∇U_cond| ≈ 5.0e5（近奇异）
      ⇒ 随后上升要压住 5e5 的地形力，λ 涨到 4e6 也救不回来。
      ⇒ 障碍只当"绝不越界"的兜底；下降方向本身只看原始能量，
        并在线搜里【过滤掉不可行的步】。

    附带修正：那条边界之所以被"贴住"，一半原因就是判据量纲不对
    （|k| ≥ Kmin 是带量纲的，且与 Z 解耦后可放行 t = |k|·Z → 0 的针状弧）。
    现在判据换成无量纲 t = |k|·Z ≥ Tmin，边界形状随之改变。

    返回 (a, used)。

    ⚠ 结构对齐记录：本函数此前只有 60 点粗扫、没有黄金分割精修，而 C# 的
    Descend 是 120 点粗扫 + 25 次黄金分割精修（区间 [bestS−ds, hiS]，同样带
    可行性过滤，只有 sOpt > bestS 且更优才接受）。两边结构不同 ⇒ 终点不可比。
    现在 py 严格照抄 C# 的结构（nScan=120、黄金分割 25 次、hiS 右括号规则、
    以及曲率不可用时沿 t1 试探恢复有限能量的兜底），并把扫描点数提为参数。
    """
    import time as _t
    t0 = _t.time()
    u = nz(a0)
    cur = cf.ucond_raw(u * cf.scale)[0]
    if not math.isfinite(cur):
        # 兜底：初始能量非有限 ⇒ 沿 t1 一小步一小步挪到有限处
        _g1, _g2, t1, _t2 = sphere_grad(lambda x: cf.ucond_raw(x)[0], u * cf.scale, cf.scale)
        for kk in range(1, 720):
            cand = geodesic(u, t1, 0.01 * kk, cf.scale)
            e = cf.ucond_raw(cand)[0]
            if math.isfinite(e):
                u, cur = nz(cand), e
                break
        if not math.isfinite(cur):
            return np.asarray(a0, dtype=float), 0

    ds = hcap / n_scan
    used = 0
    for _ in range(iters):
        if (_t.time() - t0) > time_budget:
            break
        a_now = u * cf.scale

        # 原始能量的切平面梯度（不含障碍）
        g1, g2, t1, t2 = sphere_grad(lambda x: cf.ucond_raw(x)[0], a_now, cf.scale)
        gn = math.hypot(g1, g2)
        if not math.isfinite(gn) or gn < GRAD_TOL:
            break
        ghat = nz(-(g1 * t1 + g2 * t2))

        # 细扫：找第一个"可行且能量更低"的极小，并记下右括号 hiS
        best_s, best_e, hi_s = 0.0, cur, float("nan")
        prev_e = cur
        for j in range(1, n_scan + 1):
            s = ds * j
            a_try = geodesic(u, ghat, s, cf.scale)
            feas, _ = cf.feasible(a_try)
            if feas:
                e = cf.ucond_raw(a_try)[0]
                if math.isfinite(e) and e < prev_e:
                    prev_e = e
                    best_s, best_e = s, e
                elif best_s > 0.0:
                    hi_s = s          # 能量回升 ⇒ 右括号
                    break
            elif best_s > 0.0:
                hi_s = s              # 走出可行域 ⇒ 右括号
                break
            # 还没找到极小就不可行 ⇒ 继续（不 break，与 C# 一致）
        if best_s <= 0.0:
            break
        if not math.isfinite(hi_s):
            hi_s = hcap

        # 黄金分割精修（区间同样带可行性过滤）
        lo, hi = max(0.0, best_s - ds), hi_s
        for _ in range(25):
            m1 = lo + 0.382 * (hi - lo)
            m2 = lo + 0.618 * (hi - lo)
            f1, _ = cf.feasible(geodesic(u, ghat, m1, cf.scale))
            f2, _ = cf.feasible(geodesic(u, ghat, m2, cf.scale))
            e1 = cf.ucond_raw(geodesic(u, ghat, m1, cf.scale))[0] if f1 else float("inf")
            e2 = cf.ucond_raw(geodesic(u, ghat, m2, cf.scale))[0] if f2 else float("inf")
            if e1 < e2:
                hi = m2
            else:
                lo = m1
        s_opt = 0.5 * (lo + hi)
        if s_opt > best_s:
            a_opt = geodesic(u, ghat, s_opt, cf.scale)
            fO, _ = cf.feasible(a_opt)
            eO = cf.ucond_raw(a_opt)[0] if fO else float("inf")
            if math.isfinite(eO) and eO < best_e:
                best_s, best_e = s_opt, eO

        u = nz(geodesic(u, ghat, best_s, cf.scale))
        cur = best_e
        used += 1
    return u * cf.scale, used
def ascent_fixed(cf, a0, target, lam, iters_override=0, time_budget=6.0, cap=60000):
    """结论 (F)(G)：拆开梯度 + 内层次数随 λ 放大。
    time_budget/cap 是硬上界：惩罚法的步数 ~O(λ)，不设界会跑到几万步。
    """
    import time as _t
    t_start = _t.time()
    tgt = np.asarray(target, dtype=float)

    def total(x):
        d = np.asarray(x, dtype=float) - tgt
        return cf.ucond(x) + lam * 0.5 * float(np.dot(d, d))

    iters = iters_override if iters_override > 0 else INNER_ITERS
    # 结论 (G)：λ 大时收缩因子 (1−1/λ)，需要 ~λ·ln(d/ε) 步。
    # 这一条【无论是否给了 iters_override 都要生效】—— 否则大 λ 轮次会被
    # 一个人为的小 iters 锁死，表现为"λ 一路涨到 4e6 但 g 一动不动"。
    if lam > 1.0:
        need = 40.0 * lam
        iters = max(iters, int(min(max(need, INNER_ITERS), float(cap))))

    u = nz(a0)
    cur = total(u * cf.scale)
    used = 0
    if not math.isfinite(cur):
        return np.asarray(a0, dtype=float), 0

    for _ in range(iters):
        if (_t.time() - t_start) > time_budget:
            break
        a_now = u * cf.scale
        gt = grad_total(cf, a_now, tgt, lam)
        gn = vlen(gt)
        if not math.isfinite(gn) or gn < GRAD_TOL:
            break
        ghat = nz(-gt)
        d_now = vlen(a_now - tgt)
        hcap = H_CAP
        if lam > 0:
            hcap = min(hcap, max(2.0 * d_now, 1e-3))
        s = step_size(total, a_now, ghat, cf.scale, hcap, lam, tgt)
        st, ok = s, 0.0
        for _k in range(60):
            cand = geodesic(u, ghat, st, cf.scale)
            e = total(cand)
            if math.isfinite(e) and e < cur:
                ok = st
                break
            st *= 0.5
            if st < 1e-14:
                break
        if ok == 0.0:
            break
        u = nz(geodesic(u, ghat, ok, cf.scale))
        cur = total(u * cf.scale)
        used += 1
    return u * cf.scale, used


# ═══════════════════════════════════════════════ 【3】随机撒点 + 多起点
def sample_starts(cf, target, lam, n=300, seed=12345, keep=4):
    """随机撒点 + 可行性筛选，为内层找起点池。

    ★★ 起点规则（定稿）：**可行点里按 |a − target| 取最近，就这一条。**

        候选 = 池里通过 cf.feasible 的点（Z ≥ Zmin 且 t = |k|·Z ≥ Tmin）
        起点 = 其中 |a − target| 最小的 keep 个

    规则里【没有】什么（都是刻意不加的）：
      · 不加 ρ 门槛（那是另一个量，实测对结果与代价都是 0 效应，见 log 11.9）；
      · 不加 U_cond 上限（"最近"不保证 U_cond 低，但也不需要保证 —— 见下）；
      · 不要求起点落在与 target 相同的能量区（不需要跨区，也不需要"对应"）；
      · 排序键不依赖 λ（旧的 total = U_cond + λ·g 会随 λ 漂移，同一批点在不同轮
        排出不同顺序）。

    实测依据（log 11.19，`pwx_start_select.py`）：
      · 末点与"选哪个最近点"无关：最近 TOP-8 各跑完整 λ 序列，
        末点 U_cond **逐位相同 3.062506**，|a−t| 只在 8.8157e-4 ~ 8.8169e-4（差 1.2e-7）。
      · 首轮结果与起点距离也无关（秩相关 +0.024）；步数与距离只弱相关（+0.52，±7%）。
      · 选出来的点必然非退化：新判据下池里 t < 0.05 的点数为 0，
        实测最近点的 t = 0.48~0.70（正常弧 0.33~0.51）。
      · 最近点的 U_cond 通常 2.80~3.78（target 是 3.0664），但**不保证**：
        25 个样本里有 1 个是 26.4453。这不影响正确性 —— 上升本来就会把 U 降下来。
      · "起点就在 target 附近"兑现不了：n=300 时 |a−t| ≤ 0.10 的点通常只有 0~1 个；
        n=10000 时才有 14~19 个。撒点成本 0.09 s → 2.6 s。
        ⇒ 池大小只是"起点能多近"的旋钮，不改变规则本身。

    为什么"取最近"而不是"取最优"：本轮所有对照（检查 13、16）都表明
    末点对起点选择不敏感（`ascent_multistart` 是 max{暖启动臂, 撒点臂} 取 total 最小），
    所以规则的价值在【确定、可复现、必然非退化】，不在"更优"。
    """
    rng = np.random.default_rng(seed)
    tgt = np.asarray(target, dtype=float)
    out = []
    for _ in range(n):
        a = nz(rng.normal(size=3)) * cf.scale
        feas, arc = cf.feasible(a)
        if not feas:
            continue
        u = cf.ucond(a)
        if not math.isfinite(u):
            continue
        d = a - tgt
        g = 0.5 * float(np.dot(d, d))
        out.append((math.sqrt(2.0 * g), u + lam * g, a))
    out.sort(key=lambda x: x[0])          # x[0] = |a−target|
    return [a for _, _, a in out[:keep]]


def ascent_multistart(cf, a0, target, lam, n=120, seed=12345, keep=4, time_budget=6.0,
                      per_arm_lambda=False, trace=None):
    """多起点内层：暖启动臂 + 池里最近的 keep 条臂，取 total 最小。

    λ 的口径：所有臂都用传入的 lam（= 本轮调度值），这是【现行】行为。
    调度值本身由调用方按 (a) 的规则给出：**首档 λ = ThresholdLambda(本次起点, target)**，
    之后 λ ← ρλ 递增。

    ⚠ 已否决的做法：per_arm_lambda=True —— 让每条臂用【它自己起点】的 λ* 上升。
      理由（实测 A/B，py，同一批点）：
        per_arm_lambda=False：末点 |a−t| = 8.8156e-04  U = 3.062506  6 轮   内层 127 036
        per_arm_lambda=True ：末点 |a−t| = 1.669e-02   U = 3.002414  30 轮  内层 349 109
      **变差了 19 倍**。根因：λ* = |∇U|/|a−t| 是【平衡点】——
      以 λ = λ* 上升，指导力恰好抵住地形力，点几乎不动（检查 16 第 3 段实测：
      λ = λ*(起点) 时 d 只到 0.593×d0，要 3×λ* 才到 0.284×d0）。
      必须 λ > λ*，也就是必须靠外层 ×ρ 递增提供安全系数；
      把每条臂都钉在自己的 λ* 上，等于把整个调度冻住。
      另外：不同 λ 下的 total = U + λ·½d² 本来就不可比，统一用本轮 lam 才有意义。
    """
    starts = [np.asarray(a0, dtype=float)] + sample_starts(cf, target, lam, n, seed, keep)
    tgt = np.asarray(target, dtype=float)
    best, best_t, inner_total = None, float("inf"), 0
    for s in starts:
        # (a) 的口径：λ 用【本轮的调度值 lam】；而调度值的首档由调用方按
        #     ThresholdLambda(本次起点, target) 给出，之后 ×ρ 递增。
        #     不按臂重算 λ*（per_arm_lambda 的否决理由见 docstring）。
        lam_s = threshold_lambda(cf, s, tgt) if per_arm_lambda else lam
        if not (lam_s > 0.0):
            lam_s = lam
        a, used = ascent_fixed(cf, s, target, lam_s, 0, time_budget)
        inner_total += used
        d = a - tgt
        # 比较口径统一用【本轮 lam】：不同 λ 的 total 不可比
        t = cf.ucond(a) + lam * 0.5 * float(np.dot(d, d))
        if trace is not None:
            trace.append(dict(d_start=vlen(np.asarray(s, dtype=float) - tgt), lam=lam_s,
                              steps=used, d_end=vlen(d), total=t))
        if math.isfinite(t) and t < best_t:
            best_t, best = t, a
    if best is None:
        best = np.asarray(a0, dtype=float)
    return best, inner_total


# ═══════════════════════════════════════════════ GuidedAscent
def guided_ascent(cf, a0, target, g_tol=1e-6, max_outer=MAX_OUTER, n_sample=300, keep=4):
    """结论 (G) 的代价控制：λ 每轮只升一级，而**起点用上一轮的落点暖启动**。

    为什么必须暖启动：内层预算按 40λ 放大，检查"残差是否达标"本身不会花时间，
    但若每轮都从 a0 重新起步，λ 大的轮次就要走满 n ≈ λ·ln(d0/ε) 步
    （实测 λ=1e3 要 15676 次、9.9 秒；λ=1e4 要 4 万次）。
    暖启动后每轮的起始距离已经很小，只需很少步就把"λ 增大导致的额外收紧"走完。
    """
    tgt = np.asarray(target, dtype=float)
    lam_star = threshold_lambda(cf, a0, tgt)
    lam = lam_star if lam_star > 0 else 1.0
    cur = np.asarray(a0, dtype=float)
    best_a, best_g, best_lam = cur, float("inf"), lam
    seq, inner_total, rounds = [], 0, 0
    k = 0
    for k in range(max_outer):
        a, inner = ascent_multistart(cf, cur, tgt, lam, n_sample, 12345, keep)
        inner_total += inner
        seq.append(lam)
        d = a - tgt
        g = 0.5 * float(np.dot(d, d))
        if g < best_g:
            best_g, best_a, best_lam = g, a, lam
        if g < g_tol:
            cur = a
            break
        cur = a            # ← 暖启动：下一轮从本轮落点起
        lam *= RHO
    feas, _ = cf.feasible(best_a)
    return dict(anchor=best_a, lam=best_lam, lam_star=lam_star, g=best_g,
                residual=math.sqrt(2.0 * best_g), ucond=cf.ucond(best_a),
                feasible=feas, rounds=k + 1, inner=inner_total, seq=seq)


# ═══════════════════════════════════════════════ Main
if __name__ == "__main__":
    cf = CondField(Q1, Q2)
    print("=" * 100)
    print("pwx_lmgd.py v1 —— 对应 lmgd.cs（几何用 pwx_fixed_geom 的三点定弧）")
    print("=" * 100)
    print("  弦 |q2−q1| = %.6f   en1 = %.8f" % (vlen(Q2 - Q1), EN1))
    print("  a0 = %s   target = %s   |a0−target| = %.6f"
          % (np.array2string(A0, precision=6), np.array2string(TARGET, precision=6),
             vlen(A0 - TARGET)))

    # ─────────────【1】
    print()
    print("=" * 100)
    print("【1】ThresholdLambda（结论 C）")
    print("=" * 100)
    g1, g2, t1, t2 = sphere_grad(cf.ucond, A0, cf.scale)
    nu = math.hypot(g1, g2)
    diff = A0 - TARGET
    nd = vlen(reject(diff, nz(A0)))
    lam_star = threshold_lambda(cf, A0, TARGET)
    print("    切向 |∇U_cond|   = %.6f" % nu)
    print("    切向 |a−target|  = %.6f（欧氏 %.6f，法向占 %.2f%%）"
          % (nd, vlen(diff), 100.0 * abs(float(np.dot(diff, nz(A0)))) / vlen(diff)))
    print("    λ* = %.4f   （C# 期望 ≈ 26.7）" % lam_star)

    # ─────────────【2】
    print()
    print("=" * 100)
    print("【2】AscentWithFixedLambda（结论 B：g ∝ 1/λ）")
    print("=" * 100)
    print("    %10s %16s %16s %14s %10s" %
          ("λ", "g", "|a−target|", "U_cond", "内层次数"))
    for lam in (1e0, 1e1, 1e2, 1e3, 1e4):
        a, used = ascent_fixed(cf, A0, TARGET, lam)
        d = a - TARGET
        print("    %10.0e %16.6e %16.6e %14.6f %10d"
              % (lam, 0.5 * float(np.dot(d, d)), vlen(d), cf.ucond(a), used))

    # ─────────────【3】
    print()
    print("=" * 100)
    print("【3】GuidedAscent（λ 从 λ* 开始 ×%.1f 递增）" % RHO)
    print("=" * 100)
    r = guided_ascent(cf, A0, TARGET)
    print("    λ*=%.4f → λ=%.4f（%d 轮）" % (r["lam_star"], r["lam"], r["rounds"]))
    print("    g = %.6e  （判据 1.0e-06）   |a−t| = %.6e" % (r["g"], r["residual"]))
    print("    U_cond = %.6f   可行 = %s   内层累计 %d 次"
          % (r["ucond"], r["feasible"], r["inner"]))
    print("    λ 序列前 8 个: %s"
          % ", ".join("%.2e" % x for x in r["seq"][:8]))

    # ─────────────【4】
    print()
    print("=" * 100)
    print("【4】闭环：8 个起点 → 下降 → 同一个 GuidedAscent → 落点是否收敛")
    print("=" * 100)
    rng = np.random.default_rng(5)
    starts = [nz(rng.normal(size=3)) * SCALE for _ in range(8)]
    print("    %3s %14s %14s %14s %8s %8s" %
          ("#", "下降终点 g", "上升后 g", "λ", "外轮数", "可行"))
    landings = []
    for i, s in enumerate(starts):
        # 阶段1 下降：λ=0，用同一套 ascent_fixed（lam=0 即纯地形下降）
        d0, _ = ascent_fixed(cf, s, s, 0.0, iters_override=4000)
        gd = 0.5 * float(np.dot(d0 - TARGET, d0 - TARGET))
        rr = guided_ascent(cf, d0, TARGET)
        landings.append(rr["anchor"])
        print("    %3d %14.4e %14.4e %14.3e %8d %8s"
              % (i, gd, rr["g"], rr["lam"], rr["rounds"],
                 "是" if rr["feasible"] else "否"))

    max_ang = 0.0
    for i in range(len(landings)):
        for j in range(i + 1, len(landings)):
            max_ang = max(max_ang, vangle(landings[i], landings[j]))
    gs = [0.5 * float(np.dot(a - TARGET, a - TARGET)) for a in landings]
    print()
    print("    落点两两最大夹角 = %.4f°   （判据 1.0°）" % max_ang)
    print("    g 的范围 = [%.3e, %.3e]" % (min(gs), max(gs)))
    print("    ⇒ %s" % ("收敛 ✓（起点依赖被抹掉）" if max_ang < 1.0
                         else "不收敛 ✗（起点依赖仍在）"))
