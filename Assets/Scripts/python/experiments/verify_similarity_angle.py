# -*- coding: utf-8 -*-
"""检验"v_ = q*(y*p) 保证了相对位置不变，所以 phi 只是单圆锥展开，需要 t 作为角度修正"。

数学（三行，与数据无关）：
    q 把 v3 映到 u2，q 正交；v_ = q*(y*p)，y > 0
    v_ - (v_·u2)u2 = y * q * (p - (p·v3)v3)
    => atan2 的分子分母同时被 y 缩放、被 q 旋转 => 方位角【完全相同】
所以 v_=q*(y*p) 是相似变换（旋转 + 缩放）：它改变的是【到顶点的距离】(|v_| = y|p|)，
不改变任何角度。方位角没有需要修正的东西。

本脚本在真实 200 点上验证这一点，并顺带量出：点到底动了多远、锥性是否成立。
"""
import math
import numpy as np
from verify_label_channel import th2, rot_between, load_points, ALPHA, THETA2

RP = 1.326751


def main():
    P = load_points()
    h = RP * math.cos(ALPHA)
    H = math.pi * RP * math.sin(ALPHA)
    c1, c2v = th2(THETA2, H)
    v3 = c1 - c2v
    v3 /= np.linalg.norm(v3)
    ax1 = np.cross(v3, [0.0, 1.0, 0.0]); ax1 /= np.linalg.norm(ax1)
    ax2 = np.cross(v3, ax1); ax2 /= np.linalg.norm(ax2)

    d_az, moved, ratio, coneang, mag, yy = [], [], [], [], [], []
    for p in P:
        v1, v2 = th2(THETA2, p[1])
        h1 = float(np.linalg.norm(v1 - v2))
        y = h1 / h
        u2 = (v1 - v2) / h1
        q = rot_between(v3, u2)
        v_l = q @ (np.asarray(p) * y)

        prp_p = p - float(np.dot(p, v3)) * v3
        az_p = math.atan2(float(np.dot(prp_p, ax2)), float(np.dot(prp_p, ax1)))

        prp_v = v_l - float(np.dot(v_l, u2)) * u2
        qax1, qax2 = q @ ax1, q @ ax2
        az_v = math.atan2(float(np.dot(prp_v, qax2)), float(np.dot(prp_v, qax1)))

        d_az.append(abs((az_v - az_p + math.pi) % (2 * math.pi) - math.pi))
        moved.append(float(np.linalg.norm(v_l - p)) / float(np.linalg.norm(p)))
        ratio.append(float(np.linalg.norm(v_l)) / float(np.linalg.norm(p)))
        coneang.append(math.degrees(math.acos(
            max(-1.0, min(1.0, float(np.dot(p, v3)) / float(np.linalg.norm(p)))))))
        mag.append(float(np.linalg.norm(p)))
        yy.append(y)

    d_az = np.array(d_az); moved = np.array(moved)
    ratio = np.array(ratio); coneang = np.array(coneang); mag = np.array(mag); yy = np.array(yy)

    print("--- 1) 相似变换下方位角是否不变（200 点）---")
    print("max |az(v_ 关于 u2) - az(p 关于 v3)| = %.3e rad = %.3e°" %
          (d_az.max(), math.degrees(d_az.max())))
    print("=> 角度完全不变（差异是浮点级）")

    print("\n--- 2) 点在 R^3 里到底动了多远（你说的位置变动）---")
    print("|v_ - p| / |p|: 中位 %.4f，5%% %.4f，95%% %.4f" %
          (np.median(moved), np.percentile(moved, 5), np.percentile(moved, 95)))
    print("|v_| / |p| = y: 中位 %.4f，范围 [%.4f, %.4f]（跨 %.1f 倍）" %
          (np.median(ratio), ratio.min(), ratio.max(), ratio.max() / ratio.min()))
    print("=> 移动 = 旋转 + 径向缩放；方位角在相似变换下不变，被改变的是【径向】")

    print("\n--- 3) 数据到底在不在锥面上（这才是缺的那一环）---")
    print("p 与 v3 的夹角: 中位 %.4f°，5%% %.4f°，95%% %.4f°（在锥面上应为常数）" %
          (np.median(coneang), np.percentile(coneang, 5), np.percentile(coneang, 95)))
    print("夹角跨度 %.4f°  =>  %s" %
          (coneang.max() - coneang.min(),
           "不是单锥（方位角本身是对的，但\"锥面\"这个前提不成立）"
           if coneang.max() - coneang.min() > 1.0 else "近似在锥面上"))
    print("|p| 范围 [%.4f, %.4f]（%.2f 个数量级）" %
          (mag.min(), mag.max(), math.log10(mag.max() / mag.min())))
    print("y = h1/h 范围 [%.4f, %.4f] => 逐点径向放大率跨 %.1f 倍" %
          (yy.min(), yy.max(), yy.max() / yy.min()))


if __name__ == "__main__":
    main()
