"""
coupling.py — 两族误差（相位 / 振幅）的统一响应模型与跨轴耦合
==============================================================

为什么需要这个模块
------------------
既有各误差轴（``opd_error``、``pointing_error``、``surface_error``）各自给出容限，
跨轴只检验过「相位×串扰」「相位×振幅」两组（``analysis/joint_perturbation.py``）。
本模块把所有轴写进**同一个状态向量**，使耦合可以按「源头 / 响应 / 时间」三层
逐项计算，而不是各轴独立合成。

统一表示
--------
单模滤波后每条臂只剩一个复标量（tolerance_norm 的 eq:ck）::

    e_k = A_k · exp(i φ_k),   A_k = 1 + δa_k,   φ_k = 2π δ_k / λ          (C0)

故误差只有两族：相位 δ_k（piston，OPD 单位 m）与振幅 δa_k（相对）。两族都按与
``opd_error.PISTON_MODES`` 相同的正交基展开（臂序 v0(L,qL) v1(L,−qL) v2(−L,−qL)
v3(−L,qL)，消零对 (0,3)/(1,2)）::

    e_common = ½(1,1,1,1)   e_alpha = ½(1,1,−1,−1)
    e_beta   = ½(1,−1,−1,1) e_twist = ½(1,−1,1,−1)

记相位模式系数 p_m = (2π/λ)·(e_m·δ) [rad]、振幅模式系数 a_m = e_m·δa。

(C1) 轴上二阶闭式（点源）
-------------------------
内核合束 w₃ = ½[(v0−v3)+i(v1−v2)]、w₄ = ½[(v0−v3)−i(v1−v2)]，T = |w|²/4。
对 (C0) 一阶展开 v_k ≈ 1 + δa_k + iφ_k 后得（推导见 ``onaxis_quadratic`` 文档）::

    T₃ ≈ ⅛ (a_α² + a_τ² + p_α² + p_τ²) + ¼ (a_α p_τ − p_α a_τ)
    T₄ ≈ ⅛ (a_α² + a_τ² + p_α² + p_τ²) − ¼ (a_α p_τ − p_α a_τ)
    chop ≡ T₃ − T₄ ≈ ½ (a_α p_τ − p_α a_τ)                                (C1)

（下标 α=alpha、τ=twist；chop 符号约定同 ``opd_error``，即 T₃−T₄。）三条直接推论：

  (i)  **两族同一选择律**：common 与 beta 模式无论相位还是振幅都不进轴上二阶泄露；
       只有 alpha、twist 进入，且相位与振幅等权（⇒ ε_tol = (2π/λ)σ_tol，
       与既有 0.20% ↔ 1.28 nm 自洽）。
  (ii) **交叉项只连接 alpha 与 twist 的「异族异模」**：a_α·p_τ 与 p_α·a_τ。
       同模异族（a_α·p_α、a_τ·p_τ）严格无交叉——这就是 tolerance_norm 中
       「交叉矩阵对角元为零、非对角元满强度」在模式语言下的表述。
  (iii)**交叉项在斩波通道是二阶、在纯相位下斩波却是三阶**：点源 chop 的最低阶
       是振幅–相位乘积，与 LIFE-II 附录 A「斩波后幸存 δa·δφ」一致。
       视线偏置只给 p_α（∝α₀），故它与 twist 振幅失配 a_τ 相乘直接进入斩波。

(C2) 恒星盘（分辨源）
---------------------
对任意亮度分布 m_p，Σ_p m_p T(p) = e†He/4（``hermitian_forms``，见
``analysis/piston_error_study.py``），对任意复 e 精确成立，故两族与恒星盘几何
泄露的耦合可直接由 e 的二阶展开读出（``disk_derivatives``）。

数值保障：``tests/test_coupling.py`` 把 (C1)、(C2) 与 ``perturbed_transmission``
逐点锁死到 1e-12（精确式）/ 三阶余项（二阶式）。
"""

from __future__ import annotations

import numpy as np

from .transmission import perturbed_transmission  # noqa: F401  (供测试与调用方)

__all__ = [
    "MODE_NAMES", "MODES", "A3", "A4",
    "collector_xy", "arm_vector", "onaxis_exact", "mode_coeffs",
    "phase_mode_coeffs", "onaxis_quadratic", "geo_basis", "hermitian_forms",
    "disk_response", "disk_derivatives", "state_to_arms", "numeric_hessian",
    "lever_arm_pistons", "tilted_coupling",
]

MODE_NAMES = ("common", "alpha", "beta", "twist")
MODES = np.array([
    [1, 1, 1, 1],
    [1, 1, -1, -1],
    [1, -1, -1, 1],
    [1, -1, 1, -1],
], dtype=float) / 2.0                                  # 行 = 单位模式向量

A3 = 0.5 * np.array([1.0, 1j, -1j, -1.0])           # w₃ = A3·v
A4 = 0.5 * np.array([1.0, -1j, 1j, -1.0])           # w₄ = A4·v


def collector_xy(L, q):
    """采集器坐标，与内核 :223-224 / transmission.py 逐字一致。"""
    return (np.array([L, L, -L, -L], float),
            np.array([q * L, -q * L, -q * L, q * L], float))


# ---------------------------------------------------------------------------
# 统一状态 -> 逐臂复标量
# ---------------------------------------------------------------------------
def arm_vector(wl, pistons=None, amps=None):
    """(C0)：e_k = A_k exp(2πi δ_k/λ)。pistons [m]、amps（理想 1）可广播到 (...,4)。"""
    d = np.zeros(4) if pistons is None else np.asarray(pistons, float)
    a = np.ones(4) if amps is None else np.asarray(amps, float)
    return a * np.exp(2j * np.pi * d / wl)


def onaxis_exact(e):
    """点源轴上的精确 (T₃, T₄, chop=T₃−T₄)；e 末轴为臂。"""
    e = np.asarray(e)
    t3 = np.abs(e @ A3) ** 2 / 4.0
    t4 = np.abs(e @ A4) ** 2 / 4.0
    return t3, t4, t3 - t4


def mode_coeffs(vec):
    """(...,4) 逐臂量 -> (...,4) 模式系数（common, alpha, beta, twist），单位同输入。"""
    return np.asarray(vec, float) @ MODES.T


def phase_mode_coeffs(pistons, wl):
    """piston [m] -> 相位模式系数 p_m [rad]。"""
    return 2.0 * np.pi * mode_coeffs(pistons) / wl


def onaxis_quadratic(p, a):
    """(C1) 轴上二阶闭式。p、a：(...,4) 相位 [rad] / 振幅模式系数。

    推导：单位基下 δa = Σ a_m e_m，于是 δa0−δa3 = a_α+a_τ、δa1−δa2 = a_α−a_τ，
    φ 同理；v ≈ 1+δa+iφ 代入 w₃ = ½[(v0−v3)+i(v1−v2)] 得
    w₃ ≈ ½[(a_α+a_τ) − (p_α−p_τ)] + ½ i[(p_α+p_τ) + (a_α−a_τ)]，
    |w₃|² = ½(a_α²+a_τ²+p_α²+p_τ²) + (a_α p_τ − p_α a_τ)，再除 4。w₄ 中 i→−i。
    """
    p = np.asarray(p, float)
    a = np.asarray(a, float)
    pa, pt = p[..., 1], p[..., 3]
    aa, at = a[..., 1], a[..., 3]
    sq = (aa ** 2 + at ** 2 + pa ** 2 + pt ** 2) / 8.0
    x = (aa * pt - pa * at) / 4.0
    return sq + x, sq - x, 2.0 * x


# ---------------------------------------------------------------------------
# 恒星盘（分辨源）
# ---------------------------------------------------------------------------
def geo_basis(alpha, beta, wl, L, q):
    """G_k(α,β) = exp[2πi(x_k α + y_k β)/λ]，末轴为臂。"""
    xk, yk = collector_xy(L, q)
    ph = 2 * np.pi * (np.multiply.outer(alpha, xk) + np.multiply.outer(beta, yk)) / wl
    return np.exp(1j * ph)


def hermitian_forms(G, weight):
    """Σ_p m_p T(p) = e†He/4 的 H₃、H₄。G:(P,4)，weight:(P,)。"""
    B3, B4 = G * A3, G * A4
    H3 = np.einsum("p,pj,pk->jk", weight, B3.conj(), B3)
    H4 = np.einsum("p,pj,pk->jk", weight, B4.conj(), B4)
    return H3, H4


def disk_response(e, H3, H4):
    """(C2)：恒星盘加权的 (S₃, S₄, chop=S₃−S₄)。e:(...,4)。"""
    e = np.asarray(e)
    s3 = np.einsum("...j,jk,...k->...", e.conj(), H3, e).real / 4.0
    s4 = np.einsum("...j,jk,...k->...", e.conj(), H4, e).real / 4.0
    return s3, s4, s3 - s4


def state_to_arms(z, wl):
    """8 维模式状态 z = [p_common..p_twist (rad), a_common..a_twist] -> e (4,)。"""
    z = np.asarray(z, float)
    phi = z[:4] @ MODES
    da = z[4:8] @ MODES
    return (1.0 + da) * np.exp(1j * phi)


def numeric_hessian(f, x0, h):
    """四点中心差分 Hessian（与 joint_perturbation 同法，免 MC 噪声）。h 可为逐维步长。"""
    x0 = np.asarray(x0, float)
    n = x0.size
    h = np.broadcast_to(np.asarray(h, float), (n,))
    Hm = np.empty((n, n))
    f0 = f(x0)
    for i in range(n):
        ei = np.zeros(n); ei[i] = h[i]
        Hm[i, i] = (f(x0 + ei) - 2 * f0 + f(x0 - ei)) / h[i] ** 2
        for j in range(i + 1, n):
            ej = np.zeros(n); ej[j] = h[j]
            v = (f(x0 + ei + ej) - f(x0 + ei - ej) - f(x0 - ei + ej) + f(x0 - ei - ej)) / (4 * h[i] * h[j])
            Hm[i, j] = Hm[j, i] = v
    return Hm


def disk_derivatives(H3, H4, h=1e-4):
    """恒星盘响应对 8 维模式状态的梯度与 Hessian（在 z=0 处）。

    返回 dict(grad3, grad4, gradc, hess3, hess4, hessc)；chop = S₃ − S₄。
    """
    def f3(z): return disk_response(state_to_arms(z, 1.0), H3, H4)[0]
    def f4(z): return disk_response(state_to_arms(z, 1.0), H3, H4)[1]
    z0 = np.zeros(8)
    out = {}
    for key, f in (("3", f3), ("4", f4)):
        g = np.empty(8)
        for i in range(8):
            ei = np.zeros(8); ei[i] = h
            g[i] = (f(z0 + ei) - f(z0 - ei)) / (2 * h)
        out["grad" + key] = g
        out["hess" + key] = numeric_hessian(f, z0, h)
    out["gradc"] = out["grad3"] - out["grad4"]
    out["hessc"] = out["hess3"] - out["hess4"]
    return out


# ---------------------------------------------------------------------------
# 物理源 -> 两族（第二步用到的公共件）
# ---------------------------------------------------------------------------
def lever_arm_pistons(theta_xy, lever_xy):
    """杠杆臂型 piston：δ_k = θ_k · ℓ_k [m]。

    θ_k 为第 k 臂光束的二维倾角 [rad]，ℓ_k 为二维杠杆臂 [m]。三种物理来源同形：
      * 指向镜转轴偏心 d：光束偏转 θ 时 OPD = d·θ（镜面转角 θ/2，反射加倍）；
      * 单模光纤/模场偏心：arg c = (2π/λ) θ·r̄_W，ℓ = r̄_W（模态权重质心）；
      * 阵列视线偏置：θ_k ≡ (α₀,β₀)，ℓ_k = (x_k, y_k) —— 退化为 (P1)。
    """
    th = np.asarray(theta_xy, float)
    lv = np.asarray(lever_xy, float)
    return np.sum(th * lv, axis=-1)


def tilted_coupling(theta_xy, wl, D, W, xg, yg):
    """倾斜波前与模态权重的精确重叠积分 c = Σ W exp[i 2π θ·r / λ]。

    W：归一化模态权重（ΣW=1），xg/yg：与 W 同形的瞳面坐标 [m]（孔径半径 D/2）。
    返回复数 c；W 圆对称时 c 为实数（P4），偏心时 arg c ≈ 2π θ·r̄_W/λ。
    """
    tx, ty = float(theta_xy[0]), float(theta_xy[1])
    ph = 2 * np.pi * (tx * xg + ty * yg) / wl
    return complex(np.sum(W * np.exp(1j * ph)))
