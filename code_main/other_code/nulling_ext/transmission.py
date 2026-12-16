"""
transmission.py — 全误差轴 X-array 透射模型(扩展层)
=====================================================

内核 ``nulling_main_indep.py:221-235`` 的 ``get_perturbed_transmission`` 把每个
采集器的场写成 ``np.exp(1j*phase)`` —— 振幅硬编码为 1、每个采集器只有一个相位,
因此物理上**只能表达 piston 一个误差轴**。

内核只读。本模块提供一个逐点等价、但误差轴完备的替代实现:

  误差轴          参数        文献依据
  --------------  ----------  --------------------------------------------------
  piston / OPD    pistons     LIFE-II Table A.1 (p17) 的 Phase δφ
  振幅失配        amps        LIFE-II Table A.1 (p17) 的 Amplitude δA  [修复 B.1]
  相干串扰(幅度)  eps_x       Matter+2013 Eq.(6) (p2) 的 ε'_k
  相干串扰(相位)  dphi_x      Matter+2013 §3.2 (p4) 的 Δφ_k = φ_k − φ'_k
  合束器矩阵偏差  U           Laugier+2022 §3.2 (p2) "combiner imperfections"

正确性保证
----------
``tests/test_transmission.py`` 逐点比对本实现(退化参数)与内核输出,并校验四条
解析极限:

  1. 零扰动轴上 -> 完美零化
  2. 零扰动     -> sin²u·cos²(w∓π/4)                    [LIFE-II Eq.8, p3]
  3. Δφ = π     -> 整图 ×(ε−ε')²                        [Matter Eq.16, p4]
  4. Δφ = 0     -> 整图 ×(ε+ε')² = 1,完全无影响        [Matter §3.2, p4]

串扰的关键物理(务必理解后再定容忍度)
--------------------------------------
串扰**不增加噪声,而是等比压低整张透射图**。Matter §3.2 (p4-5, Fig.4):

    "the flux coming from the on-axis stellar source is thus **better rejected**,
     which implies less stellar leakage, while the flux of the off-axis source
     is **less transmitted**."

即:串扰会让**零深看起来更好**,但行星信号被同比例砍掉。因此
**只盯零深的判据会得出"串扰有益"的错误结论,必须用 SNR 判据**
(见 ``noise_budget.full_budget`` 与 Matter Eq.24/25, p7)。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "perturbed_transmission",
    "crosstalk_amplitude_from_level",
    "ideal_combiner_matrix",
    "perturbed_combiner_matrix",
    "crosstalk_transmission_factor",
]


# ---------------------------------------------------------------------------
# 串扰参数换算
# ---------------------------------------------------------------------------

def crosstalk_amplitude_from_level(crosstalk_level):
    """串扰率(通量份额 ε'²) -> 串扰振幅份额 ε'。

    Matter §2.2 (p2) 定义 ε'_k 为寄生光束的**振幅**份额,故 ε'² 才是通量份额,
    亦即论文中所称的 "crosstalk level / contamination rate"。
    Matter Abstract (p1) 的 "1% crosstalk" 指 ε'² = 0.01,即 ε' = 0.1。
    """
    level = np.asarray(crosstalk_level, dtype=float)
    if np.any(level < 0.0) or np.any(level > 1.0):
        raise ValueError("crosstalk_level(通量份额)必须落在 [0, 1]。")
    return np.sqrt(level)


def crosstalk_transmission_factor(crosstalk_level, dphi):
    """解析的透射图缩放因子 |ε + ε'·e^{iΔφ}|²。

    Matter Eq.(16) (p4) 的 Δφ=π 极限给出 (ε−ε')²;
    Matter §3.2 (p4) 的 Δφ=0 极限给出 (ε+ε')² = 1(无影响)。

    这是**二维容忍度网格**的解析基准: 危害由 Δφ 主导,而非仅由 ε' 决定。
    """
    eps_p = crosstalk_amplitude_from_level(crosstalk_level)
    eps_m = 1.0 - eps_p                       # Matter §3.1 (p3): ε + ε' = 1
    return np.abs(eps_m + eps_p * np.exp(1j * np.asarray(dphi, dtype=float))) ** 2


# ---------------------------------------------------------------------------
# 合束矩阵 (Laugier §3.2, p2)
# ---------------------------------------------------------------------------

def ideal_combiner_matrix():
    """理想 dual-Bracewell 合束矩阵的第 3/4 行(两个暗输出)。

    与内核 :233-234 的
        w3 = 0.5*(v0 − v3 + 1j*v1 − 1j*v2)
        w4 = 0.5*(v0 − v3 − 1j*v1 + 1j*v2)
    严格等价。结构对应 LIFE-II Eq.(3) (p3) 矩阵 U 的后两行,亦即 Laugier §3.2 (p2)
    所述 "equal contribution of the four inputs phased by four steps of π/2"。

    Returns
    -------
    (2, 4) complex ndarray, 行序 [output3, output4]
    """
    return 0.5 * np.array(
        [
            [1.0, 1.0j, -1.0j, -1.0],
            [1.0, -1.0j, 1.0j, -1.0],
        ],
        dtype=complex,
    )


def perturbed_combiner_matrix(amp_rms=0.0, phase_rms=0.0, rng=None):
    """给理想合束矩阵叠加振幅/相位偏差。

    Laugier §3.2 (p2) 把这类误差归为 "combiner imperfections, encompassing the
    deviations from the ideal combination schemes"。同页强调
    "the **symmetry** of the two dark combination diagrams is important to provide
    the stability in the differential observables at the different wavelengths"
    —— 即两行的**对称性**比单行零深更能反映仪器噪声稳定性。
    """
    rng = np.random.default_rng() if rng is None else rng
    base = ideal_combiner_matrix()
    if amp_rms == 0.0 and phase_rms == 0.0:
        return base
    amp = 1.0 + rng.normal(0.0, amp_rms, base.shape)
    pha = rng.normal(0.0, phase_rms, base.shape)
    return base * amp * np.exp(1j * pha)


# ---------------------------------------------------------------------------
# 主函数
# ---------------------------------------------------------------------------

def perturbed_transmission(
    alpha,
    beta,
    wl,
    L,
    q,
    pistons=None,
    amps=None,
    eps_x=None,
    dphi_x=None,
    U=None,
):
    """X-array mode-3 / mode-4 透射率,支持全部误差轴。

    Parameters
    ----------
    alpha, beta : float or ndarray
        天球方向余弦(rad)。可为标量或任意同形数组。
    wl : float
        波长(m)。
    L : float
        消零基线的一半 b/2 (m)。与内核约定一致。
    q : float
        阵列基线比(成像基线 / 消零基线),LIFE 基线场景取 6。
    pistons : (4,) array_like, optional
        各采集器 OPD(m)。默认 0。 -> LIFE-II Table A.1 (p17) Phase
    amps : (4,) array_like, optional
        各采集器振幅(无量纲,理想为 1)。默认 1。
        -> LIFE-II Table A.1 (p17) Amplitude;**修复缺陷 B.1**
    eps_x : (4,) array_like, optional
        各采集器的相干串扰**振幅**份额 ε'_k。默认 0。
        用 ``crosstalk_amplitude_from_level(level)`` 由串扰率换算。
        -> Matter Eq.(6) (p2)
    dphi_x : (4,) array_like, optional
        主光束与其寄生分量的相位差 Δφ_k(rad)。默认 0(即无害)。
        Δφ=π 为最坏情况。 -> Matter §3.2 (p4), Fig.3 (p5)
    U : (2, 4) complex ndarray, optional
        合束矩阵的两个暗输出行。默认理想 dual-Bracewell。
        -> Laugier §3.2 (p2)

    Returns
    -------
    (T3, T4) : 与 alpha/beta 同形的实数组,峰值归一化到 1。

    Notes
    -----
    ``eps_x`` 与 ``dphi_x`` 逐采集器给值,因此天然支持 Matter §3.3 (p5, Eq.17)
    讨论的**差分串扰** Δε ≠ 0 —— 该文指出差分串扰对离轴透射的影响**带符号**
    (Fig.5, p6),故不能按绝对值做 RSS 合成。
    """
    alpha = np.asarray(alpha, dtype=float)
    beta = np.asarray(beta, dtype=float)

    pistons = _as_four(pistons, 0.0, "pistons")
    amps = _as_four(amps, 1.0, "amps")
    eps_x = _as_four(eps_x, 0.0, "eps_x")
    dphi_x = _as_four(dphi_x, 0.0, "dphi_x")

    if np.any(eps_x < 0.0) or np.any(eps_x > 1.0):
        raise ValueError("eps_x 是振幅份额 ε',必须落在 [0, 1]。")

    # 采集器几何: 与内核 :223-224 完全一致
    x_pos = np.array([L, L, -L, -L], dtype=float)
    y_pos = np.array([q * L, -q * L, -q * L, q * L], dtype=float)

    # Matter §3.1 (p3) 的相干归一化: ε_k + ε'_k = 1
    eps_main = 1.0 - eps_x

    fields = []
    for k in range(4):
        # 几何相位 + piston, 与内核 :228-229 一致
        phase = 2.0 * np.pi * (x_pos[k] * alpha + y_pos[k] * beta) / wl
        phase = phase + 2.0 * np.pi * pistons[k] / wl

        # Matter Eq.(6) (p2): 主光束 + 寄生光束的相干叠加
        carrier = np.exp(1j * phase)
        contaminated = eps_main[k] + eps_x[k] * np.exp(1j * dphi_x[k])
        fields.append(amps[k] * contaminated * carrier)

    v = np.stack(fields, axis=0)  # (4, ...)

    if U is None:
        # 与内核 :233-234 逐字等价
        w3 = 0.5 * (v[0] - v[3] + 1j * v[1] - 1j * v[2])
        w4 = 0.5 * (v[0] - v[3] - 1j * v[1] + 1j * v[2])
    else:
        U = np.asarray(U, dtype=complex)
        if U.shape != (2, 4):
            raise ValueError(f"U 必须是 (2, 4) 的合束矩阵暗输出行,收到 {U.shape}。")
        w3 = np.tensordot(U[0], v, axes=(0, 0))
        w4 = np.tensordot(U[1], v, axes=(0, 0))

    # 与内核 :235 一致的归一化(峰值 -> 1)
    return np.abs(w3) ** 2 / 4.0, np.abs(w4) ** 2 / 4.0


def _as_four(value, default, name):
    """把 None / 标量 / 长度 4 的序列统一成 (4,) float 数组。"""
    if value is None:
        return np.full(4, float(default))
    arr = np.atleast_1d(np.asarray(value, dtype=float))
    if arr.size == 1:
        return np.full(4, float(arr.reshape(-1)[0]))
    if arr.shape != (4,):
        raise ValueError(f"{name} 必须是标量或长度为 4 的序列,收到 shape={arr.shape}。")
    return arr
