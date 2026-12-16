"""
opd_error.py — OPD(piston)误差轴：把 Gabor+2008 的两束模型嵌进 X 阵列
======================================================================

文献依据
--------
Gabor P., Chazelas B., Brachet F., Ollivier M., Decaudin M., Jacquinod S.,
Labèque A., Léger A. 2008, A&A, "Stabilising a nulling interferometer using
optical path difference dithering", doi:10.1051/0004-6361:20077830
（本仓库 ``src/Stabilising a nulling interferometer using optical path
difference.pdf``，下称 Gabor08）。

Gabor08 §2 给出的传递链是三级的：

    x  ->  Δφ = 2πx/λ  ->  nl = I_min/I_max = (1+cos(π+Δφ))/(1+cos Δφ)

并在 Δφ≪1 时退化为 ``nl ≈ Δφ²/4``。其工程结论有两条：

  (G-a) 零深对 OPD 是**偶函数**（一阶导在顶点处为零），故单点测量只给出
        |误差| 而丢掉符号，必须主动注入已知 OPD 扰动（dithering，取
        ε = 5 nm，即 Δφ = 1.5e-2）才能反解；
  (G-b) 三点估计器 x_v = x₀ − ε(I₊−I₋)/[2(I₊+I₋)−4I₀] 自带归一化，
        对常数本底与慢通量漂移免疫。

本模块做的事
------------
Gabor08 的模型是**两束**（单 Bracewell，一个 OPD 自由度）。MEAYIN 是 X 型四孔径
双 Bracewell（内核 ``nulling_main_indep.py:223-234``），有四个 piston 自由度，
因此不能直接照搬 ``nl≈Δφ²/4``。下面 (O1)-(O6) 是本项目的推导，把两束结论推广到
X 阵列，并给出**精确**闭式（不作小角近似）。

记 φ_k = 2πx_k/λ（k=0..3，采集器坐标见内核 :223-224）。内核合束为

    w₃ = ½(v₀ − v₃ + i v₁ − i v₂),   w₄ = ½(v₀ − v₃ − i v₁ + i v₂),
    T = |w|²/4                                   （内核 :233-235 的归一化）

即 (0,3) 与 (1,2) 各自构成一个 Bracewell **消零对**（两者共享同一 y、x 相差 2L），
两对输出再以 ±90° 交叉合束。定义

    d_A = φ₀ − φ₃,   d_B = φ₁ − φ₂            （对内差分相位）
    s_A = (φ₀+φ₃)/2, s_B = (φ₁+φ₂)/2,  Δs = s_A − s_B   （对间平均相位差）

用 e^{iφ₀}−e^{iφ₃} = 2i sin(d_A/2) e^{i s_A} 把两项合并，得轴上（α=β=0）

  (O1)  T₃(0,0) = ¼[ sin²(d_A/2) + sin²(d_B/2) + 2 sin(d_A/2) sin(d_B/2) sin Δs ]
  (O2)  T₄(0,0) = ¼[ sin²(d_A/2) + sin²(d_B/2) − 2 sin(d_A/2) sin(d_B/2) sin Δs ]
  (O3)  chop(0,0) = T₃ − T₄ = sin(d_A/2) sin(d_B/2) sin Δs

其中 ``sin²(d/2)`` 正是该消零对暗输出的透射率，与 Gabor08 的 nl 只差归一化基准：

  (O4)  nl_Gabor = I_min/I_max（同一对的暗/亮输出之比）= tan²(d/2),
        本项目的 T_pair = sin²(d/2)（归一到理想峰值）。
        二者在 O(d⁴) 内一致，Δφ≪1 时同为 Δφ²/4。

推论（本项目新结果，Gabor08 未涉及）
------------------------------------
把四维 piston 向量按阵列几何展开到正交基（模式定义见 ``PISTON_MODES``）：

    e_pist  = (1,1,1,1)/2      共模         -> d_A=d_B=0, Δs=0
    e_alpha = (1,1,-1,-1)/2    sign(x_k)    -> d_A=d_B=1,  Δs=0
    e_beta  = (1,-1,-1,1)/2    sign(y_k)    -> d_A=d_B=0,  Δs=1
    e_twist = (1,-1,1,-1)/2    交叉模       -> d_A=1, d_B=-1, Δs=0

  (O5) **四个 piston 模式里只有两个抬高轴上泄露**：e_alpha 与 e_twist。
       e_pist 是整体相位（严格无影响）；e_beta 使 d_A=d_B=0，**一阶完全不抬高
       零深**——它就是视轴偏置沿成像基线方向 β₀ 的等效 piston（与
       ``pointing_error.py`` (P1)(P2) 的各向异性同源）。
       因此 Gabor08 (G-a) 的"丢符号"要升级为"**丢模式**"：以零深为唯一观测量的
       传感器（含其三点估计器）对 e_beta 不仅丢符号，而是完全**盲视**。

  (O6) 但 e_beta 并非无害：由 (O3)，斩波通道的泄露正比于 sin Δs，而 Δs 只由
       e_beta 贡献。于是 chop 泄露是**三阶**量 ∝ d_A·d_B·Δs，需要"两个消零对
       都失衡 **且** 两对之间存在平均相位差"三者同时成立。与指向轴的对比很尖锐：
       视轴偏置给出 chop(0,0) ≡ 0（``transmission_maps_pointing`` 已验证），
       而一般 piston 误差**会**把泄露送进扣信号所在的 chop 通道。

离轴推广与「分辨恒星」的一阶偏置 (O8)
--------------------------------------
把源方向 (α,β) 的几何相位并入后，(O3) 有一个**精确的因式分解**（全视场逐点验证
到 1.4e-14）：记 u = 2πLα/λ、w = 2πqLβ/λ，

  (O8a)  chop(α,β) = sin(u + p_A/2)·sin(u + p_B/2)·sin(2w + p_s),
         其中 p_A = d_A、p_B = d_B、p_s = Δs 为纯 piston 部分（源在轴上时退化为
         (O3)）。理想极限 p→0 给出 sin²u·sin 2w，即内核 :315 的解析形式。

对**居中、面亮度轴对称**的分辨恒星取盘积分，sin 2w 的奇对称部分严格抵消，只剩
sin p_s 前面的偶对称部分：

  (O8b)  ⟨chop⟩_★ ≈ p_s · ⟨sin²u · cos 2w⟩_★      （p≪1）

这是**一阶**量，且系数 ⟨sin²u·cos2w⟩_★ 与恒星几何泄露同量级。后果很尖锐：
(O5) 里那个对零深传感**完全盲视**的 β 模（它是 p_s 的唯一来源），恰恰是分辨恒星
在斩波通道上一阶偏置的**唯一**贡献者；而 (O6) 的三阶项 chop(0,0) 只在误差较大时
才接管。数值上（G2V @ 5 pc、λ=10.09 µm、本项目光子预算）一阶式在 σ=1.28 nm 处
准到 0.3%、5 nm 处 4.8%，两项相等的交叉点在 σ ≈ 23 nm。

误差注入接口
------------
``pistons``（单位 m）直接透传给 ``nulling_ext/transmission.py:133``
``perturbed_transmission``，与论文 §2.6 的 φ_k = (2π/λ)(x_kα + y_kβ + δ_k) 一致。
``draw_pistons`` 提供三种注入图样：随机高斯（代表条纹跟踪残差）、指定模式、
以及单臂 piston。
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "PAIR_A",
    "PAIR_B",
    "PISTON_MODES",
    "opd_to_phase",
    "gabor_null_depth",
    "gabor_null_depth_smallangle",
    "pair_phases",
    "onaxis_leakage",
    "onaxis_leakage_smallangle",
    "chop_offaxis",
    "chop_bias_firstorder",
    "ensemble_statistics",
    "mode_decomposition",
    "draw_pistons",
    "three_point_vertex",
]

# 两个 Bracewell 消零对（内核 :233 的 v0−v3 与 i·v1−i·v2）
PAIR_A = (0, 3)
PAIR_B = (1, 2)

# 正交 piston 模式基（列向量已归一到 |e|=1）
PISTON_MODES = {
    "common": np.array([1.0, 1.0, 1.0, 1.0]) / 2.0,
    "alpha": np.array([1.0, 1.0, -1.0, -1.0]) / 2.0,
    "beta": np.array([1.0, -1.0, -1.0, 1.0]) / 2.0,
    "twist": np.array([1.0, -1.0, 1.0, -1.0]) / 2.0,
}


# ---------------------------------------------------------------------------
# Gabor08 的两束链条
# ---------------------------------------------------------------------------

def opd_to_phase(opd_m, wl):
    """x -> Δφ = 2πx/λ（Gabor08 §2 第一级）。"""
    return 2.0 * np.pi * np.asarray(opd_m, dtype=float) / float(wl)


def gabor_null_depth(dphi):
    """两束零深的**精确**式 nl = (1+cos(π+Δφ))/(1+cos Δφ) = tan²(Δφ/2)。

    Gabor08 §2。注意分母是同一对的**亮**输出，故 Δφ->π 时发散；本项目归一到理想
    峰值的 T_pair = sin²(Δφ/2) 则有界（见模块头 (O4)）。
    """
    dphi = np.asarray(dphi, dtype=float)
    return (1.0 + np.cos(np.pi + dphi)) / (1.0 + np.cos(dphi))


def gabor_null_depth_smallangle(dphi):
    """nl ≈ Δφ²/4（Gabor08 §2 的 Δφ≪1 极限，抛物线模型的来源）。"""
    return np.asarray(dphi, dtype=float) ** 2 / 4.0


# ---------------------------------------------------------------------------
# X 阵列的精确闭式 (O1)-(O3)
# ---------------------------------------------------------------------------

def pair_phases(pistons, wl):
    """返回 dict(d_A, d_B, s_A, s_B, ds)，单位 rad。见模块头定义。"""
    phi = opd_to_phase(np.asarray(pistons, dtype=float), wl)
    if phi.shape[-1] != 4:
        raise ValueError(f"pistons 最后一维必须是 4，收到 {phi.shape}。")
    d_A = phi[..., PAIR_A[0]] - phi[..., PAIR_A[1]]
    d_B = phi[..., PAIR_B[0]] - phi[..., PAIR_B[1]]
    s_A = 0.5 * (phi[..., PAIR_A[0]] + phi[..., PAIR_A[1]])
    s_B = 0.5 * (phi[..., PAIR_B[0]] + phi[..., PAIR_B[1]])
    return dict(d_A=d_A, d_B=d_B, s_A=s_A, s_B=s_B, ds=s_A - s_B)


def onaxis_leakage(pistons, wl):
    """轴上泄露的精确闭式 -> dict(T3, T4, chop, nl_A, nl_B)。

    实现模块头 (O1)-(O3)；``nl_A``/``nl_B`` 是两个消零对各自的 Gabor 零深
    tan²(d/2)，便于与 Gabor08 的数值直接对照。
    """
    p = pair_phases(pistons, wl)
    sA, sB = np.sin(0.5 * p["d_A"]), np.sin(0.5 * p["d_B"])
    cross = 2.0 * sA * sB * np.sin(p["ds"])
    quad = sA ** 2 + sB ** 2
    return dict(
        T3=0.25 * (quad + cross),
        T4=0.25 * (quad - cross),
        chop=sA * sB * np.sin(p["ds"]),
        nl_A=gabor_null_depth(p["d_A"]),
        nl_B=gabor_null_depth(p["d_B"]),
    )


def onaxis_leakage_smallangle(pistons, wl):
    """(O1) 的小角展开：T₃ ≈ (d_A²+d_B²)/16 + (d_A d_B/8)·Δs。

    第二项是**交叉项**：它带符号，故 e_alpha/e_twist 与 e_beta 的组合会互相
    加强或抵消 —— 与振幅/相位轴的简并（``pointing_phase_amp_boundary``）同构，
    容限不能无条件按 RSS 独立合成。
    """
    p = pair_phases(pistons, wl)
    return (p["d_A"] ** 2 + p["d_B"] ** 2) / 16.0 + p["d_A"] * p["d_B"] * p["ds"] / 8.0


def _coerce(pistons):
    """None / 标量 / 长度 4 的序列 -> (4,) float 数组（与 transmission._as_four 同义）。"""
    if pistons is None:
        return np.zeros(4)
    arr = np.atleast_1d(np.asarray(pistons, dtype=float))
    return np.full(4, float(arr.reshape(-1)[0])) if arr.size == 1 else arr


def chop_offaxis(alpha, beta, wl, L, q, pistons=None):
    """(O8a) 离轴斩波响应的精确因式分解 sin(u+p_A/2)·sin(u+p_B/2)·sin(2w+p_s)。

    与 ``perturbed_transmission`` 的 T₃−T₄ 在全视场逐点一致（实测 1.4e-14）。
    """
    p = pair_phases(_coerce(pistons), wl)
    u = 2.0 * np.pi * L * np.asarray(alpha, dtype=float) / wl
    w = 2.0 * np.pi * q * L * np.asarray(beta, dtype=float) / wl
    return (np.sin(u + 0.5 * p["d_A"]) * np.sin(u + 0.5 * p["d_B"])
            * np.sin(2.0 * w + p["ds"]))


def chop_bias_firstorder(alpha, beta, weight, wl, L, q, pistons):
    """(O8b) 分辨源的斩波偏置一阶式 p_s·⟨sin²u·cos2w⟩。

    Parameters
    ----------
    alpha, beta : array_like
        源的采样方向余弦（rad），例如恒星盘的采样点。
    weight : array_like
        对应的面亮度权重（与 alpha/beta 同形；不作归一化，返回值随之定标）。
    """
    u = 2.0 * np.pi * L * np.asarray(alpha, dtype=float) / wl
    w = 2.0 * np.pi * q * L * np.asarray(beta, dtype=float) / wl
    kern = float(np.sum(np.asarray(weight, dtype=float)
                        * np.sin(u) ** 2 * np.cos(2.0 * w)))
    ps = float(pair_phases(_coerce(pistons), wl)["ds"])
    return kern * np.sin(ps), kern, ps


def mode_decomposition(pistons):
    """把 (4,) piston 向量投影到 ``PISTON_MODES`` -> dict(name -> 系数, 单位 m)。"""
    x = np.asarray(pistons, dtype=float).reshape(4)
    return {name: float(e @ x) for name, e in PISTON_MODES.items()}


# ---------------------------------------------------------------------------
# 注入图样
# ---------------------------------------------------------------------------

def draw_pistons(sigma_m, rng=None, pattern="random", renormalize=False):
    """生成一组逐臂 piston（m）。

    Parameters
    ----------
    sigma_m : float
        **逐臂** piston 的 RMS（m）。与项目既有容限定义严格一致：
        ``tolerance_core.mc_leakage:196-206`` 用 ``rng.normal(0, sigma, 4)``，
        故 ``output``/``tolerance_result_G2V.csv`` 里的 1.2753 nm 就是此处的 sigma。
    pattern : {"random", "single"} 或 ``PISTON_MODES`` 的键
        ``random``  —— 四臂独立高斯，代表条纹跟踪回路的残差（Gabor08 的对象）；
        模式名      —— 沿 ``PISTON_MODES`` 的单一模式注入，各臂幅度 ±sigma
                       （故逐臂 RMS 恰为 sigma，可与 random 直接比较），
                       用于 (O5)(O6) 的通道判别；
        ``single``  —— 只动 0 号臂，幅度 2·sigma（Loiseau 范式"一次只扰一个元件"）。
    renormalize : bool
        仅对 ``random`` 有效：把该次实现精确重标定到 RMS = sigma。默认 ``False``
        以保持与 ``mc_leakage`` 的统计一致（单次实现的 RMS 会有抽样散度）。
    """
    sigma_m = float(sigma_m)
    if sigma_m == 0.0:
        return np.zeros(4)

    if pattern == "random":
        rng = np.random.default_rng() if rng is None else rng
        x = rng.normal(0.0, sigma_m, 4)
        if renormalize:
            x = x / np.sqrt(np.mean(x ** 2)) * sigma_m
        return x
    if pattern == "single":
        return np.array([2.0, 0.0, 0.0, 0.0]) * sigma_m
    if pattern in PISTON_MODES:
        return PISTON_MODES[pattern] * sigma_m * 2.0
    raise ValueError(f"未知 pattern={pattern!r}。")


def ensemble_statistics(sigma_m, wl):
    """(O7) 四臂独立高斯 piston（RMS=sigma）下轴上泄露的解析统计量。

    记 σ_φ = 2πσ/λ。d_A、d_B、Δs 是 φ 的三个**正交**线性组合，故相互独立，
    方差分别为 2σ_φ²、2σ_φ²、σ_φ²。代入 (O1)(O3) 的小角展开得

        E[T₃(0,0)] = σ_φ²/4 = π²σ²/λ²                （交叉项的三阶矩为零）
        RMS[chop(0,0)] = σ_φ³/2 = 4π³σ³/λ³

    前者即项目容限求解 ``tolerance_core.solve_tolerance`` 所假设的**二次**标度
    （excess ∝ σ²，"加噪声型"）；后者说明斩波通道的泄露是**三次**标度，
    在小误差极限下被强烈压制，但不为零（见 (O6)）。
    """
    s = 2.0 * np.pi * float(sigma_m) / float(wl)
    return dict(sigma_phi=s, mean_T3=s ** 2 / 4.0, rms_chop=s ** 3 / 2.0)


# ---------------------------------------------------------------------------
# Gabor08 §3 的三点估计器
# ---------------------------------------------------------------------------

def three_point_vertex(I0, Ip, Im, eps, min_curvature=0.0):
    """Gabor08 §3 的三点定顶点公式（"a simple recipe"）。

        x_v = x₀ − ε (I₊ − I₋) / [2(I₊ + I₋) − 4 I₀]

    返回 **x_v − x₀**（即当前工作点到最深零点的偏移，m）。分子是信号的奇分量，
    携带符号；分母是二阶差分，即对抛物线曲率 a 的就地标定，故该式对 I_max 的
    绝对定标、常数本底与慢通量漂移均不敏感（Gabor08 §3）。

    返回值以**抖动向量**为单位（沿 e_alpha 抖动 eps 时，返回 −(e_alpha·x₀)/eps）。

    ``min_curvature`` 给分母（= 4aε²，即抛物线曲率的就地标定）设下限：低于它
    判定为不可解并返回 ``nan``。这不是数值保护而是物理判据 —— 对 (O5) 的
    e_beta 模式，分母**严格为零**（实测 ~1e-14 的浮点零），估计器不是"精度差"
    而是**无定义**：以零深为唯一观测量的传感器对该模式完全盲视。
    """
    Ip = np.asarray(Ip, dtype=float)
    Im = np.asarray(Im, dtype=float)
    I0 = np.asarray(I0, dtype=float)
    num = Ip - Im
    den = 2.0 * (Ip + Im) - 4.0 * I0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = -float(eps) * num / den
    return np.where(np.abs(den) > float(min_curvature), out, np.nan)
