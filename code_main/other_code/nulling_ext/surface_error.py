"""
surface_error.py — 镜面面形误差(mirror surface figure error)误差轴
====================================================================

为什么需要这个模块
------------------
论文 ``paper/tolerance_norm.tex:379``(§3.4 "适用边界")自己写下了框架的缺口:

    "\\eqnref{eq:ck} 要求误差可表示为**逐臂的单一复标量**。本文的三个轴满足该
     条件。**孔径内变化的波前误差(镜面面形)**、指向抖动、偏振误差不满足,
     须对 \\eqnref{eq:ck} 作相应推广 …… 其建模留待后续工作。"

同时 ``STUDY.md`` 第七部分 7.5 把"单收集器波前 + Zernike"列为 ZEMAX 图 E,
用途是"证明仅 piston 近似合理"。本模块给出**这两件事的解析与数值实现**。

核心结论(工程实践中镜面误差的解析方式)
----------------------------------------
空间消零干涉仪(Darwin / LIFE / PERSEE / 觅音)都在合束前放**模态滤波器**
(single-mode fiber 或 pinhole+再准直)。这一器件把"孔径内变化的波前"塌缩成
**恰好一个复标量** —— 与基模的重叠积分(overlap / coupling integral):

    c_k = ⟨Ψ | P e^{iφ_k}⟩ / ⟨Ψ | P⟩ = Σ_pix W(r) e^{iφ_k(r)},     (S1)

其中 P 为光瞳函数、Ψ 为纤维基模、W = PΨ/∫PΨ 为**归一化模态权重**
(Σ W = 1, W ≥ 0)。因此:

    **模态滤波不是把面形误差变小,而是把它变成 c_k —— 论文 Eq.(ck) 的框架
      对面形误差依然成立,只是 c_k 不再由单个物理量给出,而是重叠积分。**

由 (S1) 立刻得到两个成分(即论文 Eq.(decomp) 的共模/差模):

    |c_k| = exp(-σ_{φ,W;k}²/2) ≈ 1 - σ_{φ,W;k}²/2      振幅 → Maréchal/Ruze  (S2)
    arg c_k = ⟨φ_k⟩_W                                   等效 piston           (S3)

σ_{φ,W} 是**模态权重下**的相位方差(非孔径 RMS,见 `modal_gain`)。

三条随之而来的、可直接写进论文的定量结论
----------------------------------------
**(a) 面形误差的相位成分被 OPD 环路吃掉,只剩振幅成分。**
   OPD 控制环路锁的是**条纹相位**,即 arg c_k 本身(S3)。环路闭合后
   arg c_k → 0(至传感噪声),面形误差**只能**通过 |c_k| 进入噪声预算,
   即沦为一条**振幅失配**轴。于是泄露标度从 σ² 变成 **σ⁴**:

       excess ∝ var(δ|c|) ∝ σ_φ⁴ ∝ (σ_surf/λ)⁴                            (S4)

   → 容限用**四次根**反解:σ_tol = (bg/C₄)^{1/4}。这是本轴与既有三轴
     (均为二次)在**判据数学形式**上的第一个差别。

**(b) 若 OPD 环路锁的是孔径平均光程(外部 metrology)而非条纹相位,
   则残留一个不可修正的 piston。**
   metrology 测 ⟨φ⟩_P(孔径平均),纤维看到 ⟨φ⟩_W(模态平均),二者之差
   ``r = std(⟨φ⟩_W - ⟨φ⟩_P)/σ_φ`` 不为零(仅 m=0 的旋转对称项贡献,
   见 `metrology_mismatch`)。此时面形误差回到**二次**标度,容限被
   压紧约 1/(r·2√N_mir) 倍 —— 这是"传感器该装在哪"的定量论证。

**(c) 高空间频率比低阶面形**更宽松**(自平均)。**
   σ_{φ,k}² = Σ_j a_j² 是 χ² 型量,均值 σ_φ²、相对散度 √(2/N_eff),

       N_eff = (Σ_j v_j)² / Σ_j v_j²      (participation ratio, 有效模数)  (S5)
       σ_A,diff = ½ σ_φ² √(2/N_eff)                                        (S6)

   → **同样 RMS 下,模数越多的中频波纹(ripple)危害越小**。因此面形指标
     应写成 PSD 形状 + RMS,而不是单一 RMS 数字。

单位与量纲约定
--------------
* ``sigma_surf``    面形误差 RMS,**面形**(surface)单位 m
* WFE = 2·σ_surf·cos(θ_inc)·√N_mirrors   —— 法向反射一次波前误差翻倍
* ``sigma_phi``     模态权重下的相位 RMS(rad) = 2π·WFE_W/λ

纤维基模
--------
圆孔径 + 高斯基模的最佳耦合在 w/a = 0.8921 处取 η_max = 0.8145
(Shaklan & Roddier 1988)。**绝对耦合率是共模常数,不影响本轴的容限**;
本模块所有 c_k 都对无扰动情形归一化(φ=0 → c=1)。

参考
----
* Maréchal 判据 / Ruze:|c| ≈ exp(-σ_φ²/2)
* Noll (1976) Zernike 排序与正交归一
* 论文 §3.4 Eq.(ck)/(decomp)/(dichotomy):共模=扣信号型,差模=加噪声型
* ``STUDY.md`` 第七部分 7.5(ZEMAX 图 E)
"""

from __future__ import annotations

import math

import numpy as np

__all__ = [
    "noll_to_nm",
    "zernike",
    "make_pupil",
    "zernike_basis",
    "mode_weight",
    "mode_variance",
    "modal_gain",
    "metrology_mismatch",
    "coupling_coefficient",
    "wfe_from_surface",
    "SurfaceErrorModel",
    "marechal_amplitude",
    "diff_amplitude_rms",
    "surface_tolerance_from_amp_tol",
    "surface_tolerance_naive_piston",
    "common_mode_snr_loss",
    "common_mode_surface_tolerance",
]


# ---------------------------------------------------------------------------
# 1. Zernike 基(Noll 排序,孔径内单位 RMS 正交归一)
# ---------------------------------------------------------------------------
def noll_to_nm(j: int) -> tuple[int, int]:
    """单指标 j (>=1) -> (n, m)。j=1 piston,j=2/3 两个 tilt,之后逐径向阶填满。

    只保证 **(a) 径向阶 n 正确、(b) 每一阶内的 m 取遍全部允许值** —— 本模块
    只用到 n(定谱权重 v_j)与 m==0(定 `metrology_mismatch`),阶内 cos/sin
    先后与 Noll 原文可能互换,对结果无影响。
    """
    if j < 1:
        raise ValueError("Noll index starts at 1")
    n, j1 = 0, j - 1
    while j1 > n:
        n += 1
        j1 -= n
    return n, -n + 2 * j1


def _radial(n: int, m: int, rho: np.ndarray) -> np.ndarray:
    m = abs(m)
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = (
            (-1) ** k
            * _fact(n - k)
            / (_fact(k) * _fact((n + m) // 2 - k) * _fact((n - m) // 2 - k))
        )
        out += c * rho ** (n - 2 * k)
    return out


def _fact(x: int) -> float:
    return float(math.factorial(int(x)))


def zernike(j: int, rho: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """第 j 个 Zernike 项,单位孔径内 RMS = 1(Noll 归一化)。"""
    n, m = noll_to_nm(j)
    r = _radial(n, m, rho)
    if m == 0:
        return np.sqrt(n + 1.0) * r
    norm = np.sqrt(2.0 * (n + 1.0))
    return norm * r * (np.cos(m * theta) if m > 0 else np.sin(-m * theta))


def make_pupil(ngrid: int = 96, obscuration: float = 0.0):
    """返回 (rho, theta, mask)。obscuration 为中心遮拦比(觅音自由飞行取 0)。"""
    x = (np.arange(ngrid) + 0.5) / ngrid * 2.0 - 1.0
    X, Y = np.meshgrid(x, x)
    rho = np.hypot(X, Y)
    theta = np.arctan2(Y, X)
    mask = (rho <= 1.0) & (rho >= obscuration)
    return rho, theta, mask


def zernike_basis(j_list, rho, theta, mask) -> np.ndarray:
    """(nmode, npix) 基矩阵,逐模在 mask 内重新归一化到 RMS=1、零均值。

    离散网格上解析归一化有 O(1/ngrid) 误差;数值重归一化保证
    ``mode_variance`` 与 (S5) 的 N_eff 自洽。
    """
    B = []
    for j in j_list:
        z = zernike(j, rho, theta)[mask]
        z = z - z.mean()
        s = z.std()
        B.append(z / s if s > 0 else z)
    return np.asarray(B)


# ---------------------------------------------------------------------------
# 2. 模态滤波器权重与重叠积分
# ---------------------------------------------------------------------------
def mode_weight(rho, mask, w_over_a: float = 0.8921) -> np.ndarray:
    """归一化模态权重 W = P·Ψ / ∫P·Ψ(Σ W = 1)。

    Ψ 取高斯基模 exp(-r²/w²);w/a = 0.8921 为圆孔径最佳耦合
    (Shaklan & Roddier 1988, η_max = 0.8145)。
    """
    psi = np.exp(-(rho[mask] ** 2) / w_over_a**2)
    return psi / psi.sum()


def coupling_coefficient(phase: np.ndarray, W: np.ndarray) -> complex:
    """(S1):c = Σ W e^{iφ}。phase 为 mask 内的相位(rad)。"""
    return complex(np.sum(W * np.exp(1j * phase)))


def modal_gain(W: np.ndarray, B: np.ndarray, var: np.ndarray) -> float:
    """g = σ_{φ,W} / σ_{φ,aperture}:纤维对边缘像差的去权重增益。

    g < 1 说明"孔径 RMS"高估了真正进入耦合的相位误差。
    """
    # 模态权重下每模的方差贡献: var_W(Z_j) = <Z²>_W - <Z>_W²
    m1 = B @ W
    m2 = (B**2) @ W
    varW = np.sum(var * (m2 - m1**2))
    varA = np.sum(var)                      # 孔径内每模 RMS=1
    return float(np.sqrt(varW / varA))


def metrology_mismatch(W: np.ndarray, B: np.ndarray, var: np.ndarray) -> float:
    """r = std(⟨φ⟩_W − ⟨φ⟩_P) / σ_{φ,aperture}(结论 (b) 的系数)。

    基已零均值(⟨Z_j⟩_P = 0),故 ⟨φ⟩_W − ⟨φ⟩_P = Σ_j a_j ⟨Z_j⟩_W,
    只有旋转对称(m=0)项贡献非零 ⟨Z_j⟩_W。
    """
    m1 = B @ W
    return float(np.sqrt(np.sum(var * m1**2) / np.sum(var)))


def mode_variance(j_list, alpha: float = 2.0) -> np.ndarray:
    """每模方差权重 v_j ∝ (n_j+1)^(-alpha),归一化到 Σ v_j = 1。

    alpha 把面形 PSD 的谱斜率折进 Zernike 域:alpha 大 -> 低阶主导
    (经典抛光面形);alpha=0 -> 白谱,等权,中频波纹为主。
    """
    n = np.array([noll_to_nm(j)[0] for j in j_list], dtype=float)
    v = (n + 1.0) ** (-float(alpha))
    return v / v.sum()


def wfe_from_surface(
    sigma_surf: float, n_mirrors: int = 1, incidence_deg: float = 0.0
) -> float:
    """面形 RMS -> 波前误差 RMS:WFE = 2·σ_surf·cosθ·√N_mirrors。"""
    return (
        2.0
        * float(sigma_surf)
        * np.cos(np.deg2rad(incidence_deg))
        * np.sqrt(float(n_mirrors))
    )


# ---------------------------------------------------------------------------
# 3. 主模型:面形 RMS -> 逐臂 (amps, pistons)
# ---------------------------------------------------------------------------
class SurfaceErrorModel:
    """把镜面面形 RMS 映射成内核可消费的逐臂 ``amps`` / ``pistons``。

    用法::

        m = SurfaceErrorModel(ngrid=96, j_max=36, alpha=2.0)
        amps, pist = m.draw(sigma_surf=20e-9, wl=4.1e-6, rng=rng,
                            phase_ref="fringe")
        t3, t4 = perturbed_transmission(a, b, wl, L, q, amps=amps, pistons=pist)

    ``phase_ref``
        ``"fringe"``   OPD 环路锁条纹相位 -> pistons = 0(结论 (a),σ⁴ 标度)
        ``"aperture"`` metrology 锁孔径平均 -> pistons = arg(c)·λ/2π(结论 (b))
        ``"none"``     不做任何相位修正(等价 aperture,因基已零孔径均值)

    ``normalize``
        ``True``(默认)把 amps 除以 |c̄| —— 只注入**差模**成分,与论文
        Eq.(dichotomy) 的"加噪声型"判据配套;共模成分另用 SNR 判据处理
        (见 `common_mode_snr_loss`)。``False`` 时注入绝对 c_k,
        共模+差模同时作用(用于复现论文 Table 的分解检验)。
    """

    def __init__(
        self,
        ngrid: int = 96,
        j_min: int = 4,
        j_max: int = 36,
        alpha: float = 2.0,
        w_over_a: float = 0.8921,
        obscuration: float = 0.0,
        n_arms: int = 4,
        n_mirrors: int = 1,
        incidence_deg: float = 0.0,
        spec_mode: str = "iid",
    ):
        self.spec_mode = str(spec_mode)
        self.j_list = list(range(int(j_min), int(j_max) + 1))
        self.rho, self.theta, self.mask = make_pupil(ngrid, obscuration)
        self.B = zernike_basis(self.j_list, self.rho, self.theta, self.mask)
        self.W = mode_weight(self.rho, self.mask, w_over_a)
        self.var = mode_variance(self.j_list, alpha)
        self.n_arms = int(n_arms)
        self.n_mirrors = int(n_mirrors)
        self.incidence_deg = float(incidence_deg)
        self.alpha = float(alpha)

    # -- 派生的解析量 ------------------------------------------------------
    @property
    def n_eff(self) -> float:
        """(S5) 孔径度量下的有效模数 N_eff = (Σv)²/Σv²(仅供解读)。"""
        return float(self.var.sum() ** 2 / (self.var**2).sum())

    @property
    def cov_w(self) -> np.ndarray:
        """模态权重度量下基的协方差 S_jk = ⟨Z_jZ_k⟩_W − ⟨Z_j⟩_W⟨Z_k⟩_W。

        注意 W 度量下基**不再正交**(S 有非零非对角元),因此 (S5) 的朴素
        participation ratio 不是差模涨落的正确度量,须用 `n_eff_w`。
        """
        m1 = self.B @ self.W
        return (self.B * self.W) @ self.B.T - np.outer(m1, m1)

    @property
    def n_eff_w(self) -> float:
        """**用于 (S6) 的**有效模数(精确式)。

        σ_{φ,W}² = aᵀSa 是随机系数 a~N(0,V) 的二次型,故

            E[Q]   = tr(SV),      var(Q) = 2 tr(SVSV)
            N_eff,W ≡ tr(SV)² / tr(SVSV)   =>  std(Q)/E[Q] = √(2/N_eff,W)

        数值校验(ngrid=96, j=4..36, alpha=2):N_eff,W = 19.79 而
        孔径度量的 N_eff = 21.14;用前者时 (S6) 与蒙特卡洛符合到 0.2%。
        """
        SV = self.cov_w @ np.diag(self.var)
        return float(np.trace(SV) ** 2 / np.trace(SV @ SV))

    @property
    def modal_gain(self) -> float:
        return modal_gain(self.W, self.B, self.var)

    @property
    def metrology_mismatch(self) -> float:
        return metrology_mismatch(self.W, self.B, self.var)

    def sigma_phi(self, sigma_surf: float, wl: float, weighted: bool = True) -> float:
        """面形 RMS -> 相位 RMS(rad)。weighted=True 给模态权重下的值。"""
        wfe = wfe_from_surface(sigma_surf, self.n_mirrors, self.incidence_deg)
        s = 2.0 * np.pi * wfe / wl
        return s * (self.modal_gain if weighted else 1.0)

    # -- 单次抽样 ----------------------------------------------------------
    def screens(self, sigma_surf: float, rng, spec_mode: str | None = None):
        """(n_arms, npix) 面形误差图(m)。

        ``spec_mode``(指标的两种读法,结论差一个常数因子,须明确声明)
          ``"iid"``(默认,**保守**)系数按 PSD 独立抽样,逐臂 RMS 在 σ_spec
              附近自然涨落 —— 对应"四面镜子按同一指标交付,实际值有散度"。
              (S6) 闭式即在此约定下成立。
          ``"at_spec"``  逐臂重归一化到 RMS 恰为 σ_spec —— 对应"每面镜子
              都刚好打到指标"。此时总量涨落被人为抹掉,差模只剩**模式配比**
              差异,数值上约为 ``"iid"`` 的 0.29 倍(ngrid=96, alpha=2),
              容限因此偏松,不宜用于定指标。
        """
        mode = spec_mode or self.spec_mode
        a = rng.normal(0.0, 1.0, (self.n_arms, len(self.j_list))) * np.sqrt(self.var)
        s = (a @ self.B) * sigma_surf
        s -= s.mean(axis=1, keepdims=True)
        if mode == "at_spec":
            s *= sigma_surf / s.std(axis=1, keepdims=True).clip(1e-300)
        elif mode != "iid":
            raise ValueError(f"unknown spec_mode: {mode!r}")
        return s

    def couplings(self, surf: np.ndarray, wl: float) -> np.ndarray:
        """(n_arms,) 复耦合系数 c_k —— (S1) 的数值实现。

        同一组面形图对**所有波长**复用(镜子是同一批),波长只进相位换算,
        这一点对逐波长容限曲线的正确性是必要的。
        """
        wfe = (
            2.0
            * np.cos(np.deg2rad(self.incidence_deg))
            * np.sqrt(self.n_mirrors)
            * surf
        )
        phase = 2.0 * np.pi * wfe / wl
        return np.array([coupling_coefficient(p, self.W) for p in phase])

    def ck_from_screens(
        self,
        surf: np.ndarray,
        wl: float,
        phase_ref: str = "fringe",
        normalize: bool = True,
    ):
        """(amps, pistons) —— 由给定面形图与波长得到内核可消费的逐臂参数。"""
        c = self.couplings(surf, wl)
        return self._ck_to_arms(c, wl, phase_ref, normalize)

    def _ck_to_arms(self, c, wl, phase_ref, normalize):
        amps = np.abs(c)
        if normalize:
            cbar = c.mean()
            amps = amps / max(abs(cbar), 1e-300)
        if phase_ref == "fringe":
            pistons = np.zeros(self.n_arms)
        elif phase_ref in ("aperture", "none"):
            ph = np.angle(c)
            pistons = (ph - ph.mean()) * wl / (2.0 * np.pi)
        else:
            raise ValueError(f"unknown phase_ref: {phase_ref!r}")
        return amps, pistons

    def draw(
        self,
        sigma_surf: float,
        wl: float,
        rng,
        phase_ref: str = "fringe",
        normalize: bool = True,
    ):
        """一步到位:抽样面形 -> 返回 (amps, pistons)。"""
        surf = self.screens(sigma_surf, rng)
        return self.ck_from_screens(surf, wl, phase_ref, normalize)

    def decompose(self, sigma_surf: float, wl: float, rng, ndraw: int = 400):
        """统计 |c̄|²、var(δc)、|c| 的差模 RMS、等效 piston RMS。

        直接对应论文 Eq.(decomp):共模 c̄ -> 扣信号型;差模 δc -> 加噪声型。
        """
        cb2 = np.empty(ndraw)
        vdc = np.empty(ndraw)
        amp_d = np.empty(ndraw)
        pist = np.empty(ndraw)
        for i in range(ndraw):
            c = self.couplings(self.screens(sigma_surf, rng), wl)
            cbar = c.mean()
            cb2[i] = abs(cbar) ** 2
            vdc[i] = np.mean(np.abs(c - cbar) ** 2)
            aa = np.abs(c) / max(abs(cbar), 1e-300)
            amp_d[i] = np.std(aa, ddof=1)          # 总体 σ 的无偏估计
            ph = np.angle(c)
            pist[i] = np.std((ph - ph.mean()) * wl / (2.0 * np.pi), ddof=1)
        return dict(
            common_intensity=float(cb2.mean()),
            var_dc=float(vdc.mean()),
            amp_diff_rms=float(np.sqrt((amp_d**2).mean())),
            piston_eff_rms_m=float(np.sqrt((pist**2).mean())),
            sigma_phi_weighted=self.sigma_phi(sigma_surf, wl),
            amp_diff_closed=diff_amplitude_rms(
                self.sigma_phi(sigma_surf, wl), self.n_eff_w
            ),
            piston_eff_closed_m=self.metrology_mismatch
            * wfe_from_surface(sigma_surf, self.n_mirrors, self.incidence_deg),
        )


# ---------------------------------------------------------------------------
# 4. 闭式表达(用于与数值互校,以及反解容限)
# ---------------------------------------------------------------------------
def marechal_amplitude(sigma_phi: float) -> float:
    """(S2) |c| = exp(-σ_φ²/2)(σ_φ 为模态权重下的相位 RMS)。"""
    return float(np.exp(-0.5 * np.asarray(sigma_phi) ** 2))


def diff_amplitude_rms(sigma_phi: float, n_eff: float) -> float:
    """(S6) 差模等效振幅失配 σ_A = ½ σ_φ² √(2/N_eff)。"""
    return float(0.5 * sigma_phi**2 * np.sqrt(2.0 / n_eff))


def surface_tolerance_from_amp_tol(
    sigma_A_tol: float,
    wl: float,
    n_eff: float,
    modal_gain_: float = 1.0,
    n_mirrors: int = 1,
    incidence_deg: float = 0.0,
) -> float:
    """把既有**振幅轴容限** σ_A 换算成**面形容限**(m,surface RMS)。

    由 (S6) 反解 σ_φ = sqrt(σ_A·√(2/N_eff)^{-1}·2) 再由 σ_φ = 2π g·WFE/λ 反解:

        σ_φ    = sqrt(2 σ_A / √(2/N_eff))
        σ_surf = λ σ_φ / (2π g · 2 cosθ √N_mir)
    """
    sig_phi = np.sqrt(2.0 * sigma_A_tol / np.sqrt(2.0 / n_eff))
    wfe = wl * sig_phi / (2.0 * np.pi * modal_gain_)
    return float(wfe / (2.0 * np.cos(np.deg2rad(incidence_deg)) * np.sqrt(n_mirrors)))


def surface_tolerance_naive_piston(
    sigma_delta_tol: float, n_mirrors: int = 1, incidence_deg: float = 0.0
) -> float:
    """**朴素**换算(错误做法的对照):把面形误差整体当 piston。

        σ_surf = σ_δ / (2 cosθ √N_mir)

    论文里的"仅 piston 近似"若不经模态滤波论证,就是这一条 —— 它会把
    镜面指标压紧约 (S6) 给出的 1/σ_φ 倍(见 ``analysis/surface_error_tolerance.py``)。
    """
    return float(
        sigma_delta_tol / (2.0 * np.cos(np.deg2rad(incidence_deg)) * np.sqrt(n_mirrors))
    )


def common_mode_snr_loss(sigma_phi: float, regime: str = "leakage") -> float:
    """共模耦合损失导致的 SNR 相对损失 η(论文 Eq.(snr_leak)/(snr_bg))。

    |c̄| = exp(-σ_φ²/2);泄露受限 SNR ∝ |c̄|,背景受限 SNR ∝ |c̄|²。
    """
    cbar = marechal_amplitude(sigma_phi)
    return float(1.0 - (cbar if regime == "leakage" else cbar**2))


def common_mode_surface_tolerance(
    eta: float,
    wl: float,
    regime: str = "leakage",
    modal_gain_: float = 1.0,
    n_mirrors: int = 1,
    incidence_deg: float = 0.0,
) -> float:
    """给定允许的 SNR 相对损失 η,反解**共模**(扣信号型)面形容限。"""
    p = 1.0 if regime == "leakage" else 2.0
    sig_phi = np.sqrt(-2.0 * np.log(1.0 - eta) / p)
    wfe = wl * sig_phi / (2.0 * np.pi * modal_gain_)
    return float(wfe / (2.0 * np.cos(np.deg2rad(incidence_deg)) * np.sqrt(n_mirrors)))
