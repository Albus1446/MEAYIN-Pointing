"""
pointing_error.py — 指向误差(pointing error)误差轴
====================================================

为什么需要这个模块
------------------
两条线索在此汇合。

**(1) 论文自己声明的缺口。** ``paper/tolerance_norm.tex:379``(§3.4「适用边界」):

    "\\eqnref{eq:ck} 要求误差可表示为**逐臂的单一复标量**。本文的三个轴满足该
     条件。孔径内变化的波前误差(镜面面形)、**改变孔径方向响应的指向抖动**、
     以及需矢量描述的偏振误差不满足,须对 \\eqnref{eq:ck} 作相应推广……
     其建模留待后续工作。"

``surface_error.py`` 已经推翻了该断言中「镜面面形」那一项(模态滤波把孔径内
波前塌缩成一个复标量)。本模块推翻「指向抖动」那一项,机制**不同**且更简单。

**(2) Bracewell 1978 的两条原始论断。** 旋转红外干涉仪方案的首篇论文
*(Bracewell R.N., 1978, Nature 274, 780)* 已经讨论过指向误差,给出两条**启发式**
结论,但都没有推导:

  (a) *"Stability of 1 arc ms, or about the angular diameter of the star, should be
      achievable using a massive rotating body in space."* —— 指向稳定度 ≈ 恒星角直径;
  (b) *"In the presence of pointing error the star power will vary but not in the same
      way as the planetary signal … the 4ω content … is distinctly enhanced …
      Hence singling out the 4ω component allows us to relax the pointing accuracy."*
      —— 星光泄露与行星信号的**旋转谐波结构不同**,选取高次谐波可放松指向精度。

本模块把这两条启发式结论化为可推导、可反解的容限:(a) 对应 ``boresight``
路径在 full 判据下的数值(见 ``analysis/pointing_tolerance.py``),(b) 对应
``harmonic_content``。

核心结论:指向误差是**两个**误差轴,且分别落进两类判据
-------------------------------------------------------
"指向"在工程上是一个词,在物理上是两件事。二者都能写成逐臂复标量 $c_k$,
因此论文 Eq.(ck) 的框架**无需推广即可容纳指向误差**——但它们落进论文
§3.3 二分法的**不同**一侧,这是该二分法最强的一次非平凡检验:

==========================  ===============================  =====================
路径                        $c_k$ 的形式                     归类
==========================  ===============================  =====================
**阵列视线偏置**            $c_k=e^{i2\\pi(x_k\\alpha_0+y_k\\beta_0)/\\lambda}$   纯差模 → **加噪声型**
(array boresight offset)    单位模;等效 piston 图样
--------------------------  -------------------------------  ---------------------
**单孔径波束抖动**          $c_k=\\hat W(\\theta_k/\\lambda)$  共模 → **扣信号型**
(per-collector beam         实标量;模态重叠积分             差模 → **加噪声型**
 pointing jitter)
==========================  ===============================  =====================

推导链
------
**(P1) 阵列视线偏置 —— 严格等价于一组 piston。**
整个编队的消零轴偏离恒星 $(\\alpha_0,\\beta_0)$,等价于源方向整体平移。代入
``transmission.perturbed_transmission`` 的几何相位 $2\\pi(x_k\\alpha+y_k\\beta)/\\lambda$:

    2π[x_k(α+α₀) + y_k(β+β₀)]/λ = 2π(x_kα+y_kβ)/λ + 2π·δ_k/λ,
    δ_k ≡ x_k α₀ + y_k β₀ .                                              (P1)

即视线偏置**精确**等于一组确定性 piston,无需任何近似。``tests/test_pointing.py``
以「平移恒星盘网格」与「注入 (P1) 的 piston」逐点比对锁死这一等价性(rtol 1e-12)。
由 $\\sum_k x_k=\\sum_k y_k=0$ 得 $\\sum_k \\delta_k = 0$:视线偏置是**零共模的纯差模误差**。

**(P2) 视线偏置的各向异性。** 理想透射图 $T_3=\\sin^2 u\\,\\cos^2(w-\\pi/4)$ 只在
$u=2\\pi L\\alpha/\\lambda$ 上取零。故沿**消零基线**方向($\\alpha$)的偏置抬高轴上泄露

    ΔT₃ ≈ (2πLα₀/λ)² / 2 ,                                               (P2)

而沿**成像基线**方向($\\beta$)的偏置只改变 $\\cos^2(w\\mp\\pi/4)$ 的相位、**一阶不抬高
泄露**。消零是一条「零线」而非「零点」——这使指向容限强烈各向异性,
是一条可直接写进指标的结构性结论。

**(P3) 图样因子:视线偏置比同 RMS 的随机 piston 危险 2 倍。**
把 (P1) 的图样 $\\delta_k=L\\alpha_0(+1,+1,-1,-1)$ 代入合束式 (Eq.combiner) 一阶展开:

    w₃ = ½[i(φ₀−φ₃) − (φ₁−φ₂)] = p(i−1),   p ≡ 2πLα₀/λ
    ⇒ T₃ = |w₃|²/4 = p²/2 ,

而同 RMS $\\sigma=L\\alpha_0$ 的**独立随机** piston 给 $\\langle T_3\\rangle=\\sigma$ 项的
$p^2/4$。比值 **2**:视线偏置恰好完全落在合束器最敏感的反对称模上。
因此不能把既有 piston 容限直接当作指向容限,必须除以 $\\sqrt2$:

    α₀,tol = σ_δ,tol / (√2 · L) .                                        (P3)

**(P4) 单孔径波束抖动 —— 模态重叠积分。**
各采集器自身光轴倾斜 $\\theta_k$ 时,注入单模波导的场是倾斜波前与基模的重叠积分
(与 ``surface_error.py`` 的 (S1) 同一机制,只是相位屏取纯倾斜):

    φ_k(r) = (2π/λ) θ_k·r = t_k ρ cos ψ ,   t_k ≡ πDθ_k/λ
    c_k = Σ_pix W(r) e^{iφ_k(r)} = Ŵ(θ_k/λ) .                            (P4)

$W$ 圆对称 ⇒ $c_k$ **实**且只依赖 $|\\theta_k|$ ⇒ 波束抖动**不产生等效 piston**,
只产生振幅损失。这是它与 (P1) 的根本区别:视线偏置移动零点,波束抖动只衰减。

**(P5) 小角极限与色散。** 展开 (P4):

    c(θ) ≈ 1 − κ t² ,   κ ≡ ⟨ρ²⟩_W / 4 ,   t = πDθ/λ                    (P5)

$\\kappa$ 由模态权重决定(高斯基模 $w/a=0.8921$ 时 $\\langle\\rho^2\\rangle_W=0.398$,
$\\kappa=0.0996$)。**关键:损失 ∝ (θD/λ)² 含 $\\lambda^{-2}$,是色散的**——这使波束
抖动的共模成分不是简单的灰度衰减,而会把行星谱整体**倾斜**,进而偏置反演出的
$T_{\\rm eff}$ 与 $R_p$。该色散是 §「科学结果影响」一节的物理来源。

**(P6) 共模--差模分解与两个判据。** 令 $\\theta_{k,x},\\theta_{k,y}\\sim N(0,\\sigma_\\theta^2)$
(逐轴 RMS),则 $\\theta_k^2=\\theta_{k,x}^2+\\theta_{k,y}^2\\sim\\sigma_\\theta^2\\chi_2^2$:

    共模:  |c̄|² ≈ 1 − 4κ (πD/λ)² σ_θ²        → 扣信号型,SNR 相对损失判据
    差模:  σ_A ≡ std(c_k) = 2κ (πD/λ)² σ_θ²   → 加噪声型,光子极限判据      (P6)

差模用了 $\\mathrm{var}(\\chi_2^2)=4$。注意 $\\sigma_A\\propto\\sigma_\\theta^2$ ⇒ 泄露
$\\propto\\sigma_A^2\\propto\\sigma_\\theta^4$:**四次标度**,与面形误差 fringe-referenced
方案 (S4) 同构,原因相同(误差只经由 $|c|$ 进入)。

参考
----
Bracewell  : Bracewell R.N. 1978, Nature 274, 780
Matter     : Matter A. et al. 2013, MNRAS (arXiv:1305.6459)
LIFE-II    : Dannert F. et al. 2022, A&A 664, A22
Shaklan    : Shaklan S. & Roddier F. 1988, Appl. Opt. 27, 2334(最佳耦合 w/a)
"""

from __future__ import annotations

import numpy as np

from .surface_error import coupling_coefficient, make_pupil, mode_weight

__all__ = [
    "MAS_TO_RAD",
    "RAD_TO_MAS",
    "boresight_equivalent_pistons",
    "boresight_pattern_factor",
    "boresight_leakage_smallangle",
    "boresight_tolerance_from_piston_tol",
    "rotating_boresight_pistons",
    "BeamPointingModel",
    "harmonic_content",
]

MAS_TO_RAD = np.pi / 180.0 / 3600.0 / 1e3
RAD_TO_MAS = 1.0 / MAS_TO_RAD

# (P3) 的图样因子:视线偏置的 piston 图样落在合束器最敏感的反对称模上,
# 泄露是同 RMS 独立随机 piston 的 BORESIGHT_PATTERN_FACTOR 倍。
BORESIGHT_PATTERN_FACTOR = 2.0


# ---------------------------------------------------------------------------
# 1. 阵列视线偏置 (array boresight offset)  —— (P1)-(P3)
# ---------------------------------------------------------------------------

def _collector_xy(L, q):
    """采集器坐标,与内核 :223-224 / transmission.py 逐字一致。"""
    x = np.array([L, L, -L, -L], dtype=float)
    y = np.array([q * L, -q * L, -q * L, q * L], dtype=float)
    return x, y


def boresight_equivalent_pistons(alpha0, beta0, L, q):
    """(P1):视线偏置 (alpha0, beta0) [rad] -> 等效 piston (4,) [m]。

    δ_k = x_k·α₀ + y_k·β₀ 。该式**精确**(非近似):把它喂给
    ``perturbed_transmission(..., pistons=δ)`` 与把源方向整体平移 (α₀,β₀)
    给出逐点相同的透射率,由 ``tests/test_pointing.py`` 锁死。

    Notes
    -----
    Σ_k δ_k = 0 ——视线偏置是零共模的纯差模误差,故**只走加噪声型判据**。
    """
    x, y = _collector_xy(L, q)
    return x * float(alpha0) + y * float(beta0)


def boresight_pattern_factor():
    """(P3):视线偏置 piston 图样 / 同 RMS 随机 piston 的泄露比 = 2。"""
    return BORESIGHT_PATTERN_FACTOR


def boresight_leakage_smallangle(alpha0, L, wl):
    """(P2):沿消零基线方向偏置 α₀ 的轴上泄露 ΔT₃ ≈ (2πLα₀/λ)²/2。"""
    p = 2.0 * np.pi * float(L) * np.asarray(alpha0, dtype=float) / float(wl)
    return p**2 / 2.0


def boresight_tolerance_from_piston_tol(piston_tol_m, L):
    """(P3):由既有 piston 容限换算视线偏置容限 [rad]。

    α₀,tol = σ_δ,tol / (√2 · L)。这是**第三条交叉验证路线**——与直接数值反解
    (``analysis/pointing_tolerance.py``)以及 (P2) 的解析式互校,思路同
    ``surface_error`` 的三路线交叉(STUDY.md 第十部分 10.4)。
    """
    return float(piston_tol_m) / (np.sqrt(BORESIGHT_PATTERN_FACTOR) * float(L))


def rotating_boresight_pistons(offset_rad, pa_rad, phi, L, q):
    """自转过程中的等效 piston 序列,形状 (n_phi, 4)。

    固定在**天球**上的视线偏置(如恒定姿态偏差),在阵列自转中被投影到消零/成像
    两个基线方向上:

        α₀(φ) = Δ·cos(φ + pa) ,   β₀(φ) = Δ·sin(φ + pa)

    因此 (P2) 给出的泄露 ∝ cos²(φ+pa) = [1+cos 2(φ+pa)]/2 —— **严格只含 DC 与
    2ω**。这正是 Bracewell 1978 所述"星光随指向误差变化的方式与行星信号不同"
    的解析根源;定量的谐波对比见 ``harmonic_content``。

    Notes
    -----
    旋转方向的符号约定只把谐波整体平移一个相位,不改变各次谐波的**幅度**,
    故本函数与内核 ``rotate_points`` 的 −φ 约定之间的差异不影响谐波结论;
    为使星与行星的对比自洽,``harmonic_content`` 对两者使用同一约定。
    """
    phi = np.asarray(phi, dtype=float)
    a0 = float(offset_rad) * np.cos(phi + float(pa_rad))
    b0 = float(offset_rad) * np.sin(phi + float(pa_rad))
    x, y = _collector_xy(L, q)
    return a0[:, None] * x[None, :] + b0[:, None] * y[None, :]


# ---------------------------------------------------------------------------
# 2. 单孔径波束抖动 (per-collector beam pointing)  —— (P4)-(P6)
# ---------------------------------------------------------------------------

class BeamPointingModel:
    """把单孔径指向抖动映射成内核可消费的逐臂 ``amps``。

    用法::

        m = BeamPointingModel(ngrid=96)
        amps = m.draw(sigma_theta=5e-9, wl=4.1e-6, D=4.0, rng=rng)   # sigma 单位 rad
        t3, t4 = perturbed_transmission(a, b, wl, L, q, amps=amps)

    ``sigma_theta`` 约定
    --------------------
    **逐轴 RMS**(ADCS 指标的常用写法):θ_x, θ_y ~ N(0, σ²) 独立,径向误差
    θ = hypot(θ_x, θ_y) 的 RMS 为 √2·σ。若手上的指标是径向 RMS,先除以 √2。
    """

    def __init__(self, ngrid: int = 96, obscuration: float = 0.0,
                 w_over_a: float = 0.8921):
        rho, theta, mask = make_pupil(ngrid, obscuration)
        self.ngrid = int(ngrid)
        self.w_over_a = float(w_over_a)
        self.W = mode_weight(rho, mask, w_over_a)
        # 归一化光瞳坐标沿倾斜方向的投影;W 圆对称,故取 x 轴不失一般性
        self._rho_x = (rho * np.cos(theta))[mask]
        self._rho2 = float(np.sum(self.W * (rho[mask] ** 2)))

    # -- 解析系数 ---------------------------------------------------------
    @property
    def rho2_weighted(self) -> float:
        """⟨ρ²⟩_W:模态权重下的归一化光瞳二阶矩。"""
        return self._rho2

    @property
    def kappa(self) -> float:
        """(P5) 的 κ = ⟨ρ²⟩_W / 4。"""
        return self._rho2 / 4.0

    def tilt_parameter(self, theta_rad, wl, D):
        """无量纲倾斜 t = πDθ/λ。θ = λ/D 时 t = π。"""
        return np.pi * float(D) * np.asarray(theta_rad, dtype=float) / float(wl)

    # -- 耦合系数 ---------------------------------------------------------
    def coupling(self, theta_rad, wl, D):
        """(P4):倾斜 θ 的模态耦合复标量 c(θ)(圆对称 W 下为实数)。"""
        t = self.tilt_parameter(theta_rad, wl, D)
        t = np.atleast_1d(t)
        out = np.array([coupling_coefficient(ti * self._rho_x, self.W) for ti in t])
        return out if out.size > 1 else out[0]

    def coupling_smallangle(self, theta_rad, wl, D):
        """(P5):小角闭式 c ≈ 1 − κ t²。"""
        t = self.tilt_parameter(theta_rad, wl, D)
        return 1.0 - self.kappa * t**2

    def coupling_fast(self, theta_rad, wl, D, t_max: float = 6.0, n_tab: int = 1201):
        """向量化的 c(θ),由预表 + 线性插值给出。

        $c$ 只依赖无量纲倾斜 $t=\\pi D\\theta/\\lambda$,故可一次性建表复用。
        MC 扫描中逐点调用 ``coupling`` 会重复计算同一个重叠积分:建表把
        4 个采集器 × 31 波长 × 数百次抽样的耗时从分钟级降到毫秒级。
        表的精度由 ``tests/test_pointing.py`` 对照精确积分校验。

        t 超出 ``t_max``(默认 6,对应 ≈1.9λ/D)时按表端值截断——这已远出
        任何可用的指向范围,仅用于避免外插发散。
        """
        if getattr(self, "_tab_t", None) is None or self._tab_t[-1] != t_max:
            tt = np.linspace(0.0, float(t_max), int(n_tab))
            self._tab_t = tt
            self._tab_c = np.array(
                [float(np.real(coupling_coefficient(t * self._rho_x, self.W))) for t in tt]
            )
        t = np.abs(self.tilt_parameter(theta_rad, wl, D))
        return np.interp(t, self._tab_t, self._tab_c)

    # -- 统计量的闭式 -----------------------------------------------------
    def common_mode_amplitude(self, sigma_theta, wl, D):
        """(P6) 共模:|c̄| ≈ 1 − 2κ(πD/λ)²σ_θ²(逐轴 σ,θ² 取 2 自由度均值)。"""
        s = np.pi * float(D) * np.asarray(sigma_theta, dtype=float) / float(wl)
        return 1.0 - 2.0 * self.kappa * s**2

    def diff_amplitude_rms(self, sigma_theta, wl, D):
        """(P6) 差模:σ_A = std(c_k) = 2κ(πD/λ)²σ_θ²,用 var(χ²₂)=4。"""
        s = np.pi * float(D) * np.asarray(sigma_theta, dtype=float) / float(wl)
        return 2.0 * self.kappa * s**2

    def tolerance_from_amp_tol(self, amp_tol, wl, D):
        """由既有**振幅轴**容限 σ_A 反解逐轴指向抖动容限 [rad]。

        (P6) 反解:σ_θ = sqrt( σ_A / (2κ(πD/λ)²) )。
        这是波束抖动轴的**闭式交叉验证路线**:与 MC 反解互校,
        并使新轴与论文表 2 既有的 0.200% 振幅容限直接挂钩。
        """
        s2 = (np.pi * float(D) / float(wl)) ** 2
        return float(np.sqrt(float(amp_tol) / (2.0 * self.kappa * s2)))

    # -- 抽样 -------------------------------------------------------------
    def draw(self, sigma_theta, wl, D, rng, mode: str = "independent"):
        """抽一组逐臂 ``amps``。

        mode
        ----
        ``"independent"``  四臂独立抖动(默认;同时产生共模与差模成分)
        ``"common"``       四臂同向抖动(纯共模,检验扣信号型判据)
        ``"differential"`` 四臂抖动去共模后重标定(纯差模,检验加噪声型判据)
        """
        rng = np.random.default_rng() if rng is None else rng
        tx = rng.normal(0.0, float(sigma_theta), 4)
        ty = rng.normal(0.0, float(sigma_theta), 4)
        if mode == "common":
            tx[:] = tx[0]
            ty[:] = ty[0]
        elif mode == "differential":
            tx = tx - tx.mean()
            ty = ty - ty.mean()
        elif mode != "independent":
            raise ValueError("mode 必须是 independent / common / differential。")
        th = np.hypot(tx, ty)
        return np.array([float(np.real(self.coupling(t, wl, D))) for t in th])

    def decompose(self, sigma_theta, wl, D, rng, ndraw: int = 400):
        """MC 测共模/差模两成分,并与 (P6) 闭式对照。"""
        rng = np.random.default_rng() if rng is None else rng
        cbar, vard = [], []
        for _ in range(int(ndraw)):
            c = self.draw(sigma_theta, wl, D, rng, mode="independent")
            cbar.append(c.mean())
            vard.append(c.var())
        cbar = np.asarray(cbar)
        return dict(
            common_abs2_mc=float((cbar**2).mean()),
            common_abs2_closed=float(self.common_mode_amplitude(sigma_theta, wl, D) ** 2),
            diff_rms_mc=float(np.sqrt(np.mean(vard))),
            diff_rms_closed=float(self.diff_amplitude_rms(sigma_theta, wl, D)),
        )


# ---------------------------------------------------------------------------
# 3. 旋转谐波分析 —— Bracewell 1978 的 4ω 论证
# ---------------------------------------------------------------------------

def harmonic_content(series, n_harm: int = 12):
    """单边谐波幅度谱。

    Parameters
    ----------
    series : (n_phi,) array
        一个完整自转周期上的等间隔时序。
    n_harm : int
        返回 0..n_harm 次谐波。

    Returns
    -------
    dict: ``amp``(0..n_harm 次谐波幅度)、``frac``(各次谐波占**交流**总功率的
    份额,即剔除 DC 后归一化)、``power``(幅度平方)。

    用途
    ----
    Bracewell 1978 指出星光泄露与行星信号的旋转谐波结构不同。本函数用于定量
    比较二者:见 ``analysis/pointing_tolerance.py`` 的 ``harmonic_rejection``。
    """
    y = np.asarray(series, dtype=float)
    n = y.size
    spec = np.fft.rfft(y) / n
    amp = np.abs(spec)
    amp[1:] *= 2.0                      # 单边谱
    k = min(int(n_harm), amp.size - 1)
    amp = amp[: k + 1]
    ac = amp[1:]
    tot = float((ac**2).sum())
    frac = (ac**2) / tot if tot > 0 else np.zeros_like(ac)
    return dict(amp=amp, power=amp**2, frac=np.concatenate([[0.0], frac]))
