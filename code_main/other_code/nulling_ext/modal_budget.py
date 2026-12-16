"""
modal_budget.py — 模式叠加误差预算引擎（扩展层）
==================================================

目标
----
把"物理误差源 → 模式系数 → 响应表 → 两类判据 → 容限反解"做成一条**解析**链，
用二阶矩代替 Monte Carlo，使容限计算在工程上可快速、可分配、可追溯。

叠加原理的三个层次（推导与数值核对见 analysis/coupling_two_families.py）
-----------------------------------------------------------------------
(L1) 输入层：任意逐臂 piston/振幅 = 四个正交模式（common, alpha, beta, twist）之和，
     精确线性。8 维状态 z = [p_common, p_alpha, p_beta, p_twist, a_common, …, a_twist]，
     p 为相位模式系数 [rad]（= 2π/λ × e_m·δ），a 为振幅模式系数（= e_m·δa）。
(L2) 场层：暗端口复场对 z 一阶线性，E ≈ E_geo + Σ_m z_m E_m（恒星盘几何泄漏场 E_geo
     相当于"直流偏置"）。
(L3) 强度层（探测器为平方律）：响应 = 常数 + 一阶 + 二阶，
         R(z) ≈ R0 + gᵀz + ½ zᵀHz
     R 取恒星盘总泄漏 S = S₃ + S₄ 或斩波 C = S₃ − S₄（计数/步）。4.10 µm、G2V@5pc 下：
       * H_S 在模式基下**严格对角**（p_α, p_tw, a_α, a_tw；K0：两族严格可加）；g_S ≈ 0；
       * g_C 只有 p_β 分量（与 E_geo 的干涉，一阶）；H_C 对角为零，只有
         (p_α, a_tw)、(p_tw, a_α) 两对交叉块（不定二次型）。

合成规则（"电路式"叠加）
------------------------
* 同一时刻的确定性贡献：**模式系数带符号相加**（相干）  μ(t) = Σ_s μ_s(t)
* 相互独立的随机源：**协方差相加**                      Σ   = Σ_s Σ_s
* 二阶矩闭式（z ~ N(μ, Σ)，逐步独立）：
      E[R]   = R0 + gᵀμ + ½ μᵀHμ + ½ tr(HΣ)
      Var[R] = (g + Hμ)ᵀ Σ (g + Hμ) + ½ tr(HΣHΣ)
  非高斯源（如波束抖动的振幅 ∝ θ²）用其精确的一、二阶矩代入；对 E[R] 仍精确（二阶内），
  对 Var[R] 的 ½tr(HΣHΣ) 项为高斯近似。

两类判据（与 tolerance_paradigms / coupling_* 同口径）
----------------------------------------------------
* 加噪声型   r_leak = ⟨E[ΔS]⟩_t / (2·N_zodi)            ≤ 1   （ΔS = 总泄漏增量）
* 通光（共模）       r_thru = −⟨a_common⟩ / η_max          ≤ 1   （振幅共模等比压低行星信号）
* 扣信号型（随机）   r_var  = max_t Var[C] / Var_photon   ≤ 1   （逐步斩波起伏 vs 光子噪声）
* 扣信号型（相干）   r_bias = rms_t(E[C] − ⟨E[C]⟩_t) / √Var_photon ≤ 1
                    （扣除逐道时间均值 0ω 之后残留的确定性斩波，逐步口径，与行星无关）
                    可选的匹配滤波口径 r_mf：残留偏置在行星模板上的投影 / 投影光子噪声。

时间属性
--------
每个源给出逐步确定性均值序列 μ_s(t)（形状 (n_t, 8)）与逐步独立的随机协方差 Σ_s（8×8）。
阵列系静态量 → μ 为常数（落 0ω）；天球固定的视线偏置 → μ(t) 随自转角变化（1ω/2ω）。

本模块只依赖 ``coupling.py``（恒星盘二次型、模式基、倾斜耦合），预算字典与
``analysis/coupling_common.load_budget`` 的输出同构。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import coupling as cp

__all__ = [
    "STATE_NAMES", "ResponseTable", "Budget",
    "PistonIID", "AmplitudeIID", "StaticModes", "LOSOffset", "LOSJitter", "BeamJitter",
    "planet_chop_template",
]

MODE_NAMES = ("common", "alpha", "beta", "twist")
STATE_NAMES = tuple(f"p_{m}" for m in MODE_NAMES) + tuple(f"a_{m}" for m in MODE_NAMES)
EM = cp.MODES                                   # (4 模式, 4 臂)，行正交归一
MAS = np.pi / 180 / 3600 / 1e3


# ---------------------------------------------------------------------------
# 响应表
# ---------------------------------------------------------------------------
@dataclass
class ResponseTable:
    """逐波长的 (R0, g, H)，R ∈ {S=总泄漏, C=斩波}；单位：计数/步，z 为模式状态。"""
    wl: np.ndarray
    S0: np.ndarray
    gS: np.ndarray
    HS: np.ndarray
    gC: np.ndarray
    HC: np.ndarray
    var_photon: np.ndarray       # 逐步斩波的光子 + 读出方差（理想仪器）
    n_zodi: np.ndarray           # 单路暗输出的黄道光计数/步
    L: float
    q: float
    n_t: int
    eta_max: float = 0.01        # 通光损失判据：允许的行星信号相对损失（默认 1 %）

    @classmethod
    def from_budget(cls, b, L=7.25, q=6.0, n_t=360, h=1e-4):
        """由 load_budget 字典构建。b 需含 wl, H3, H4, n_zodi, n_const, read_var。"""
        wl = np.asarray(b["wl"], float)
        n = wl.size
        gS = np.empty((n, 8)); gC = np.empty((n, 8))
        HS = np.empty((n, 8, 8)); HC = np.empty((n, 8, 8)); S0 = np.empty(n)
        for i in range(n):
            d = cp.disk_derivatives(b["H3"][i], b["H4"][i], h=h)
            gS[i] = d["grad3"] + d["grad4"]; gC[i] = d["gradc"]
            HS[i] = d["hess3"] + d["hess4"]; HC[i] = d["hessc"]
            s3, s4, _ = cp.disk_response(np.ones(4, complex), b["H3"][i], b["H4"][i])
            S0[i] = s3 + s4
        var_ph = S0 + 2 * np.asarray(b["n_const"], float) + 2 * float(np.asarray(b["read_var"]))
        return cls(wl, S0, gS, HS, gC, HC, var_ph, np.asarray(b["n_zodi"], float), L, q, n_t)

    # -- 二阶矩闭式 ----------------------------------------------------------
    @staticmethod
    def _mean(R_g, R_H, mu, Sig):
        """E[R]-R0；mu:(n_wl,n_t,8)，Sig:(n_wl,8,8) -> (n_wl,n_t)。"""
        lin = np.einsum("wk,wtk->wt", R_g, mu)
        quad = 0.5 * np.einsum("wtj,wjk,wtk->wt", mu, R_H, mu)
        tr = 0.5 * np.einsum("wjk,wkj->w", R_H, Sig)[:, None]
        return lin + quad + tr

    @staticmethod
    def _var(R_g, R_H, mu, Sig):
        v = R_g[:, None, :] + np.einsum("wjk,wtk->wtj", R_H, mu)
        a = np.einsum("wtj,wjk,wtk->wt", v, Sig, v)
        HS_ = np.einsum("wij,wjk->wik", R_H, Sig)
        b = 0.5 * np.einsum("wij,wji->w", HS_, HS_)[:, None]
        return a + b

    def evaluate(self, mu, Sig, planet=None):
        """返回各判据比值（逐波长）与中间量。planet：(n_wl,n_t) 行星斩波模板，可选。"""
        # 振幅共模只等比缩放全图（星光与行星同比），不是泄漏噪声：从泄漏判据中剔除，
        # 另以通光损失 r_thru 计（与 coupling_source_mapping 的"只注入差模振幅"同口径）
        gS, HS = self.gS.copy(), self.HS.copy()
        gS[:, 4] = 0.0; HS[:, 4, :] = 0.0; HS[:, :, 4] = 0.0
        dS = self._mean(gS, HS, mu, Sig)                           # 差模总泄漏增量
        mC = self._mean(self.gC, self.HC, mu, Sig)                 # 斩波均值
        vC = self._var(self.gC, self.HC, mu, Sig)                  # 斩波逐步方差
        resid = mC - mC.mean(axis=1, keepdims=True)                # 去 0ω
        out = dict(dS=dS, mC=mC, vC=vC,
                   r_leak=dS.mean(axis=1) / (2 * self.n_zodi),
                   r_var=vC.max(axis=1) / self.var_photon,
                   r_bias=np.sqrt((resid ** 2).mean(axis=1) / self.var_photon),
                   thru_loss=-mu[..., 4].mean(axis=1))              # 行星通光损失 ≈ −a_common
        out["r_thru"] = out["thru_loss"] / self.eta_max
        if planet is not None:
            tau = planet - planet.mean(axis=1, keepdims=True)
            proj = (resid * tau).sum(axis=1)
            noise = np.sqrt(((self.var_photon[:, None] + vC) * tau ** 2).sum(axis=1))
            out["r_mf"] = np.abs(proj) / noise
        return out


# ---------------------------------------------------------------------------
# 误差源：每个源在每个波长上给出 μ_s(t)（n_t,8）与 Σ_s（8,8）
# ---------------------------------------------------------------------------
def _psi(n_t):
    return np.linspace(0.0, 2 * np.pi, n_t, endpoint=False)


@dataclass
class PistonIID:
    """逐臂独立的 piston 残差，逐步独立（σ 为逐臂 RMS，m）；可逐模式给 σ。"""
    sigma: float | np.ndarray

    def moments(self, wl, rt):
        s = np.broadcast_to(np.asarray(self.sigma, float), (4,))
        Sig = np.zeros((8, 8)); Sig[:4, :4] = np.diag((2 * np.pi * s / wl) ** 2)
        return np.zeros((rt.n_t, 8)), Sig


@dataclass
class AmplitudeIID:
    """逐臂独立的相对振幅失配，逐步独立（逐臂 RMS，可逐模式给）。"""
    sigma: float | np.ndarray

    def moments(self, wl, rt):
        s = np.broadcast_to(np.asarray(self.sigma, float), (4,))
        Sig = np.zeros((8, 8)); Sig[4:, 4:] = np.diag(s ** 2)
        return np.zeros((rt.n_t, 8)), Sig


@dataclass
class StaticModes:
    """阵列系静态的模式偏置：piston 模式系数 [m]（e_m·δ）与振幅模式系数。"""
    piston_m: np.ndarray = field(default_factory=lambda: np.zeros(4))
    amp: np.ndarray = field(default_factory=lambda: np.zeros(4))

    def moments(self, wl, rt):
        z = np.concatenate([2 * np.pi * np.asarray(self.piston_m, float) / wl,
                            np.asarray(self.amp, float)])
        return np.broadcast_to(z, (rt.n_t, 8)).copy(), np.zeros((8, 8))


@dataclass
class LOSOffset:
    """视线偏置（M1/P1）：δ_k = x_k α₀ + y_k β₀ ⇒ p_α = k·2Lα₀，p_β = k·2qLβ₀。

    frame='array'：(alpha0, beta0) [rad] 固定在阵列系（0ω）；
    frame='sky'  ：幅度 delta [rad]、位置角 pa [rad] 固定在天球，阵列系中
                   α₀(φ) = Δcos(φ+PA)、β₀(φ) = Δsin(φ+PA)（T1）。
    tracker：None / 'A'（跟踪器测三基线：α、β 相位被补偿，残差 ×rej）/
             'B'（零深型估计器：只补偿 α，β 原样保留）。
    """
    alpha0: float = 0.0
    beta0: float = 0.0
    delta: float = 0.0
    pa: float = 0.0
    frame: str = "array"
    tracker: str | None = None
    rej: float = 2.8e-5          # |1−H(f_rot)| ≈ f_rot/f_c（f_c = 1 Hz）

    def moments(self, wl, rt):
        if self.frame == "sky":
            ph = _psi(rt.n_t) + self.pa
            a0, b0 = self.delta * np.cos(ph), self.delta * np.sin(ph)
        else:
            a0 = np.full(rt.n_t, self.alpha0); b0 = np.full(rt.n_t, self.beta0)
        k = 2 * np.pi / wl
        fa = fb = 1.0
        if self.tracker == "A":
            fa = fb = self.rej
        elif self.tracker == "B":
            fa = self.rej
        mu = np.zeros((rt.n_t, 8))
        mu[:, 1] = fa * k * 2 * rt.L * a0
        mu[:, 2] = fb * k * 2 * rt.q * rt.L * b0
        return mu, np.zeros((8, 8))


@dataclass
class LOSJitter:
    """逐步独立、各向同性的视线抖动（逐轴 RMS sigma [rad]），不经跟踪器补偿。"""
    sigma: float

    def moments(self, wl, rt):
        k = 2 * np.pi / wl
        Sig = np.zeros((8, 8))
        Sig[1, 1] = (k * 2 * rt.L * self.sigma) ** 2
        Sig[2, 2] = (k * 2 * rt.q * rt.L * self.sigma) ** 2
        return np.zeros((rt.n_t, 8)), Sig


@dataclass
class BeamJitter:
    """单孔径波束抖动（M2/M3/K2）：θ_k ~ N(θ0_k, σ²I₂) 逐臂、逐步独立。

    振幅：|c| ≈ 1 − κ t²，t = πD|θ|/λ（W 圆对称，κ = ⟨ρ²⟩_W/4，默认 0.0996）；
    相位：杠杆臂 φ_k = (2π/λ) θ_k·ℓ_k（指向镜转轴偏心或模场偏心），lever (4,2) [m]。
    矩由对 θ 的抽样精确给出（不经光学积分，毫秒级）；振幅的非高斯性保留在一、二阶矩中。
    """
    sigma: float
    D: float = 4.0
    kappa: float = 0.0996
    theta0: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))
    lever: np.ndarray = field(default_factory=lambda: np.zeros((4, 2)))
    n_draw: int = 20000
    seed: int = 7

    def _draws(self):
        rng = np.random.default_rng(self.seed)
        return np.asarray(self.theta0, float)[None] + self.sigma * rng.standard_normal((self.n_draw, 4, 2))

    def moments(self, wl, rt):
        th = self._draws()
        t2 = (np.pi * self.D / wl) ** 2 * (th ** 2).sum(axis=-1)          # (n,4)
        da = -self.kappa * t2
        phi = 2 * np.pi / wl * (th * np.asarray(self.lever, float)[None]).sum(axis=-1)
        z = np.concatenate([phi @ EM.T, da @ EM.T], axis=1)               # (n,8)
        mu = z.mean(axis=0)
        Sig = np.cov(z.T)
        return np.broadcast_to(mu, (rt.n_t, 8)).copy(), Sig


# ---------------------------------------------------------------------------
# 预算：叠加 + 判据 + 反解
# ---------------------------------------------------------------------------
class Budget:
    """把若干源叠加（系数相加、协方差相加），在响应表上评估两类判据。"""

    def __init__(self, rt: ResponseTable, sources=()):
        self.rt = rt
        self.sources = list(sources)

    def moments(self, sources=None):
        srcs = self.sources if sources is None else sources
        n_w, n_t = self.rt.wl.size, self.rt.n_t
        mu = np.zeros((n_w, n_t, 8)); Sig = np.zeros((n_w, 8, 8))
        for s in srcs:
            for i, w in enumerate(self.rt.wl):
                m_i, S_i = s.moments(w, self.rt)
                mu[i] += m_i; Sig[i] += S_i
        return mu, Sig

    def evaluate(self, sources=None, planet=None):
        mu, Sig = self.moments(sources)
        return self.rt.evaluate(mu, Sig, planet=planet)

    def solve_scale(self, make_source, criterion, target=1.0, lo=1e-4, hi=1e4, others=(),
                    planet=None, reduce="max", it=60):
        """对单参数源族 make_source(x) 求 max_λ criterion = target 的 x（对数二分）。

        others：同时存在的其他源（联合求解）；reduce='max' 取最严谱道。
        返回 (x_tol, 逐波长的判据曲线 at x_tol)。若 hi 处仍未超标，返回 np.inf。
        """
        def f(x):
            r = self.evaluate([make_source(x), *others], planet=planet)[criterion]
            return (r.max() if reduce == "max" else r), r
        if f(hi)[0] < target:
            return np.inf, f(hi)[1]
        a, b = np.log(lo), np.log(hi)
        for _ in range(it):
            m = 0.5 * (a + b)
            if f(np.exp(m))[0] > target:
                b = m
            else:
                a = m
        x = float(np.exp(0.5 * (a + b)))
        return x, f(x)[1]


def planet_chop_template(b, rt: ResponseTable, sep_mas=100.0, pa_deg=45.0):
    """理想仪器下的行星斩波计数模板 (n_wl, n_t)，自转约定同 coupling_common.planet_basis。"""
    psi = _psi(rt.n_t)
    ang = np.deg2rad(pa_deg) - psi
    a_p, b_p = sep_mas * np.cos(ang) * MAS, sep_mas * np.sin(ang) * MAS
    out = np.empty((rt.wl.size, rt.n_t))
    for i, w in enumerate(rt.wl):
        G = cp.geo_basis(a_p, b_p, w, rt.L, rt.q)
        t3, t4, ch = cp.onaxis_exact(G)
        out[i] = np.asarray(b["n_planet"])[i] * ch
    return out
