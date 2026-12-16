"""
noise_budget.py — 完整噪声预算(扩展层)
========================================

内核 ``nulling_main_indep.py`` 的 HCDM(:784-836)只统计三项天体物理噪声:
几何星光泄漏、本地黄道光、外黄道尘。**仪器热背景、探测器暗电流、读出噪声
完全缺失** —— 全文 grep ``emissivity`` / ``dark`` / ``readout`` 均无命中。

这直接导致缺陷 B.2:
``analysis/temp_tolerance.py`` 逐温度设置 ``cfg["instrument"]["temperature"]``,
但内核从不读取该字段,五次扫描给出**完全相同**的 SNR,得到的"热容忍度"恒等于
温度网格的最大值,是无意义的数字 —— 且它**不会报错**,只会安静地给出看似合理的结果。

两篇论文都指出这几项不可忽略:

  * LIFE-II Table A.2 (p18): 探测器热背景 1.1e-3、暗电流 1.5e-2 ph/s,
    与恒星几何泄漏 5.7e-2 ph/s **同量级**。
  * Laugier §3.2 (p2): "The **thermal light from the sky and warm optical train
    are dominating the leakage light** and produce photon noise. Readout noise is
    also a limitation at the higher spectral resolution."

内核只读,故本模块在扩展层重算完整预算:复用内核的 ``black_body`` 与 OSM 输出,
用扩展层的 ``transmission.perturbed_transmission`` 计算透射,再补上缺失项。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kernel import get_kernel
from .transmission import perturbed_transmission

__all__ = ["InstrumentNoiseConfig", "instrument_photon_rates", "full_budget"]


# ---------------------------------------------------------------------------
# 仪器噪声参数
# ---------------------------------------------------------------------------

@dataclass
class InstrumentNoiseConfig:
    """仪器侧噪声参数。默认值取自 LIFE-II Table A.1/A.2 (p17-18)。

    Attributes
    ----------
    temperature_k
        光学系统物理温度(K)。LIFE-II Fig.A.1 (p18) 用 T = 11 K 作参考;
        此处默认 50 K 以对齐 ``tolerance_core.make_config`` 中原有的意图值。
    emissivity
        光学列的有效发射率(无量纲)。
    dark_current
        探测器暗电流(e⁻ / px / s)。LIFE-II Fig.A.1 (p18) 参考值 1e-4。
    read_noise
        单次读出噪声(e⁻ rms)。Laugier §3.2 (p2) 指出高光谱分辨率下成为限制。
    pixels_per_bin
        每个光谱通道占用的像素数。LIFE-II App.A.1 (p16): "a spectral sampling of
        **2.2 pixels per wavelength channel**"(JWST/MIRI 25 μm pixel pitch)。
    n_reads
        整个积分期间的读出次数。None 时取旋转采样步数 ``phi_n``。
    single_mode_etendue
        True 时热背景的接收 étendue 取 AΩ = λ²(单模光纤耦合)。
        依据 LIFE-II §2.3.1 (p6): "we assume the light will be coupled into
        single-mode fibers"。
    """

    temperature_k: float = 50.0
    emissivity: float = 0.1
    dark_current: float = 1.0e-4
    read_noise: float = 10.0
    pixels_per_bin: float = 2.2
    n_reads: int | None = None
    single_mode_etendue: bool = True

    @classmethod
    def from_config(cls, cfg: dict) -> "InstrumentNoiseConfig":
        """从 pipeline 的 YAML 配置 ``config["instrument"]`` 构造。"""
        inst = (cfg or {}).get("instrument", {}) or {}
        defaults = cls()
        return cls(
            temperature_k=float(inst.get("temperature", defaults.temperature_k)),
            emissivity=float(inst.get("emissivity", defaults.emissivity)),
            dark_current=float(inst.get("dark_current", defaults.dark_current)),
            read_noise=float(inst.get("read_noise", defaults.read_noise)),
            pixels_per_bin=float(inst.get("pixels_per_bin", defaults.pixels_per_bin)),
            n_reads=inst.get("n_reads", defaults.n_reads),
            single_mode_etendue=bool(
                inst.get("single_mode_etendue", defaults.single_mode_etendue)
            ),
        )


# ---------------------------------------------------------------------------
# 仪器侧光子率
# ---------------------------------------------------------------------------

def instrument_photon_rates(wl_bins, wl_widths, noise_cfg, quantum_eff=0.7):
    """逐波长的仪器热背景与暗电流光子率(ph / s / bin)。

    热背景
    ------
    单模耦合下 AΩ = λ²,故

        n_therm(λ) = ε · B_photon(λ, T) · Δλ · λ² · η_QE

    其中 ``B_photon·Δλ`` 由内核 ``black_body(mode="wavelength", ...)`` 给出,
    单位 ph s⁻¹ m⁻² sr⁻¹。

    注意此处只乘量子效率 ``η_QE`` 而**不**乘整机透过率 ``η_t``:光学列自身的热辐射
    产生于透过率链之后,不应再被 η_t 衰减。这是偏保守(偏大)的选择。

    暗电流
    ------
        n_dark = I_D · n_px            [LIFE-II Fig.A.1 (p18)]
    """
    kernel = get_kernel()
    wl_bins = np.asarray(wl_bins, dtype=float)
    wl_widths = np.asarray(wl_widths, dtype=float)

    if noise_cfg.temperature_k <= 0.0 or noise_cfg.emissivity <= 0.0:
        n_therm = np.zeros_like(wl_bins)
    else:
        radiance = kernel.black_body(
            "wavelength", wl_bins, wl_widths, noise_cfg.temperature_k
        )  # ph s^-1 m^-2 sr^-1
        etendue = wl_bins**2 if noise_cfg.single_mode_etendue else 1.0
        n_therm = noise_cfg.emissivity * radiance * etendue * quantum_eff

    n_dark = np.full_like(
        wl_bins, noise_cfg.dark_current * noise_cfg.pixels_per_bin
    )
    return n_therm, n_dark


# ---------------------------------------------------------------------------
# 完整预算
# ---------------------------------------------------------------------------

def full_budget(
    hub,
    integration_time=None,
    pistons=None,
    amps=None,
    eps_x=None,
    dphi_x=None,
    U=None,
    noise_cfg=None,
    phi_n=360,
):
    """重算逐波长信号/噪声/SNR,含内核缺失的仪器噪声项。

    结构对照内核 HCDM :784-836,增补三项(热背景/暗电流/读出),并把误差轴
    从 piston 一个扩展到全部(见 ``transmission.perturbed_transmission``)。

    Parameters
    ----------
    hub
        已执行过 OSM(必要时含 HCSCM)的内核 ``DataHub``。
    integration_time
        积分时间(s)。None 时从 ``hcscm.integration_time`` 读取。
    pistons, amps, eps_x, dphi_x, U
        误差轴,语义见 ``transmission.perturbed_transmission``。
    noise_cfg
        ``InstrumentNoiseConfig``。None 时从 ``hub["config"]`` 构造。

    Returns
    -------
    dict,含逐波长分量、``snr_spec``、``snr_total``、以及噪声区制判定 ``regime``。

    区制判定的意义
    --------------
    Matter §5.1 (p7, Eq.24/25) 指出串扰对 SNR 的标度律在两个区制下**不同**:

        泄漏受限:  SNR ∝ (ε − ε')
        背景受限:  SNR ∝ (ε − ε')²

    而 Laugier Fig.4 (p5) 显示区制随目标星等切换(AT 在 L'≈3-4,UT 在 6-7)。
    两者交叉的推论:**串扰容忍度必须按目标亮度分档给,不能给全局值**。
    """
    bus = hub.get("osm.bus")
    wl_bins = bus.data.inst["wl_bins"]
    wl_widths = bus.data.inst["wl_bin_widths"]
    area = bus.data.inst["telescope_area"]
    eff_tot = bus.data.inst["eff_tot"]
    L = bus.data.inst["bl"] / 2.0
    q = bus.data.options.array.get("ratio", 6.0)
    image_size = bus.data.options.other["image_size"]

    if integration_time is None:
        integration_time = hub.get("hcscm.integration_time")
    if noise_cfg is None:
        cfg = hub.get("config") if hub.has("config") else {}
        noise_cfg = InstrumentNoiseConfig.from_config(cfg)

    map_lz = hub.get("osm.map_lz")
    map_ez = hub.get("osm.map_ez")
    map_star = hub.get("osm.map_star")
    planet_fgamma = hub.get("osm.planet_fgamma")

    hfov = bus.data.inst["hfov"]
    rs_rad = bus.data.single["Rs_rad"]
    n_star = bus.data.single["image_size_star"]

    kw = dict(pistons=pistons, amps=amps, eps_x=eps_x, dphi_x=dphi_x, U=U)

    # --- 视场内背景(本地黄道 + 外黄道) -----------------------------------
    lz3 = np.zeros(len(wl_bins))
    ez3 = np.zeros(len(wl_bins))
    sl3 = np.zeros(len(wl_bins))

    xs = np.linspace(-rs_rad, rs_rad, n_star)
    alpha_s, beta_s = np.meshgrid(xs, xs)

    for i, wl in enumerate(wl_bins):
        grid = np.linspace(-hfov[i], hfov[i], image_size)
        alpha_f, beta_f = np.meshgrid(grid, grid)
        t3_field, _ = perturbed_transmission(alpha_f, beta_f, wl, L, q, **kw)
        lz3[i] = (map_lz[i] * t3_field).sum() * area * wl_widths[i]
        ez3[i] = (map_ez[i] * t3_field).sum() * area * wl_widths[i]

        t3_star, _ = perturbed_transmission(alpha_s, beta_s, wl, L, q, **kw)
        sl3[i] = (map_star[i] * t3_star).sum() * area * wl_widths[i]

    # --- 行星调制效率(内核 :797-814 的等价重算) --------------------------
    angsep_rad = bus.data.single["angsep"] / (3600.0 * 180.0) * np.pi
    phi_track = np.linspace(0.0, 2.0 * np.pi, 360, endpoint=False) - np.deg2rad(
        bus.data.single["angpa"]
    )
    tc3 = np.zeros((len(wl_bins), 360))
    tc4 = np.zeros_like(tc3)
    for i, wl in enumerate(wl_bins):
        tc3[i], tc4[i] = perturbed_transmission(
            angsep_rad * np.cos(phi_track),
            angsep_rad * np.sin(phi_track),
            wl,
            L,
            q,
            **kw,
        )
    transm_eff = np.sqrt(((tc3 - tc4) ** 2).mean(axis=-1))   # LIFE-II Eq.11 (p4)
    transm_noise = np.sqrt((tc4**2).mean(axis=-1))

    # --- 天体物理噪声(内核 :815-834) -------------------------------------
    scale = area * wl_widths * integration_time * eff_tot
    n_leak = sl3 * integration_time * eff_tot
    n_zodi = (lz3 + ez3) * integration_time * eff_tot
    flux_planet = planet_fgamma * transm_eff * scale
    n_planet = planet_fgamma * transm_noise * scale

    # --- 仪器噪声(内核完全缺失的三项) ------------------------------------
    quantum_eff = bus.data.options.array.get("quantum_eff", 0.7)
    therm_rate, dark_rate = instrument_photon_rates(
        wl_bins, wl_widths, noise_cfg, quantum_eff=quantum_eff
    )
    n_therm = therm_rate * integration_time
    n_dark = dark_rate * integration_time

    n_reads = noise_cfg.n_reads if noise_cfg.n_reads is not None else phi_n
    read_var = (noise_cfg.read_noise**2) * noise_cfg.pixels_per_bin * float(n_reads)

    # 泊松项 ×2 对应两个暗输出(内核 :834 / LIFE-II Eq.20, p6);
    # 读出噪声是方差而非计数率,不参与该因子。
    poisson_terms = n_leak + n_zodi + n_planet + n_therm + n_dark
    noise_var = 2.0 * poisson_terms + 2.0 * read_var

    snr_spec = np.sqrt(np.divide(flux_planet**2, noise_var,
                                 out=np.zeros_like(flux_planet),
                                 where=noise_var > 0))
    snr_total = float(np.sqrt((snr_spec**2).sum()))

    background_like = n_zodi + n_therm + n_dark + 2.0 * read_var
    regime = "leakage-limited" if n_leak.sum() > background_like.sum() else "background-limited"

    return dict(
        wl_bins=wl_bins,
        wl_um=wl_bins * 1e6,
        flux_planet=flux_planet,
        n_leak=n_leak,
        n_zodi=n_zodi,
        n_planet=n_planet,
        n_therm=n_therm,
        n_dark=n_dark,
        read_var=np.full_like(wl_bins, read_var),
        noise_var=noise_var,
        snr_spec=snr_spec,
        snr_total=snr_total,
        transm_eff=transm_eff,
        regime=regime,
        integration_time=integration_time,
        noise_cfg=noise_cfg,
    )
