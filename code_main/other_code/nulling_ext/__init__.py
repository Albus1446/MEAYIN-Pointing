"""
nulling_ext — 消零干涉仪物理内核的**扩展层**
==============================================

设计约定
--------
``nulling_main_indep/`` 与 ``lucky imaging/`` 两个内核目录为**只读**。
本包不修改内核任何一行，只在其之上补齐缺失的误差轴与噪声项:

    kernel (frozen)                    nulling_ext (this package)
    ---------------------------------  ----------------------------------------
    get_perturbed_transmission()       transmission.perturbed_transmission()
      · piston 一个误差轴                 · piston  (与内核逐点一致, 已交叉验证)
      · 振幅硬编码为 1                    · amps    振幅失配   [LIFE-II Table A.1, p17]
      · 无串扰                           · eps_x   相干串扰   [Matter+2013 Eq.6, p2]
      · 合束矩阵硬编码                    · U       合束器偏差 [Laugier+2022 §3.2, p2]

    HCDM 噪声预算                       noise_budget.full_budget()
      · 泄漏/黄道/外黄道                  · 同上 + 仪器热背景/暗电流/读出噪声
                                            [LIFE-II Table A.2, p18; Laugier §3.2, p2]

    HCCM 重建(符号约定隐式抵消)         synthetic.run_reconstruction()
      · 内核只读,无法加断言               · 注入已知位置合成行星 -> 端到端回归

    np.random.seed(101/42) 硬编码       kernel.isolated_seed() 上下文管理器

修复的缺陷
----------
B.1  ``tolerance_core.mc_leakage_amp`` 调用 ``get_perturbed_transmission(..., amps=)``
     但内核签名无该参数 -> TypeError。本包提供带 ``amps`` 的等价实现。
B.2  ``temp_tolerance.py`` 扫描 ``instrument.temperature``,但内核从不读取该字段,
     扫描静默空转。本包在扩展层实现热背景,使温度真正生效。
B.3  内核硬编码 ``np.random.seed``,污染外层 MC。本包提供隔离上下文。

参考文献缩写
------------
Matter    : Matter A. et al. 2013, MNRAS, "Parasitic interference in nulling
            interferometry", arXiv:1305.6459v1
Laugier   : Laugier R. et al. 2022, Proc. SPIE 12183, 1218321,
            "The expected performance of nulling at the VLTI down to 5 mas"
Loiseau   : Loiseau S. & Shaklan S. 1996, A&AS 117, 167
LIFE-II   : Dannert F. et al. 2022, A&A, "Large Interferometer For Exoplanets
            (LIFE): II.", arXiv:2203.00471v2
"""

from .kernel import load_kernel, get_kernel, isolated_seed, KernelError
from .transmission import (
    perturbed_transmission,
    crosstalk_amplitude_from_level,
    ideal_combiner_matrix,
    perturbed_combiner_matrix,
)
from .noise_budget import (
    InstrumentNoiseConfig,
    instrument_photon_rates,
    full_budget,
)
from .surface_error import (
    SurfaceErrorModel,
    wfe_from_surface,
    marechal_amplitude,
    diff_amplitude_rms,
    surface_tolerance_from_amp_tol,
    surface_tolerance_naive_piston,
    common_mode_snr_loss,
    common_mode_surface_tolerance,
)
from .pointing_error import (
    BeamPointingModel,
    boresight_equivalent_pistons,
    boresight_leakage_smallangle,
    boresight_pattern_factor,
    boresight_tolerance_from_piston_tol,
    harmonic_content,
    rotating_boresight_pistons,
    MAS_TO_RAD,
    RAD_TO_MAS,
)
from .synthetic import (
    synthesize_detector_data,
    run_reconstruction,
    supported_pa_range,
    SEARCH_BOX_MAS,
)

__all__ = [
    "load_kernel",
    "get_kernel",
    "isolated_seed",
    "KernelError",
    "perturbed_transmission",
    "crosstalk_amplitude_from_level",
    "ideal_combiner_matrix",
    "perturbed_combiner_matrix",
    "InstrumentNoiseConfig",
    "instrument_photon_rates",
    "full_budget",
    "SurfaceErrorModel",
    "wfe_from_surface",
    "marechal_amplitude",
    "diff_amplitude_rms",
    "surface_tolerance_from_amp_tol",
    "surface_tolerance_naive_piston",
    "common_mode_snr_loss",
    "common_mode_surface_tolerance",
    "BeamPointingModel",
    "boresight_equivalent_pistons",
    "boresight_leakage_smallangle",
    "boresight_pattern_factor",
    "boresight_tolerance_from_piston_tol",
    "harmonic_content",
    "rotating_boresight_pistons",
    "MAS_TO_RAD",
    "RAD_TO_MAS",
    "synthesize_detector_data",
    "run_reconstruction",
    "supported_pa_range",
    "SEARCH_BOX_MAS",
]
