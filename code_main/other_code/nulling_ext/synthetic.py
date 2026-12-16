"""
synthetic.py — 合成行星注入与端到端重建校验（扩展层）
=======================================================

动机：锁死 HCCM 中一对**相互抵消的符号约定**
---------------------------------------------
只读内核 ``nulling_main_indep.py`` 的 HCCM 模块存在一处隐式约定：

  * :1007  互相关**模板**取 ``tm_chp = tm4 - tm3``
  * :1011  被相关的**数据**取 ``(p3 - p4) + (bg3 - bg4)``

二者符号相反。之所以仍能给出正确位置，是因为另一处符号又反了回来：

  * :998   ``rotate_points(pos, +φ)`` 实际实现为 ``points @ R``（右乘），
           等价于标准约定下的 **−φ** 旋转，使模板坐标中 β → −β；
  * 而 chop 响应 ``T3 − T4 = sin²u · sin(2w)`` 对 **β 为奇函数**，
    β 反号再引入一个负号，恰好抵消 :1007 的负号。

即：**两处隐式约定相互抵消**。目前结果正确，但内核只读、无法在其中加断言，
任何一侧被无意改动都会静默产生错误的重建位置。

本模块在扩展层构造端到端回归：注入**已知位置**的无噪合成行星 → 跑内核 HCCM
→ 断言重建误差 < 1 mas。测试同时包含一个**反证**（故意翻转模板符号，
断言重建必然失败），以证明该测试确实具备捕获该回归的能力。

附带：内核 :989 把重建搜索框硬编码为 RA/Dec ∈ [20, 120] mas。
``supported_pa_range`` 给出该框在给定角分离下能覆盖的位置角区间，
``test_reconstruction.py`` 据此把"框外必然失败"也固化为文档化的已知限制。
"""

from __future__ import annotations

from contextlib import contextmanager

import numpy as np

from .kernel import get_kernel
from .transmission import perturbed_transmission

__all__ = [
    "synthesize_detector_data",
    "run_reconstruction",
    "supported_pa_range",
    "SEARCH_BOX_MAS",
]

# 内核 :989 硬编码的重建搜索框 (x_st, y_st, mas_rng)
SEARCH_BOX_MAS = (20.0, 20.0, 100.0)


def supported_pa_range(ang_sep_arcsec, box=SEARCH_BOX_MAS):
    """给定角分离下，硬编码搜索框能覆盖的位置角区间（度）。

    内核 :989 的搜索框为 RA ∈ [x0, x0+r]、Dec ∈ [y0, y0+r]。位置
    (sep·cosPA, sep·sinPA) 必须同时落入两区间，故

        PA ∈ [ arcsin(y0/sep),  arccos(x0/sep) ].

    超出该区间时重建会**静默**返回错误结果（而非报错）——这是内核 :989
    的已知限制，对应容忍度分析中任何需要扫描位置角的场景。
    """
    x0, y0, rng = box
    sep_mas = float(ang_sep_arcsec) * 1e3
    if sep_mas <= max(x0, y0):
        return None
    lo = np.degrees(np.arcsin(min(y0 / sep_mas, 1.0)))
    hi = np.degrees(np.arccos(min(x0 / sep_mas, 1.0)))
    # 还需落在框的外边界内
    if sep_mas > np.hypot(x0 + rng, y0 + rng):
        return None
    return (float(lo), float(hi))


@contextmanager
def _planet_position(bus, ang_sep_arcsec, ang_pa_deg):
    """临时改写 bus 上的行星位置。

    HCCM :1031-1036 由 ``bus.data.single["angsep"]/["angpa"]`` 计算真值位置，
    故注入位置必须与之一致，内核自算的 ``dif_mas`` 才是真正的重建误差。
    """
    keep = (bus.data.single["angsep"], bus.data.single["angpa"])
    bus.data.single["angsep"] = float(ang_sep_arcsec)
    bus.data.single["angpa"] = float(ang_pa_deg)
    try:
        yield
    finally:
        bus.data.single["angsep"], bus.data.single["angpa"] = keep


def synthesize_detector_data(
    hub,
    ang_sep_arcsec,
    ang_pa_deg,
    pistons=None,
    amps=None,
    eps_x=None,
    dphi_x=None,
    U=None,
    background=0.0,
    poisson=False,
    rng=None,
):
    """在任意已知位置合成 HCCM 所需的四路探测器数据。

    复刻内核 HCDM :860-879 的行星轨迹与打包方式，但：

      * 行星位置由参数给定，而非从配置读取；
      * 透射用扩展层 ``perturbed_transmission``，因而支持全部误差轴；
      * 默认无噪（``background=0``、``poisson=False``），使符号约定成为
        重建结果的**唯一**决定因素。

    Returns
    -------
    dict，含 ``hcdm.p3_t_rand`` / ``p4`` / ``background3_t_rand`` / ``background4``，
    形状均为 (n_wl, 1, phi_n)，与内核 HCDM 输出一致。
    """
    bus = hub.get("osm.bus")
    phi_n = hub.get("hcscm.phi_n")
    phi_lin = hub.get("hcscm.phi_lin")
    integration_time = hub.get("hcscm.integration_time")
    planet_fgamma = hub.get("osm.planet_fgamma")

    wl_bins = bus.data.inst["wl_bins"]
    wl_widths = bus.data.inst["wl_bin_widths"]
    area = bus.data.inst["telescope_area"]
    eff_tot = bus.data.inst["eff_tot"]
    L = bus.data.inst["bl"] / 2.0
    q = bus.data.options.array.get("ratio", 6.0)

    # 行星在阵列旋转过程中的视位置 —— 与内核 :862-863 完全一致
    ang_sep_rad = float(ang_sep_arcsec) / (3600.0 * 180.0) * np.pi
    track = phi_lin - np.deg2rad(float(ang_pa_deg))
    d_alpha = ang_sep_rad * np.cos(track)
    d_beta = ang_sep_rad * np.sin(track)

    kw = dict(pistons=pistons, amps=amps, eps_x=eps_x, dphi_x=dphi_x, U=U)
    tc3 = np.zeros((len(wl_bins), phi_n))
    tc4 = np.zeros_like(tc3)
    for i, wl in enumerate(wl_bins):
        tc3[i], tc4[i] = perturbed_transmission(d_alpha, d_beta, wl, L, q, **kw)

    # 打包 —— 与内核 :876-879 + cal_bg_poi_t (:210) 的量纲一致
    int_1t = integration_time / phi_n
    scale = (np.reshape(planet_fgamma, (-1, 1)) * np.reshape(wl_widths, (-1, 1))
             * area * int_1t * eff_tot)
    p3 = np.reshape(scale * tc3, (-1, 1, phi_n))
    p4 = np.reshape(scale * tc4, (-1, 1, phi_n))

    bg3 = np.full_like(p3, float(background))
    bg4 = np.full_like(p4, float(background))

    if poisson:
        rng = np.random.default_rng() if rng is None else rng
        p3 = rng.poisson(np.clip(p3, 0, None)).astype(float)
        p4 = rng.poisson(np.clip(p4, 0, None)).astype(float)
        if background > 0:
            bg3 = rng.poisson(bg3).astype(float)
            bg4 = rng.poisson(bg4).astype(float)

    return {
        "hcdm.p3_t_rand": p3,
        "hcdm.p4_t_rand": p4,
        "hcdm.background3_t_rand": bg3,
        "hcdm.background4_t_rand": bg4,
    }


def run_reconstruction(base_hub, ang_sep_arcsec, ang_pa_deg, workdir=None, **kwargs):
    """端到端：合成已知位置的行星 → 跑只读内核 HCCM → 返回重建误差。

    Parameters
    ----------
    base_hub
        已跑过 OSM 与 HCSCM 的 DataHub。
    ang_sep_arcsec, ang_pa_deg
        注入的**真实**行星位置。
    **kwargs
        转发给 ``synthesize_detector_data``（误差轴、背景、泊松开关）。

    Returns
    -------
    (dif_mas, reconstruction) —— ``dif_mas`` 由内核 HCCM 自行计算，
    因而同时校验了内核的模板构造、旋转约定与质心提取。
    """
    kernel = get_kernel()
    bus = base_hub.get("osm.bus")

    hub = kernel.DataHub()
    for key in ("osm.bus", "hcscm.phi_n", "hcscm.phi_lin", "hcscm.integration_time",
                "osm.planet_fgamma"):
        hub.set(key, base_hub.get(key))
    hub.set("dir0", str(kernel.ensure_output_dirs(workdir or base_hub.get("dir0"))))

    with _planet_position(bus, ang_sep_arcsec, ang_pa_deg):
        hub.update(synthesize_detector_data(hub, ang_sep_arcsec, ang_pa_deg, **kwargs))
        hub.update(kernel.DataProcessingModule().run(hub))

    return float(hub.get("hccm.dif_mas")), hub.get("hccm.reconstruction")
