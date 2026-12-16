"""
tolerance_core.py
=================
空间消零干涉仪 (space-based nulling interferometer) 误差容忍度核心引擎。

误差轴
------
    ① 相位项 piston / OPD      -> nm      [LIFE-II Table A.1, p17]
    ② 幅度项 amplitude imbalance -> %      [LIFE-II Table A.1, p17]
    ③ 相干串扰 crosstalk        -> ε'², Δφ [Matter+2013 Eq.6/16, p2/p4]   ★新增

判据
----
① ② 属于**加噪声**型误差:引入额外 stellar leakage

        excess = C · x²        ->        x_tol = sqrt(bg / C)

    两档背景: zodiacal(保守下限, bg = lz+ez) / full(对标 LIFE VII, bg = max[leak, zodi])
    整星容忍度取最严波长 (argmin over wavelength)。

③ 属于**扣信号**型误差,判据完全不同。Matter §3.2 (p4-5, Fig.4) 指出串扰把整张
   透射图乘以 |ε + ε'e^{iΔφ}|²:星光被更好压制(泄漏反而**变小**),但行星信号被
   同比例砍掉。因此
   **只盯零深/泄漏的判据看不见串扰,必须用 SNR 相对损失** —— Matter Eq.24/25 (p7):

        泄漏受限:  SNR ∝ (ε − ε')      ->  level_tol = (η/2)²
        背景受限:  SNR ∝ (ε − ε')²     ->  level_tol = ((1−√(1−η))/2)²

修复记录
--------
B.1  原 ``mc_leakage_amp`` 调用 ``nmi.get_perturbed_transmission(..., amps=amps)``,
     但只读内核 ``nulling_main_indep.py:221`` 的签名中**没有** ``amps`` 参数
     (``lucky imaging`` 分支 :114 同样没有),整条幅度容忍度链路抛 TypeError。
     现改用扩展层 ``nulling_ext.transmission.perturbed_transmission``,该实现已在
     ``tests/test_transmission.py`` 中与内核逐点比对通过。

B.3  原 :194-226 手工替换 ``np.random.seed`` 以屏蔽内核硬编码的
     ``np.random.seed(101/42)``。现改用 ``nulling_ext.kernel.isolated_seed()``
     上下文管理器(带锁、支持嵌套、异常安全)。

用法
----
    import tolerance_core as tc
    tc.load_kernel("/path/to/nulling_main_indep.py")   # 或设环境变量 NULLING_SRC
    P   = tc.prep_target(tc.TARGET_DEFAULT)
    res = tc.evaluate(P)                                # 相位 + 幅度 + 串扰
    fig = tc.plot_perwavelength(P)
    fig = tc.plot_crosstalk_grid(P)                     # 二维 (ε'², Δφ) 容忍度网格
    tc.validate_quadratic(P)                            # 校验单点二次拟合前提
    tc.solve_tolerance_selfconsistent(P, 'phase')       # 自洽参考点(消系统偏差)
"""
from __future__ import annotations

import copy
import os
import sys
import tempfile

import numpy as np

# 扩展层: 只读内核之上的误差轴补全 ------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nulling_ext import kernel as _kmod                       # noqa: E402
from nulling_ext.noise_budget import (                        # noqa: E402
    InstrumentNoiseConfig,
    full_budget,
)
from nulling_ext.transmission import (                        # noqa: E402
    crosstalk_amplitude_from_level,
    crosstalk_transmission_factor,
    perturbed_transmission,
)

# ------------------------------------------------------------------
# 物理内核加载(保持原有 API: tc.nmi / tc.load_kernel)
# ------------------------------------------------------------------
nmi = None


def load_kernel(src_path=None):
    """导入只读物理内核 nulling_main_indep.py。src_path 为空时读环境变量 NULLING_SRC。"""
    global nmi
    nmi = _kmod.load_kernel(src_path)
    return nmi


def _require_kernel():
    global nmi
    if nmi is None:
        nmi = _kmod.get_kernel()
    return nmi


# ------------------------------------------------------------------
# 目标参数
# ------------------------------------------------------------------
PRESETS = {
    "G2V": dict(temperature=5778, radius=1.00),   # 类太阳
    "K2V": dict(temperature=4900, radius=0.75),   # ~eps Eri
    "M5V": dict(temperature=3050, radius=0.20),   # ~Proxima
}

TARGET_DEFAULT = dict(
    star_temperature   = 5778,   # 恒星有效温度 T_eff (K)
    star_radius        = 1.00,   # 恒星半径 (R_sun)
    distance_pc        = 5.0,    # 距离 (pc)
    galactic_lat       = 0.79,   # 银纬 (rad)
    planet_temperature = 255,    # 行星温度 (K)
    planet_radius      = 1.0,    # 行星半径 (R_earth)
    ang_sep_arcsec     = 0.1,    # 星-行星角分离 (arcsec)
    ang_pa_deg         = 40,     # 位置角 (deg)
    exozodi_level      = 1.0,    # 外黄道尘埃 (zodi 单位)
    baseline_m         = 14.5,   # 消零基线 (m)
    aperture_m         = 4.0,    # 单口径 (m)
    wavelen_min        = 4.0,
    wavelen_max        = 18.5,
    spec_res           = 20,
    # --- 仪器噪声 (缺陷 B.2 修复后真正生效) ---
    inst_temperature_k = 50.0,   # 光学列温度 (K)     [LIFE-II Fig.A.1, p18]
    inst_emissivity    = 0.1,    # 发射率
    dark_current       = 1.0e-4, # e-/px/s            [LIFE-II Fig.A.1, p18]
    read_noise         = 10.0,   # e- rms             [Laugier §3.2, p2]
)


def target_from_preset(name, **overrides):
    """基于预置星型构造 TARGET 字典,overrides 覆盖任意字段。"""
    T = copy.deepcopy(TARGET_DEFAULT)
    if name in PRESETS:
        T["star_temperature"] = PRESETS[name]["temperature"]
        T["star_radius"]      = PRESETS[name]["radius"]
    T.update(overrides)
    return T


# ------------------------------------------------------------------
# 配置构建 + OSM 正演预计算
# ------------------------------------------------------------------
def make_config(T):
    return {
        "mode": "Nulling", "npix": 256,
        "instrument": {"D_t": T["aperture_m"], "wavelen_min": T["wavelen_min"],
                       "wavelen_max": T["wavelen_max"], "spec_res": T["spec_res"],
                       "piston_mode": "random", "piston_rms": 0e-9,
                       # 以下字段内核不读取,由 nulling_ext.noise_budget 消费
                       "temperature": T.get("inst_temperature_k", 50.0),
                       "emissivity": T.get("inst_emissivity", 0.1),
                       "dark_current": T.get("dark_current", 1.0e-4),
                       "read_noise": T.get("read_noise", 10.0)},
        "array": {"baseline": T["baseline_m"], "phi_n": 360, "integration_t": 10},
        "target": {"star": {"temperature": T["star_temperature"], "radius": T["star_radius"],
                            "distance": T["distance_pc"], "galatic_lat": T["galactic_lat"]},
                   "planet": {"temperature": T["planet_temperature"], "ang_sep": T["ang_sep_arcsec"],
                              "ang_pa": T["ang_pa_deg"], "radius": T["planet_radius"]}},
        "background": {"stellar_leak": True, "localzodi": True, "exozodi": T["exozodi_level"]},
        "obs_set": {"noise_level": -1},
        "algorithm": {"snr": {"method": "transmission", "thred": 5},
                      "reconstruction": {"method": "auto-correlation", "thred": 0.1}}}


def run_osm(T, workdir=None):
    k = _require_kernel()
    hub = k.DataHub()
    hub.set("config", make_config(T))
    hub.set("dir0", str(k.ensure_output_dirs(workdir or tempfile.mkdtemp())))
    hub.update(k.TargetSimulationModule().run(hub))
    return hub


def prep_target(T, workdir=None):
    """跑 OSM,预算逐波长 stellar-leakage 与黄道尘背景地板。返回引擎所需的所有量。"""
    _require_kernel()
    hub = run_osm(T, workdir); bus = hub.get("osm.bus")
    wl = bus.data.inst["wl_bins"]; wlw = bus.data.inst["wl_bin_widths"]
    area = bus.data.inst["telescope_area"]; L = bus.data.inst["bl"] / 2.0
    q = bus.data.options.array.get("ratio", 6.0)
    map_star = hub.get("osm.map_star"); map_lz = hub.get("osm.map_lz"); map_ez = hub.get("osm.map_ez")
    Rs_rad = bus.data.single["Rs_rad"]; ns = bus.data.single["image_size_star"]
    xs = np.linspace(-Rs_rad, Rs_rad, ns); a_s, b_s = np.meshgrid(xs, xs)
    img = bus.data.options.other["image_size"]; hfov = bus.data.inst["hfov"]
    ts3 = np.zeros((len(wl), ns, ns)); lz3 = np.zeros(len(wl)); ez3 = np.zeros(len(wl))
    for i, w in enumerate(wl):
        ts3[i], _ = perturbed_transmission(a_s, b_s, w, L, q)
        hf = hfov[i]; xg = np.linspace(-hf, hf, img); am, bm = np.meshgrid(xg, xg)
        t3f, _ = perturbed_transmission(am, bm, w, L, q)
        lz3[i] = (map_lz[i] * t3f).sum() * area * wlw[i]
        ez3[i] = (map_ez[i] * t3f).sum() * area * wlw[i]
    sl3_id = (map_star * ts3).sum(axis=(-2, -1)) * area * wlw
    return dict(wl=wl, wlw=wlw, area=area, L=L, q=q, map_star=map_star, a_s=a_s, b_s=b_s,
                lz3_id=lz3, ez3_id=ez3, sl3_id=sl3_id, target=copy.deepcopy(T), hub=hub)


# ------------------------------------------------------------------
# Monte-Carlo 误差注入
# ------------------------------------------------------------------
def mc_leakage(P, sigma, ndraw=120, seed=0):
    """相位项:piston ~ N(0, sigma) [m],返回逐波长 <stellar leakage>。"""
    rng = np.random.default_rng(seed)
    wl, L, q, ms = P["wl"], P["L"], P["q"], P["map_star"]
    a_s, b_s, area, wlw = P["a_s"], P["b_s"], P["area"], P["wlw"]
    acc = np.zeros(len(wl))
    for _ in range(ndraw):
        pist = rng.normal(0.0, sigma, 4)
        for i, w in enumerate(wl):
            ts3, _ = perturbed_transmission(a_s, b_s, w, L, q, pistons=pist)
            acc[i] += (ms[i] * ts3).sum() * area * wlw[i]
    return acc / ndraw


def mc_leakage_amp(P, eps, ndraw=200, seed=0):
    """幅度项:amps = 1 + N(0, eps) (piston=0),返回逐波长 <stellar leakage>。

    修复 B.1:改用扩展层实现,内核签名缺 ``amps`` 的问题不再阻塞。
    """
    rng = np.random.default_rng(seed)
    wl, L, q, ms = P["wl"], P["L"], P["q"], P["map_star"]
    a_s, b_s, area, wlw = P["a_s"], P["b_s"], P["area"], P["wlw"]
    acc = np.zeros(len(wl))
    for _ in range(ndraw):
        amps = 1.0 + rng.normal(0.0, eps, 4)
        for i, w in enumerate(wl):
            ts3, _ = perturbed_transmission(a_s, b_s, w, L, q, amps=amps)
            acc[i] += (ms[i] * ts3).sum() * area * wlw[i]
    return acc / ndraw


# ------------------------------------------------------------------
# 解析容忍度求解 (加噪声型误差: 相位 / 幅度)
# ------------------------------------------------------------------
def solve_tolerance(P, kind="phase", ref=None, ndraw=None, seed=7):
    """kind='phase'->nm ; kind='amp'->% 。两档判据:zodi(保守)/ full=max[leak,zodi]。"""
    bg_zodi = P["lz3_id"] + P["ez3_id"]
    bg_full = np.maximum(P["sl3_id"], bg_zodi); base = P["sl3_id"]
    if kind == "phase":
        ref = ref or 1e-9; nd = ndraw or 200
        excess = mc_leakage(P, ref, nd, seed) - base; C = excess / ref**2; unit = 1e9; lab = "nm"
    else:
        ref = ref or 0.01; nd = ndraw or 200
        excess = mc_leakage_amp(P, ref, nd, seed) - base; C = excess / ref**2; unit = 100.0; lab = "%"
    C = np.maximum(C, 1e-300)
    tol_z = np.sqrt(bg_zodi / C); tol_f = np.sqrt(bg_full / C)
    iw = int(np.argmin(tol_z))
    return dict(wl_um=P["wl"] * 1e6, tol_z=tol_z * unit, tol_f=tol_f * unit, unit=lab,
                worst_wl_um=P["wl"][iw] * 1e6, tol_zodi=tol_z[iw] * unit, tol_full=tol_f.min() * unit)


def validate_quadratic(P, kind="phase", refs=None, ndraw=200, seed=11):
    """校验 ``solve_tolerance`` 的单点二次拟合前提是否成立。

    ``solve_tolerance`` 只在**一个**参考点 (1 nm / 1%) 取 C = excess/ref²,隐含
    "excess 严格二次" 的假设。LIFE-II App.A.2 (p16, Eq.A.3) 明确保留二阶展开,
    并在 p17 指出 "the second order term is generally larger than the first
    order term" —— 因此该假设值得实测,而非默认成立。

    实测结论(G2V @ 5 pc, ndraw=200)
    --------------------------------
    C 在 ref = 0.25~2 nm 上的离散度随波长单调下降: 最短波 4.10 µm 为 12.3%,
    最长波 18.2 µm 为 2.8%,与 ``excess/base`` 的秩相关 ρ = 1.000 —— 即离散度
    主要由**信噪条件**(excess 相对几何泄漏基线的量级)决定,而非真实的高阶物理。
    同时 C 随 ref 单调**下降**(8.91e20 -> 8.36e20),说明泄漏略呈**次二次**,
    与 sin²/cos² 的饱和一致。

    C 的 12% 误差 -> 容忍度 sqrt(bg/C) 的 6% 误差,在工程上可接受;但若需要更高
    精度,应改用 ``solve_tolerance_selfconsistent``(把参考点迭代到容忍度附近)。

    ⚠️ ``ndraw`` 过小会把 MC 抽样噪声误报成高阶物理:ndraw=30 时 spread 可达 79%,
    ndraw=200 时降至 12%。故本函数默认 ndraw=200,不要随意调低。

    Returns
    -------
    dict: ``refs``、``C``(n_ref × n_wl)、``spread_per_wl``、``spread``(最大值)、
          ``worst_wl_um``、``is_quadratic``。
    """
    if refs is None:
        refs = ([2.5e-10, 5e-10, 1e-9, 2e-9] if kind == "phase"
                else [2.5e-3, 5e-3, 1e-2, 2e-2])
    base = P["sl3_id"]
    curves = []
    for r in refs:
        exc = (mc_leakage(P, r, ndraw, seed) if kind == "phase"
               else mc_leakage_amp(P, r, ndraw, seed)) - base
        curves.append(np.maximum(exc / r**2, 1e-300))
    curves = np.array(curves)                      # (n_ref, n_wl)
    c_ref = curves[len(refs) // 2]
    spread_per_wl = np.abs(curves / c_ref - 1.0).max(axis=0)
    iw = int(np.argmax(spread_per_wl))
    spread = float(spread_per_wl[iw])
    return dict(refs=np.array(refs), C=curves, spread_per_wl=spread_per_wl,
                spread=spread, worst_wl_um=float(P["wl"][iw] * 1e6),
                is_quadratic=bool(spread < 0.15))


def solve_tolerance_selfconsistent(P, kind="phase", ndraw=200, seed=7,
                                   n_iter=3, rtol=0.02):
    """把二次拟合的参考点迭代到容忍度附近,消除单点拟合的系统偏差。

    ``solve_tolerance`` 在固定参考点(1 nm / 1%)标定 C,但真实容忍度未必落在该点
    附近;而 ``validate_quadratic`` 实测显示 C 随 ref 有 ~12% 的系统漂移。
    本函数令 ref 收敛到 tol 本身,使标定点与工作点自洽:

        ref_{k+1} = tol_k(最严波长)

    这与 Loiseau §3.3 (p175-176) 的思路一致 —— 他同样先建立"扰动 -> 性能"的
    实测曲线(Fig.9, p176),再在**工作点附近**读取容忍度,而非外推。

    Returns
    -------
    与 ``solve_tolerance`` 相同的 dict,额外含 ``ref_history`` 与 ``converged``。
    """
    scale = 1e-9 if kind == "phase" else 1.0
    ref = (1e-9 if kind == "phase" else 0.01)
    history, res = [], None
    converged = False
    for _ in range(n_iter):
        history.append(ref)
        res = solve_tolerance(P, kind, ref=ref, ndraw=ndraw, seed=seed)
        # tol_zodi 的单位是 nm 或 %,换回 SI/无量纲
        new_ref = res["tol_zodi"] * (scale if kind == "phase" else 0.01)
        if abs(new_ref / ref - 1.0) < rtol:
            ref = new_ref
            converged = True
            break
        ref = new_ref
    res = dict(res)
    res["ref_history"] = np.array(history)
    res["converged"] = converged
    return res


# ------------------------------------------------------------------
# 串扰容忍度 (扣信号型误差)  —— Matter+2013
# ------------------------------------------------------------------
def crosstalk_tolerance(snr_loss=0.20, regime="leakage"):
    """由允许的 SNR 相对损失反推串扰率上限 ε'²。

    Matter §5.1 (p7) 给出 ε − ε' = 1 − 2·sqrt(ε'²),配合

        Eq.(24) 泄漏受限:  SNR ∝ (ε − ε')    ->  ε'² ≤ (η/2)²
        Eq.(25) 背景受限:  SNR ∝ (ε − ε')²   ->  ε'² ≤ ((1 − sqrt(1−η)) / 2)²

    自洽校验: η=0.20 + 泄漏受限 -> ε'² = 1%,与 Matter Abstract (p1)
    "a coherent crosstalk level of about 1% implies a 20% drop of the SNR" 一致。

    Parameters
    ----------
    snr_loss : float
        允许的 SNR 相对损失 η ∈ (0, 1)。
    regime : {"leakage", "background"}
        噪声区制。Laugier Fig.4 (p5) 显示该区制随目标星等切换
        (AT 在 L'≈3-4,UT 在 6-7),故容忍度应**按目标亮度分档给**。

    Notes
    -----
    以上均为 Δφ = π 的**最坏情况**。Matter §3.2 (p4, Fig.3) 表明 Δφ = 0 时
    缩放因子为 (ε+ε')² = 1,即完全无害 —— 控制 Δφ 通常比压低 ε' 便宜得多。
    用 ``crosstalk_grid`` 做二维扫描以量化这一权衡。
    """
    eta = float(snr_loss)
    if not 0.0 < eta < 1.0:
        raise ValueError("snr_loss 必须落在 (0, 1)。")
    if regime.startswith("leak"):
        eps_p = eta / 2.0
    elif regime.startswith("back"):
        eps_p = (1.0 - np.sqrt(1.0 - eta)) / 2.0
    else:
        raise ValueError("regime 必须是 'leakage' 或 'background'。")
    return float(eps_p**2)


def crosstalk_grid(levels=None, dphis=None):
    """二维 (串扰率, Δφ) -> SNR 相对损失 网格。

    形式对标 LIFE-II Fig.A.2 (p18) 的 OPD-振幅等值线,与 Matter Fig.3 (p5)。

    Returns
    -------
    dict: ``levels``(ε'²)、``dphis``(rad)、``factor``(透射缩放 |ε+ε'e^{iΔφ}|²)、
          ``loss_leak``/``loss_bg``(两个区制下的 SNR 相对损失)。
    """
    levels = np.logspace(-5, -1.3, 60) if levels is None else np.asarray(levels, float)
    dphis = np.linspace(0.0, np.pi, 60) if dphis is None else np.asarray(dphis, float)
    LL, DD = np.meshgrid(levels, dphis, indexing="ij")
    factor = crosstalk_transmission_factor(LL, DD)     # 透射图缩放 = (ε−ε')² 的推广
    amp = np.sqrt(factor)                              # 振幅比 (ε−ε') 的推广
    return dict(levels=levels, dphis=dphis, factor=factor,
                loss_leak=1.0 - amp, loss_bg=1.0 - factor)


def crosstalk_snr_loss_numeric(P, level, dphi=np.pi, noise_cfg=None):
    """用完整噪声预算数值验证串扰的 SNR 损失(交叉校验解析标度律)。"""
    hub = P["hub"]
    eps_p = crosstalk_amplitude_from_level(level)
    if not hub.has("hcscm.integration_time"):
        _require_kernel().SamplingConfigModule()
        hub.update(_require_kernel().SamplingConfigModule().run(hub))
    base = full_budget(hub, noise_cfg=noise_cfg)
    pert = full_budget(hub, eps_x=np.full(4, eps_p), dphi_x=np.full(4, dphi),
                       noise_cfg=noise_cfg)
    return dict(snr_base=base["snr_total"], snr_pert=pert["snr_total"],
                loss=1.0 - pert["snr_total"] / max(base["snr_total"], 1e-300),
                regime=base["regime"])


# ------------------------------------------------------------------
# 汇总
# ------------------------------------------------------------------
def evaluate(P, ndraw=200, snr_loss=0.20):
    """一次性算相位 + 幅度 + 串扰容忍度,并给出背景地板诊断。"""
    res_phase = solve_tolerance(P, "phase", ndraw=ndraw)
    res_amp   = solve_tolerance(P, "amp",   ndraw=ndraw)
    sl = P["sl3_id"].mean(); zo = (P["lz3_id"] + P["ez3_id"]).mean()
    leak_limited = sl > zo
    regime_key = "leakage" if leak_limited else "background"
    return dict(phase=res_phase, amp=res_amp,
                sl_floor=sl, zodi_floor=zo,
                regime="leakage-limited (亮星)" if leak_limited else "zodi-limited (暗星)",
                regime_key=regime_key,
                crosstalk=dict(
                    snr_loss=snr_loss,
                    level_tol=crosstalk_tolerance(snr_loss, regime_key),
                    level_tol_leak=crosstalk_tolerance(snr_loss, "leakage"),
                    level_tol_bg=crosstalk_tolerance(snr_loss, "background"),
                ))


# ------------------------------------------------------------------
# 探测容忍度:随机化 Monte-Carlo
# ------------------------------------------------------------------
def _cfg_random(T, piston_rms_m):
    c = make_config(T); c["instrument"]["piston_mode"] = "random"
    c["instrument"]["piston_rms"] = float(piston_rms_m); return c


def build_base_hub_det(T):
    """Target + Sampling 只跑一次(与 piston 无关),供多次 detection 复用。"""
    k = _require_kernel()
    hub = k.DataHub(); hub.set("config", _cfg_random(T, 0.0))
    hub.set("dir0", str(k.ensure_output_dirs(tempfile.mkdtemp())))
    hub.update(k.TargetSimulationModule().run(hub))
    hub.update(k.SamplingConfigModule().run(hub))
    return hub


def run_detection(base_hub, T, piston_rms_m, seed):
    """在缓存基座上跑 HCDM+HCCM,piston 用外层种子随机化。返回 (dif_mas, snr_total)。

    修复 B.3:改用 ``nulling_ext.kernel.isolated_seed`` 屏蔽内核 :714/:865 硬编码的
    ``np.random.seed(101/42)``,异常安全且带锁。
    """
    k = _require_kernel()
    hub = k.DataHub()
    for key in ["osm.bus", "osm.map_lz", "osm.map_ez", "osm.map_star", "osm.planet_fgamma",
                "osm.star_fgamma", "osm.ap", "osm.transm", "hcscm.phi_n", "hcscm.phi_lin",
                "hcscm.integration_time", "hcscm.aperture_positions"]:
        hub.set(key, base_hub.get(key))
    hub.set("config", _cfg_random(T, piston_rms_m)); hub.set("dir0", base_hub.get("dir0"))
    with _kmod.isolated_seed(seed):
        hub.update(k.DetectionSimulationModule().run(hub))
        hub.update(k.DataProcessingModule().run(hub))
    return float(hub.get("hccm.dif_mas")), float(hub.get("hcdm.snr_total"))


def sweep_detection(T, pist_grid_nm, nseed, difmas_thresh=10.0):
    """对 piston 网格 × nseed 实现跑 MC,返回逐档统计。"""
    import contextlib, io
    base = build_base_hub_det(T)
    med = []; q25 = []; q75 = []; succ = []; snr = []
    for p in pist_grid_nm:
        dm = []; sn = []
        for sd in range(nseed):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                d, s = run_detection(base, T, p * 1e-9, int(sd))
            dm.append(d); sn.append(s)
        dm = np.array(dm)
        med.append(np.median(dm)); q25.append(np.percentile(dm, 25)); q75.append(np.percentile(dm, 75))
        succ.append((dm < difmas_thresh).mean()); snr.append(np.median(sn))
    return dict(pist=np.asarray(pist_grid_nm), med=np.array(med), q25=np.array(q25),
                q75=np.array(q75), succ=np.array(succ), snr=np.array(snr), thresh=difmas_thresh)


def detection_tol(pist_nm, succ, level=0.5):
    """成功率跌破 level 的插值 piston (nm)。全过关->inf;连最小档都不过->nan。"""
    if succ[0] < level: return np.nan
    for i in range(1, len(pist_nm)):
        if succ[i] < level:
            x0, x1 = np.log10(pist_nm[i-1]), np.log10(pist_nm[i]); y0, y1 = succ[i-1], succ[i]
            return 10**(x0 + (level - y0) * (x1 - x0) / (y1 - y0))
    return np.inf


# ------------------------------------------------------------------
# 绘图(返回 matplotlib Figure,不调用 plt.show)
# ------------------------------------------------------------------
def _setup_cjk_font():
    import matplotlib, matplotlib.font_manager as fm
    for _f in ["PingFang SC", "Heiti SC", "Arial Unicode MS", "Noto Sans CJK SC",
               "Source Han Sans SC", "SimHei", "WenQuanYi Zen Hei"]:
        if any(_f == f.name for f in fm.fontManager.ttflist):
            matplotlib.rcParams["font.sans-serif"] = [_f]; break
    matplotlib.rcParams["axes.unicode_minus"] = False


def plot_perwavelength(P, res_phase=None, res_amp=None):
    """逐波长相位/幅度容忍度曲线。返回 Figure。"""
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    res_phase = res_phase or solve_tolerance(P, "phase")
    res_amp   = res_amp   or solve_tolerance(P, "amp")
    T = P.get("target", {}); c_ph, c_am = "#1f4e8c", "#c8801a"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    ax = axes[0]
    ax.plot(res_phase["wl_um"], res_phase["tol_z"], color=c_ph, lw=2, label="zodiacal 判据")
    ax.plot(res_phase["wl_um"], res_phase["tol_f"], color=c_ph, lw=1.5, ls="--", label="full 判据")
    ax.axvline(res_phase["worst_wl_um"], color="grey", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("波长 Wavelength (um)")
    ax.set_ylabel("相位项容忍度 Piston RMS (nm)")
    ax.set_title("Phase-term tolerance  (短波最严)"); ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.plot(res_amp["wl_um"], res_amp["tol_z"], color=c_am, lw=2, label="zodiacal 判据")
    ax.plot(res_amp["wl_um"], res_amp["tol_f"], color=c_am, lw=1.5, ls="--", label="full 判据")
    ax.axvline(res_amp["worst_wl_um"], color="grey", lw=0.8, ls=":")
    ax.set_yscale("log"); ax.set_xlabel("波长 Wavelength (um)")
    ax.set_ylabel("幅度项容忍度 Amplitude imbalance (%)")
    ax.set_title("Amplitude-term tolerance  (跟随源谱)"); ax.legend(fontsize=8, frameon=False)
    fig.suptitle("{} K / {} Rsun  @ {} pc".format(
        T.get("star_temperature", "?"), T.get("star_radius", "?"), T.get("distance_pc", "?")), y=1.02)
    fig.tight_layout()
    return fig


def plot_crosstalk_grid(P=None, snr_loss=0.20, regime="leakage", grid=None):
    """二维 (ε'², Δφ) 串扰容忍度等值线。返回 Figure。

    形式对标 LIFE-II Fig.A.2 (p18);物理依据 Matter Fig.3 (p5) 与 Eq.16 (p4)。
    图中最重要的读数是**等值线随 Δφ 急剧张开** —— 说明把 Δφ 控向 0
    比把 ε'² 压低若干量级更有效。
    """
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    g = grid or crosstalk_grid()
    loss = g["loss_leak"] if regime.startswith("leak") else g["loss_bg"]

    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    im = ax.pcolormesh(g["dphis"], g["levels"], loss * 100.0,
                       cmap="magma_r", shading="auto")
    cs = ax.contour(g["dphis"], g["levels"], loss * 100.0,
                    levels=[5, 10, 20, 36, 50], colors="w", linewidths=1.1)
    ax.clabel(cs, fmt="%.0f%%", fontsize=8)
    ax.axhline(crosstalk_tolerance(snr_loss, regime), color="#1f8c3a", lw=1.6, ls="--",
               label="ε'² 上限 @ %.0f%% 损失 (Δφ=π 最坏)" % (snr_loss * 100))
    ax.set_yscale("log")
    ax.set_xlabel(r"主/寄生光束相位差 $\Delta\phi$ (rad)")
    ax.set_ylabel(r"串扰率 $\epsilon'^2$")
    ax.set_xticks([0, np.pi / 4, np.pi / 2, 3 * np.pi / 4, np.pi])
    ax.set_xticklabels(["0", "π/4", "π/2", "3π/4", "π"])
    ax.set_title("串扰容忍度二维网格 (%s)  [Matter+2013 Eq.16, p4]"
                 % ("泄漏受限" if regime.startswith("leak") else "背景受限"))
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    fig.colorbar(im, ax=ax, label="SNR 相对损失 (%)")
    fig.tight_layout()
    return fig


def plot_detection(P, sw, det_tol_nm, purity_nm):
    """探测成功率曲线 + 纯度/探测两条容忍度线。返回 Figure。"""
    import matplotlib.pyplot as plt
    _setup_cjk_font()
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    ax.plot(sw["pist"], sw["succ"] * 100, "-o", color="#1f4e8c", lw=2, ms=6, label="探测成功率")
    ax.axhline(50, color="grey", lw=1, ls="--"); ax.text(sw["pist"][0], 52, "50% 阈值", fontsize=7, color="grey")
    ax.axvline(purity_nm, color="#8c2d2d", lw=1.5, ls=":", label="纯度容忍度 %.2f nm" % purity_nm)
    if np.isfinite(det_tol_nm) and det_tol_nm != np.inf:
        ax.axvline(det_tol_nm, color="#1f8c3a", lw=1.5, ls="-.", label="探测容忍度 %.2f nm" % det_tol_nm)
    ax.set_xscale("log"); ax.set_xlabel("Piston RMS sigma (nm)")
    ax.set_ylabel("探测成功率 (%)"); ax.set_ylim(-5, 105)
    ax.set_title("纯度容忍度 vs 探测容忍度(随机化 MC)")
    ax.legend(frameon=False, fontsize=7, loc="lower left")
    fig.tight_layout()
    return fig
