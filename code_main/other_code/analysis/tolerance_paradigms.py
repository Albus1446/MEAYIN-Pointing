"""tolerance_paradigms.py —— 五种容限范式：透射图差异 + 同一星—行星源下的行星定位精度
=====================================================================================

问题
----
文献里"容限"有五种定法（见 tolerance_literature_review.md §1）。同一台仪器、同一颗目标，
按不同范式定出来的误差水平与误差模型不同，透射图与行星定位精度也就不同。本脚本把五种
范式**在同一套 MEAYIN 正演里**落地，回答：
  (Q1) 各范式允许的误差，把 X 阵列透射图改成什么样？
  (Q2) 同一星—行星源（G2V @ 5 pc，地球孪生，100 mas，PA=0°，10 h，360 步），
       行星定位精度差多少？

五种范式的落地方式（全部由本仓库的正演现算，不是抄文献数字；唯一例外是 P4 直接取 Huber 表 2）
---------------------------------------------------------------------------------------------
  P1 零深预算（Lozi 2012 / Gabor 2008 引 Darwin）
       判据  仪器零深 E[T₃(0,0)] ≤ ½·N_req(λ)，N_req = 1e-5 (λ/7 µm)^3.37，逐谱道取最严；
       分配  piston 与振幅各占一半（Lozi 的线性相加）；误差模型：逐步独立高斯。
  P2 噪声比（Lay 2004 → LIFE II 附录 A）
       判据  逐谱道 恒星斩波步间方差 / 光子方差 ≤ 1，piston 与振幅**联合**求解
             （振幅单独不进斩波通道，只经幅—相交叉项进入；配比取 LIFE II 表 A.1 的
             δa = δφ(10 µm)）；误差模型：1/f 粉红、无 DC（LIFE II 明确略去静态偏置）。
  P3 泄漏/黄道光比（Hansen 2022 §3.3；即本仓库 tolerance_core 现行 zodi 判据）
       判据  平均恒星泄漏增量 ≤ ½·黄道光（本地+系外）计数；误差模型：逐步独立高斯。
       自检：按 tolerance_core 的口径（只用 T₃、σ_ref=1 nm、200 次抽样、seed=7）逐位复现
       1.2753 nm；大样本收敛值约 1.19 nm（1.2753 含约 7 % 的 Monte Carlo 抽样误差）。
  P4 协方差 + 白化（Huber et al. 2025）
       误差水平直接取其表 2 的乐观档：RMS(δA)=0.1 %，RMS(δp)=1.5 nm；1/f、无 DC；
       分析端用标定星 Monte Carlo 估计谱道协方差 Σ，以 W = Σ^(-1/2) 白化后拟合
       （与 Huber 一样只用谱道协方差，不处理时间相关）。
  P5 模式感知（MEAYIN 第二层：模式向量 + 时间谱）
       先按模式向量分族、再分别施判据：piston β 模（零深盲视、一阶进斩波）为扣信号型，
       斩波方差/光子方差 ≤ ½；piston α、twist 与振幅三模式为加噪声型，泄漏增量/黄道光
       合计 ≤ ½；最后联合核验幅—相交叉项。误差模型：静态 + 1/f（显式保留 0ω 分量）。

两种注入
--------
  own     每个范式按**自己假设**的误差模型注入（它"以为"的世界）；
  common  所有范式用各自的误差水平，但统一按 静态 + 1/f（各占一半方差）注入
          （检验：范式的误差模型假设一旦不成立，定出的容限还安全吗）。

定位估计器
----------
逐谱道扣时间均值（去 0ω）→ 以理想仪器的行星斩波模板做匹配滤波；
P4 先白化再匹配；其他范式按理想光子方差逐点加权。
网格（±12 mas，1 mas 步）粗搜 + Nelder–Mead 精修，行星通量作为线性冗余参数解析剖面化。
理想情形另给 Cramér–Rao 下限作为估计器的交叉验证。

输出：output/tolerance_paradigms/
  paradigm_specs.json / .csv     各范式定出的误差水平
  tp_maps_<λ>um.png / .npz        (Q1) 透射图：单次实现 T₃ / 系综 E[T₃] / 斩波起伏 std[T₃−T₄]
  tp_localization.png / .csv     (Q2) 定位误差散点、RMS 误差与容限表
  tp_localization_samples.npz    每次实现的估计位置

运行：python tolerance_paradigms.py [--m 300] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Ellipse
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gradio_visualization"))

import piston_error_study as pes  # noqa: E402
from piston_error_study import geo_basis, trans_from_basis, hermitian_forms, A3, XK, YK  # noqa: E402
from nulling_ext.opd_error import PISTON_MODES  # noqa: E402
from nulling_ext.transmission import perturbed_transmission  # noqa: E402
from nulling_ext.noise_budget import InstrumentNoiseConfig, instrument_photon_rates  # noqa: E402

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                     "axes.spines.top": False, "axes.spines.right": False})

REPO = HERE.parents[2]
OUT = REPO / "output" / "tolerance_paradigms"
OUT.mkdir(parents=True, exist_ok=True)

MAS = pes.MAS
L, Q = pes.L, pes.Q
SEP_MAS, PA_DEG, N_PHI, INT_HOURS = pes.SEP_MAS, pes.PA_DEG, pes.N_PHI, pes.INT_HOURS
TOL_CORE_NM = pes.TOL_NM                     # tolerance_core 现行 zodi 判据 1.2753 nm（P3 自检用）

MODE_NAMES = ("common", "alpha", "beta", "twist")
EM = np.stack([PISTON_MODES[m] for m in MODE_NAMES])        # (模式, 臂)，行正交归一
SEED = 20261012
NDRAW_TOL, NDRAW_MAP = 3000, 1000
K_CAL = 200                                                   # P4 标定星实现数
GRID_HALF, GRID_STEP = 12.0, 1.0                              # 粗搜网格 (mas)
FOV_MAS, NPIX = 150.0, 161
HUBER_OPT = dict(sp_nm=1.5, sa=1.0e-3)                       # Huber+2025 表 2 乐观档


def n_req_darwin(wl):
    """Darwin 平均零深要求（Gabor+2008 §1 引）：1e-5 (λ/7 µm)^3.37。"""
    return 1.0e-5 * (wl / 7.0e-6) ** 3.37


PARADIGMS = [
    dict(key="ideal", label="理想仪器", color="#7f7f7f", time="white", est="diag",
         crit="无误差"),
    dict(key="P1", label="P1 零深预算\n(Lozi; Darwin 要求)", color="#0072B2", time="white",
         est="diag", crit="E[T₃(0,0)] ≤ ½N_req(λ)，幅/相线性各半"),
    dict(key="P2", label="P2 噪声比\n(Lay; LIFE II)", color="#E69F00", time="pink",
         est="diag", crit="斩波方差/光子方差 ≤ 1，幅/相联合（δa=δφ@10µm）"),
    dict(key="P3", label="P3 泄漏/黄道光比\n(Hansen; tolerance_core)", color="#56B4E9",
         time="white", est="diag", crit="泄漏增量/黄道光 ≤ ½，幅/相各半"),
    dict(key="P4", label="P4 协方差+白化\n(Huber 2025)", color="#CC79A7", time="pink",
         est="whiten", crit="取 Huber 表 2 乐观档；分析端白化"),
    dict(key="P5", label="P5 模式感知\n(MEAYIN 四属性)", color="#D55E00", time="static+pink",
         est="diag", crit="β 模按斩波方差、α/twist 与振幅按泄漏分族"),
]
TIME_LABEL = {"white": "逐步独立高斯", "pink": "1/f，无 DC", "static": "整段静态",
              "static+pink": "静态 + 1/f"}
COMMON_TIME = "static+pink"


# ---------------------------------------------------------------------------
# 正演：预算 + 任意 (piston, 振幅) 时间序列的期望计数
# ---------------------------------------------------------------------------
def budget():
    """与 piston_error_study.budget 同口径，另返回黄道光计数（P3 判据）与自转角。"""
    import tolerance_core as tc

    T = tc.target_from_preset("G2V", ang_sep_arcsec=SEP_MAS / 1e3, ang_pa_deg=PA_DEG)
    P = tc.prep_target(T)
    bus = P["hub"].get("osm.bus")
    wl, wlw, area = P["wl"], P["wlw"], P["area"]
    eff = bus.data.inst["eff_tot"]
    fgamma = P["hub"].get("osm.planet_fgamma")
    dt = INT_HOURS * 3600.0 / N_PHI
    ncfg = InstrumentNoiseConfig.from_config(tc.make_config(T))
    therm, dark = instrument_photon_rates(
        wl, wlw, ncfg, quantum_eff=bus.data.options.array.get("quantum_eff", 0.7))
    scale = area * wlw * eff * dt
    H3 = np.empty((len(wl), 4, 4), complex)
    H4 = np.empty_like(H3)
    psi = np.linspace(0.0, 2 * np.pi, N_PHI, endpoint=False)
    for i, w in enumerate(wl):
        Gs = geo_basis(P["a_s"].ravel(), P["b_s"].ravel(), w)
        H3[i], H4[i] = hermitian_forms(Gs, P["map_star"][i].ravel() * scale[i])
    zodi = (np.asarray(P["lz3_id"]) + np.asarray(P["ez3_id"])) * eff * dt
    return dict(wl=np.asarray(wl), psi=psi, n_planet=fgamma * scale,
                n_const=zodi + therm * dt + dark * dt, zodi=zodi,
                read_var=float(ncfg.read_noise ** 2 * ncfg.pixels_per_bin),
                H3=H3, H4=H4, target=T)


def arm_factor(wl, x, da):
    """逐臂复因子 e_k(λ) = (1+δa_k)·exp(2πi x_k/λ)。x, da: (..., 4) -> (n_wl, ..., 4)。

    piston 以光程参数化（自带 1/λ 色散）；振幅取消色差（与 Huber+2025 Eq.9 同口径）。
    """
    shp = (-1,) + (1,) * x.ndim
    return (1.0 + da)[None] * np.exp(2j * np.pi * x[None] / wl.reshape(shp))


def qform(e, H):
    """恒星盘二次型 e†He/4。e: (c, n, 4)，H: (c, 4, 4) -> (c, n)。"""
    return np.einsum("cnj,cjk,cnk->cn", e.conj(), H, e).real / 4.0


def planet_basis(bud, dx_mas, dy_mas):
    """行星在天空偏移 (dx, dy) mas 处、随自转的几何基 G：(g, c, t, 4)。"""
    dx, dy = np.atleast_1d(dx_mas).astype(float), np.atleast_1d(dy_mas).astype(float)
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    ang = th[:, None] - bud["psi"][None, :]                       # (g, t)
    a = (r[:, None] * np.cos(ang) * MAS)[:, None, :, None]       # (g, 1, t, 1)
    b = (r[:, None] * np.sin(ang) * MAS)[:, None, :, None]
    wl = bud["wl"][None, :, None, None]
    return np.exp(2j * np.pi * (a * XK + b * YK) / wl)


def expected_counts(bud, x, da, Gp=None):
    """x, da: (t, 4) 逐步 piston [m] 与振幅偏差 -> 两暗输出期望计数 (c, t)。Gp=None 表示无行星。"""
    e = arm_factor(bud["wl"], x, da)                              # (c, t, 4)
    N3 = qform(e, bud["H3"]) + bud["n_const"][:, None]
    N4 = qform(e, bud["H4"]) + bud["n_const"][:, None]
    if Gp is not None:
        t3p, t4p = trans_from_basis(Gp, e)
        N3 = N3 + bud["n_planet"][:, None] * t3p
        N4 = N4 + bud["n_planet"][:, None] * t4p
    return N3, N4


def observe(bud, x, da, Gp, rng):
    """一次观测的斩波数据（泊松 + 读出），已逐谱道扣时间均值。"""
    N3, N4 = expected_counts(bud, x, da, Gp)
    sr = np.sqrt(bud["read_var"])
    d = (rng.poisson(N3) - rng.poisson(N4)).astype(float)
    d += rng.normal(0, sr, d.shape) - rng.normal(0, sr, d.shape)
    return d - d.mean(axis=1, keepdims=True)


# ---------------------------------------------------------------------------
# 误差模型：模式系数 -> 臂；时间谱
# ---------------------------------------------------------------------------
def arm_from_modes(coef):
    """(…, 4 模式) -> (…, 4 臂)。各模式 RMS 相同为 σ 时即四臂 i.i.d.、逐臂 RMS = σ。"""
    return coef @ EM


def unit_series(rng, n_t, n_s, kind):
    """单位 RMS 的时间序列 (n_t, n_s)。"""
    if kind == "white":
        return rng.standard_normal((n_t, n_s))
    if kind == "static":
        return np.repeat(rng.standard_normal((1, n_s)), n_t, axis=0)
    if kind == "pink":                                            # PSD ∝ 1/f，f ∈ [1/T, 奈奎斯特]，无 DC
        f = np.fft.rfftfreq(n_t)
        amp = np.zeros_like(f)
        amp[1:] = f[1:] ** -0.5
        c = amp[:, None] * (rng.standard_normal((f.size, n_s)) + 1j * rng.standard_normal((f.size, n_s)))
        s = np.fft.irfft(c, n=n_t, axis=0)
        s -= s.mean(axis=0, keepdims=True)
        return s / s.std(axis=0, keepdims=True)
    if kind == "static+pink":
        return (unit_series(rng, n_t, n_s, "static") + unit_series(rng, n_t, n_s, "pink")) / np.sqrt(2.0)
    raise ValueError(kind)


def draw_perturbation(rng, spec, kind, n_t=N_PHI):
    """按 spec 的逐模式 RMS 生成 (x, da)：(t, 4) 臂 piston [m] 与振幅偏差。"""
    zp = unit_series(rng, n_t, 4, kind) * spec["sp_modes"]
    za = unit_series(rng, n_t, 4, kind) * spec["sa_modes"]
    return arm_from_modes(zp), arm_from_modes(za)


# ---------------------------------------------------------------------------
# (1) 各范式的容限求解
# ---------------------------------------------------------------------------
def tol_metrics(bud, sp_modes, sa_modes, Zp, Za):
    """边缘分布（与时间结构无关）下的三类判据量，逐谱道。"""
    x = arm_from_modes(Zp * sp_modes)
    da = arm_from_modes(Za * sa_modes)
    e = arm_factor(bud["wl"], x, da)                              # (c, n, 4)
    c = qform(e, bud["H3"] - bud["H4"])
    s = qform(e, bud["H3"] + bud["H4"])
    s_id = (bud["H3"] + bud["H4"]).sum(axis=(1, 2)).real / 4.0
    photon = s.mean(axis=1) + 2 * bud["n_const"] + 2 * bud["read_var"]
    null = (np.abs(e @ A3) ** 2 / 4.0).mean(axis=1)               # 仪器轴上零深（理想为 0）
    return dict(var_ratio=c.var(axis=1) / photon,
                leak_zodi=(s.mean(axis=1) - s_id) / (2 * bud["zodi"]),
                null=null)


def solve_k(fun, lo=1e-4, hi=1e3, it=60):
    """在 [lo, hi] 上对 log k 二分，求 fun(k) = 1 的 k（fun 单调递增）。"""
    a, b = np.log(lo), np.log(hi)
    for _ in range(it):
        m = 0.5 * (a + b)
        if fun(np.exp(m)) > 1.0:
            b = m
        else:
            a = m
    return float(np.exp(0.5 * (a + b)))


def derive_specs(bud, rng):
    Zp = rng.standard_normal((NDRAW_TOL, 4))
    Za = rng.standard_normal((NDRAW_TOL, 4))
    ones, zero = np.ones(4), np.zeros(4)
    nm, pc = 1e-9, 1e-2
    req = n_req_darwin(bud["wl"])

    def worst(metric, sp, sa, target):
        return lambda k: np.max(tol_metrics(bud, sp(k), sa(k), Zp, Za)[metric] / target)

    specs = {"ideal": dict(sp_modes=zero.copy(), sa_modes=zero.copy())}
    # P1 零深预算
    kp = solve_k(worst("null", lambda k: ones * k * nm, lambda k: zero, 0.5 * req))
    ka = solve_k(worst("null", lambda k: zero, lambda k: ones * k * pc, 0.5 * req))
    specs["P1"] = dict(sp_modes=ones * kp * nm, sa_modes=ones * ka * pc)
    # P2 噪声比：振幅单独不进斩波通道（LIFE II：相位斩波后只剩一阶相位项与幅—相交叉项），
    # 故必须联合求解。幅/相配比沿用 LIFE II 表 A.1 的约定 δa = δφ(10 µm)（0.1 % ↔ 0.001 rad）。
    a_per_nm = 2 * np.pi * nm / 10.0e-6
    kp = solve_k(worst("var_ratio", lambda k: ones * k * nm, lambda k: ones * k * a_per_nm, 1.0))
    specs["P2"] = dict(sp_modes=ones * kp * nm, sa_modes=ones * kp * a_per_nm)
    # P3 泄漏/黄道光比；自检：piston 独占预算时应复现 tolerance_core 的 1.2753 nm
    kp = solve_k(worst("leak_zodi", lambda k: ones * k * nm, lambda k: zero, 0.5))
    ka = solve_k(worst("leak_zodi", lambda k: zero, lambda k: ones * k * pc, 0.5))
    kp_full = solve_k(worst("leak_zodi", lambda k: ones * k * nm, lambda k: zero, 1.0))
    # 逐位复现 tolerance_core.solve_tolerance：只用 T₃、σ_ref = 1 nm、200 次抽样、seed = 7
    r7 = np.random.default_rng(7)
    X7 = np.array([r7.normal(0.0, 1e-9, 4) for _ in range(200)])
    e7 = arm_factor(bud["wl"], X7, np.zeros_like(X7))
    s3_id = bud["H3"].sum(axis=(1, 2)).real / 4.0
    C7 = (qform(e7, bud["H3"]).mean(axis=1) - s3_id) / 1e-18
    tc_repro = float(np.sqrt(bud["zodi"] / C7).min() * 1e9)
    specs["P3"] = dict(sp_modes=ones * kp * nm, sa_modes=ones * ka * pc,
                       selfcheck_full_nm=kp_full, selfcheck_tolerance_core_repro_nm=tc_repro)
    # P4 Huber 乐观档
    specs["P4"] = dict(sp_modes=ones * HUBER_OPT["sp_nm"] * nm, sa_modes=ones * HUBER_OPT["sa"])
    # P5 模式感知：先按模式向量判定每个模式属于哪一族，再施对应判据
    #   扣信号型  piston β 模：零深盲视，但一阶进斩波（opd_error (O5)(O8b)）
    #             -> 斩波方差/光子方差 ≤ ½
    #   加噪声型  piston α、twist 模与振幅 α、β、twist 模：抬高泄漏、不单独进斩波
    #             -> 泄漏增量/黄道光：piston 两模式合占 ¼（各 1/8），振幅三模式合占 ¼（各 1/12）
    #   交叉项    振幅 × piston 进斩波（LIFE II）：联合核验，超出则整体收紧振幅模式
    #   共模      piston 共模无物理效应、振幅共模不进零深/斩波：不设限，注入取 0
    E4 = np.eye(4)
    sp5, sa5 = np.zeros(4), np.zeros(4)
    sp5[2] = solve_k(worst("var_ratio", lambda k: E4[2] * k * nm, lambda k: zero, 0.5)) * nm
    for j in (1, 3):
        sp5[j] = solve_k(worst("leak_zodi", lambda k, h=E4[j]: h * k * nm, lambda k: zero, 1 / 8)) * nm
    for j in (1, 2, 3):
        sa5[j] = solve_k(worst("leak_zodi", lambda k: zero, lambda k, h=E4[j]: h * k * pc, 1 / 12)) * pc
    joint = np.max(tol_metrics(bud, sp5, sa5, Zp, Za)["var_ratio"])
    shrink = 1.0
    if joint > 1.0:
        shrink = solve_k(lambda k: np.max(tol_metrics(bud, sp5, sa5 * k, Zp, Za)["var_ratio"]),
                         lo=1e-4, hi=1.0)
        sa5 = sa5 * shrink
    specs["P5"] = dict(sp_modes=sp5, sa_modes=sa5, amp_shrink_for_cross_term=shrink,
                       joint_var_ratio_before_shrink=float(joint))
    # 记录每个范式在三类判据下的实际取值（便于交叉对照）
    for k, s in specs.items():
        m = tol_metrics(bud, s["sp_modes"], s["sa_modes"], Zp, Za)
        s["max_var_ratio"] = float(m["var_ratio"].max())
        s["max_leak_zodi"] = float(m["leak_zodi"].max())
        s["max_null_over_req"] = float((m["null"] / req).max())
        s["arm_rms_piston_nm"] = float(np.sqrt(np.mean(s["sp_modes"][1:] ** 2)) / nm)  # 有效模式
        s["arm_rms_amp_pct"] = float(np.sqrt(np.mean(s["sa_modes"][1:] ** 2)) / pc)
    return specs


# ---------------------------------------------------------------------------
# (Q1) 透射图
# ---------------------------------------------------------------------------
def map_statistics(specs, wl, rng):
    ax_mas = np.linspace(-FOV_MAS, FOV_MAS, NPIX)
    A, B = np.meshgrid(ax_mas * MAS, ax_mas * MAS, indexing="xy")
    G = geo_basis(A, B, wl)
    Zp, Za = rng.standard_normal((NDRAW_MAP, 4)), rng.standard_normal((NDRAW_MAP, 4))
    out = dict(ax_mas=ax_mas, wl=wl)
    for p in PARADIGMS:
        s = specs[p["key"]]
        X = arm_from_modes(Zp * s["sp_modes"])
        D = arm_from_modes(Za * s["sa_modes"])
        E = (1.0 + D) * np.exp(2j * np.pi * X / wl)
        t3_0, _ = trans_from_basis(G, E[0])
        s1 = np.zeros_like(t3_0); c1 = np.zeros_like(t3_0); c2 = np.zeros_like(t3_0)
        for e in E:
            t3, t4 = trans_from_basis(G, e)
            c = t3 - t4
            s1 += t3; c1 += c; c2 += c * c
        mc = c1 / NDRAW_MAP
        out[p["key"] + "_single"] = t3_0
        if p["key"] == "ideal":
            out["ideal_chop"] = t3_0 - trans_from_basis(G, E[0])[1]
        out[p["key"] + "_mean"] = s1 / NDRAW_MAP
        out[p["key"] + "_stdchop"] = np.sqrt(np.maximum(c2 / NDRAW_MAP - mc ** 2, 0.0))
    # 一致性：快速路径与 perturbed_transmission 逐点比对
    s = specs["P1"]
    x0 = arm_from_modes(Zp[0] * s["sp_modes"]); a0 = 1.0 + arm_from_modes(Za[0] * s["sa_modes"])
    r3, _ = perturbed_transmission(A, B, wl, L, Q, pistons=x0, amps=a0)
    out["check_vs_perturbed_transmission"] = float(np.abs(r3 - out["P1_single"]).max())
    return out


def _spec_str(spec, key):
    sp, sa = spec["sp_modes"][1:] * 1e9, spec["sa_modes"][1:] * 1e2
    if np.allclose(sp, sp[0]) and np.allclose(sa, sa[0]):
        return f"σ_p = {sp[0]:.2g} nm，σ_A = {sa[0]:.2g} %"
    return ("σ_p(α/β/tw) = " + "/".join(f"{v:.2g}" for v in sp) + " nm\n"
            "σ_A(α/β/tw) = " + "/".join(f"{v:.2g}" for v in sa) + " %")


def plot_maps(S, specs, fname):
    """第 0 列：理想透射 T₃ 与理想斩波 T₃−T₄（参考）。其余列：相对理想的变化。
    行 1  系综泄漏增量 E[T₃] − T₃,理想（加噪声型的代价）
    行 2  单次实现的增量 T₃ − T₃,理想（带符号）
    行 3  斩波起伏 std[T₃ − T₄]（扣信号型的代价；各列同标尺）
    """
    keys = [p["key"] for p in PARADIGMS]
    ax_ = S["ax_mas"]; ext = [ax_[0], ax_[-1], ax_[0], ax_[-1]]; c0 = len(ax_) // 2
    n = len(keys)
    fig = plt.figure(figsize=(2.05 * n + 1.4, 7.4))
    gs = fig.add_gridspec(3, n + 1, width_ratios=[1] * n + [0.05], wspace=0.08, hspace=0.12)
    axs = np.empty((3, n), object)
    for i in range(3):
        for j in range(n):
            axs[i, j] = fig.add_subplot(gs[i, j], sharex=axs[0, 0] if (i or j) else None,
                                        sharey=axs[0, 0] if (i or j) else None)
            if j:
                axs[i, j].tick_params(labelleft=False)
            if i < 2:
                axs[i, j].tick_params(labelbottom=False)
    cax = [fig.add_subplot(gs[i, n]) for i in range(3)]
    box = dict(fc="w", ec="none", alpha=0.8, pad=1.2)
    t_id = S["ideal_single"]; chop_id = S["ideal_chop"]
    dmean = {k: S[k + "_mean"] - t_id for k in keys[1:]}
    dsing = {k: S[k + "_single"] - t_id for k in keys[1:]}
    sdev = {k: S[k + "_stdchop"] for k in keys[1:]}
    vmax_m = max(np.abs(v).max() for v in dmean.values())
    vmax_s = max(np.abs(v).max() for v in dsing.values())
    from matplotlib.colors import SymLogNorm
    n_s = SymLogNorm(linthresh=vmax_s * 1e-3, vmin=-vmax_s, vmax=vmax_s, base=10)
    n_m = SymLogNorm(linthresh=vmax_m * 1e-3, vmin=-vmax_m, vmax=vmax_m, base=10)
    vmax_d = max(v.max() for v in sdev.values())
    n_d = LogNorm(vmax_d * 1e-4, vmax_d)
    # 第 0 列：理想参考
    im_r0 = axs[0, 0].imshow(np.maximum(t_id, 1e-10), origin="lower", extent=ext, cmap="magma",
                             norm=LogNorm(1e-10, 1.0))
    im_r1 = axs[1, 0].imshow(chop_id, origin="lower", extent=ext, cmap="RdBu_r", vmin=-1, vmax=1)
    axs[2, 0].set_facecolor("#f2f2f2")
    axs[2, 0].text(0.5, 0.5, "理想仪器\nstd ≡ 0", transform=axs[2, 0].transAxes, ha="center", va="center")
    axs[0, 0].set_title("理想仪器（参考）\n行 1：T₃；行 2：T₃−T₄", loc="left", color="#555", fontsize=7)
    for j, p in enumerate(PARADIGMS[1:], start=1):
        k = p["key"]
        im_m = axs[0, j].imshow(dmean[k], origin="lower", extent=ext, cmap="PuOr_r", norm=n_m)
        im_s = axs[1, j].imshow(dsing[k], origin="lower", extent=ext, cmap="PuOr_r", norm=n_s)
        im_d = axs[2, j].imshow(np.maximum(sdev[k], n_d.vmin), origin="lower", extent=ext,
                                cmap="viridis", norm=n_d)
        for i, M in enumerate((dmean[k], dsing[k], sdev[k])):
            axs[i, j].text(0.03, 0.04, f"中心 {M[c0, c0]:.1e}", transform=axs[i, j].transAxes,
                           fontsize=6.5, bbox=box)
        axs[0, j].set_title(p["label"] + "\n" + _spec_str(specs[k], k), loc="left",
                            color=p["color"], fontsize=6.8)
    for i, lab in enumerate(("系综泄漏增量\nE[T₃] − T₃,理想", "单次实现增量\nT₃ − T₃,理想",
                             "斩波起伏\nstd[T₃ − T₄]")):
        axs[i, 0].set_ylabel(f"{lab}\nΔDec (mas)")
    for a in axs[-1, :]:
        a.set_xlabel("ΔRA (mas)")
    for a in axs.flat:
        a.set_xticks([-100, 0, 100]); a.set_yticks([-100, 0, 100])
    for im, cx, vm, lab in ((im_m, cax[0], vmax_m, "E[T₃] − T₃,理想（对称对数）"),
                            (im_s, cax[1], vmax_s, "T₃ − T₃,理想（对称对数）")):
        d1 = 10.0 ** np.floor(np.log10(vm)); d2 = d1 / 100.0
        fig.colorbar(im, cax=cx, label=lab, ticks=[-d1, -d2, 0.0, d2, d1], format="%.0e")
    fig.colorbar(im_d, cax=cax[2], label="std[T₃ − T₄]")
    fig.suptitle(f"λ = {S['wl'] * 1e6:.2f} µm，b = {pes.BASELINE_M:g} m，q = {Q:g}；系综 {NDRAW_MAP} 次；"
                 "第 1–3 行除第 0 列外，各行所有列共用同一色标",
                 x=0.01, ha="left", fontsize=7.5)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# (Q2) 定位
# ---------------------------------------------------------------------------
class Locator:
    """匹配滤波定位：d̃ = W d，τ̃ = W τ；得分 s = ⟨τ̃, d̃⟩/‖τ̃‖（通量已剖面化，限 a>0）。"""

    def __init__(self, bud, kind, Sigma=None):
        self.bud, self.kind = bud, kind
        self.x0 = SEP_MAS * np.cos(np.deg2rad(PA_DEG))
        self.y0 = SEP_MAS * np.sin(np.deg2rad(PA_DEG))
        if kind == "diag":
            N3, N4 = expected_counts(bud, np.zeros((N_PHI, 4)), np.zeros((N_PHI, 4)),
                                     planet_basis(bud, [self.x0], [self.y0])[0])
            self.w = 1.0 / np.sqrt(N3 + N4 + 2 * bud["read_var"])          # (c, t)
        else:
            ev, V = np.linalg.eigh(Sigma)
            self.W = (V / np.sqrt(ev)) @ V.T                                # Σ^(-1/2)
        g = np.arange(-GRID_HALF, GRID_HALF + 1e-9, GRID_STEP)
        GX, GY = np.meshgrid(self.x0 + g, self.y0 + g, indexing="xy")
        self.grid = np.column_stack([GX.ravel(), GY.ravel()])
        T = np.concatenate([self.templates(self.grid[i:i + 64]) for i in range(0, len(self.grid), 64)])
        self.Tn = T.reshape(len(T), -1)
        self.Tn /= np.linalg.norm(self.Tn, axis=1, keepdims=True)

    def white(self, d):
        return d * self.w if self.kind == "diag" else np.einsum("ij,...jt->...it", self.W, d)

    def templates(self, xy):
        G = planet_basis(self.bud, xy[:, 0], xy[:, 1])                       # (g, c, t, 4)
        t3, t4 = trans_from_basis(G, np.ones(4))
        tau = self.bud["n_planet"][None, :, None] * (t3 - t4)
        tau -= tau.mean(axis=2, keepdims=True)
        return self.white(tau)

    def score(self, xy, y):
        t = self.templates(np.atleast_2d(xy))[0]
        return float((t * y).sum() / np.linalg.norm(t))

    def fit(self, d):
        y = self.white(d)
        sc = self.Tn @ y.ravel()
        j = int(np.argmax(sc))
        r = minimize(lambda p: -self.score(p, y), self.grid[j], method="Nelder-Mead",
                     options=dict(xatol=2e-3, fatol=1e-7, maxiter=400))
        edge = (np.abs(r.x - [self.x0, self.y0]) > GRID_HALF).any()
        return r.x - [self.x0, self.y0], -r.fun, bool(edge)

    def crb(self, h=0.05):
        """理想仪器、diag 加权下 (x, y) 的 Cramér–Rao 下限（通量为冗余参数）。"""
        p0 = np.array([self.x0, self.y0])
        t0 = self.templates(p0[None])[0].ravel()
        J = [t0]
        for dv in (np.array([h, 0]), np.array([0, h])):
            J.append((self.templates((p0 + dv)[None])[0].ravel()
                      - self.templates((p0 - dv)[None])[0].ravel()) / (2 * h))
        J = np.column_stack([J[1], J[2], J[0]])                             # 已白化 -> F = JᵀJ
        C = np.linalg.inv(J.T @ J)[:2, :2]
        return float(np.sqrt(np.trace(C))), C


def calibrate_sigma(bud, spec, kind, rng, k=K_CAL):
    """P4：理想参考星（同仪器、无行星）的谱道协方差 Σ（Huber+2025 的白化输入）。"""
    acc = np.zeros((len(bud["wl"]),) * 2)
    for _ in range(k):
        x, da = draw_perturbation(rng, spec, kind)
        d = observe(bud, x, da, None, rng)
        acc += d @ d.T
    return acc / (k * (N_PHI - 1))


def run_localization(bud, specs, m, rng, log=print):
    Gp = planet_basis(bud, [SEP_MAS * np.cos(np.deg2rad(PA_DEG))],
                      [SEP_MAS * np.sin(np.deg2rad(PA_DEG))])[0]
    diag = Locator(bud, "diag")
    crb, _ = diag.crb()
    rows, samples = [], {}
    for p in PARADIGMS:
        for inj in (("own",) if p["key"] == "ideal" else ("own", "common", "swap_est")):
            kind = COMMON_TIME if inj == "common" else p["time"]
            est = p["est"] if inj != "swap_est" else ("diag" if p["est"] == "whiten" else "whiten")
            spec = specs[p["key"]]
            loc = diag
            if est == "whiten":
                loc = Locator(bud, "whiten", calibrate_sigma(bud, spec, kind, rng))
            t0 = time.time()
            res = np.empty((m, 2)); snr = np.empty(m); edge = np.zeros(m, bool)
            for r in range(m):
                x, da = draw_perturbation(rng, spec, kind)
                res[r], snr[r], edge[r] = loc.fit(observe(bud, x, da, Gp, rng))
            ok = ~edge
            e = res[ok]
            r2 = (e ** 2).sum(axis=1)
            brng = np.random.default_rng(0)
            boot = [np.sqrt(r2[brng.integers(0, r2.size, r2.size)].mean()) for _ in range(300)]
            rows.append(dict(paradigm=p["key"], injection=inj, time_model=kind, estimator=est,
                             n=int(ok.sum()), n_edge=int(edge.sum()),
                             rms_mas=float(np.sqrt(r2.mean())), rms_boot_sd_mas=float(np.std(boot)),
                             bias_x_mas=float(e[:, 0].mean()), bias_y_mas=float(e[:, 1].mean()),
                             std_x_mas=float(e[:, 0].std()), std_y_mas=float(e[:, 1].std()),
                             snr_mean=float(snr[ok].mean()), crb_ideal_mas=crb))
            res[edge] = np.nan                              # 落到搜索框外的拟合（错瓣）不进统计
            samples[f"{p['key']}_{inj}"] = res
            log(f"  {p['key']:5s} {inj:6s} {kind:12s} rms={rows[-1]['rms_mas']:.3f} mas "
                f"snr={rows[-1]['snr_mean']:.2f} edge={edge.sum()} ({time.time() - t0:.0f}s)")
    return rows, samples, crb


def cov_ellipse(ax, pts, color, ls, nsig=1.0):
    pts = pts[np.isfinite(pts).all(axis=1)]
    C = np.cov(pts.T)
    ev, V = np.linalg.eigh(C)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(pts.mean(axis=0), 2 * nsig * np.sqrt(ev[1]), 2 * nsig * np.sqrt(ev[0]),
                         angle=ang, fc="none", ec=color, ls=ls, lw=1.2))


def plot_localization(rows, samples, specs, crb, fname, m):
    import pandas as pd

    df = pd.DataFrame(rows)
    n = len(PARADIGMS)
    fig = plt.figure(figsize=(12.5, 6.6))
    gs = fig.add_gridspec(2, n, height_ratios=[1.0, 1.05], hspace=0.42, wspace=0.08)
    lim = 0
    for p in PARADIGMS:
        e = samples[f"{p['key']}_own"]
        lim = max(lim, np.nanpercentile(np.abs(e), 99.5))
    lim = 1.1 * lim
    for j, p in enumerate(PARADIGMS):
        a = fig.add_subplot(gs[0, j])
        e = samples[f"{p['key']}_own"]
        a.scatter(e[:, 0], e[:, 1], s=3, color=p["color"], alpha=0.45, lw=0)
        cov_ellipse(a, e, p["color"], "-")
        if f"{p['key']}_common" in samples:
            cov_ellipse(a, samples[f"{p['key']}_common"], "#333333", "--")
        a.plot(0, 0, "+", color="k", ms=7, mew=1.0)
        a.set_xlim(-lim, lim); a.set_ylim(-lim, lim); a.set_aspect("equal")
        a.set_title(p["label"], loc="left", color=p["color"], fontsize=7)
        a.set_xlabel("ΔRA 误差 (mas)")
        if j == 0:
            a.set_ylabel("ΔDec 误差 (mas)")
        else:
            a.tick_params(labelleft=False)
    fig.text(0.01, 0.965, "a", fontweight="bold", fontsize=11)
    fig.text(0.13, 0.965, f"各范式自身误差模型下的定位误差（每格 n = {m}；实线 1σ 椭圆；"
             "虚线 = 统一注入 静态+1/f 的 1σ 椭圆；+ 为真值）", fontsize=7.5)

    # (b) RMS 定位误差
    a = fig.add_subplot(gs[1, :3])
    xs = np.arange(n)
    sty = (("own", "o", None, -0.2), ("common", "s", "white", 0.0), ("swap_est", "^", "white", 0.2))
    for i, p in enumerate(PARADIGMS):
        for inj, mk, fc, off in sty:
            r = df[(df.paradigm == p["key"]) & (df.injection == inj)]
            if len(r):
                a.errorbar(i + off, r.rms_mas.iloc[0], yerr=r.rms_boot_sd_mas.iloc[0], fmt=mk, ms=6.5,
                           mfc=fc or p["color"], mec=p["color"], ecolor=p["color"], mew=1.4,
                           elinewidth=0.9, capsize=0)
    a.axhline(crb, color="#7f7f7f", ls=":", lw=1)
    a.text(0.5, crb * 0.93, "理想仪器 Cramér–Rao 下限", fontsize=6.5, color="#555", ha="center", va="top")
    a.plot([], [], "o", color="#555", label="按范式自身误差模型注入（自身估计器）")
    a.plot([], [], "s", mfc="white", mec="#555", label="统一注入 静态 + 1/f（自身估计器）")
    a.plot([], [], "^", mfc="white", mec="#555", label="自身误差模型，换估计器（逐点加权与白化互换）")
    a.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.55, 0.02))
    a.set_xticks(xs); a.set_xticklabels([p["label"].split("\n")[0] for p in PARADIGMS], fontsize=6.5)
    a.set_ylabel("RMS 位置误差 (mas)，越低越好")
    a.set_ylim(0, None); a.margins(x=0.06)
    a.set_title("定位误差随斩波通道方差增大；改用白化估计器后各范式回到 Cramér–Rao 下限附近",
                loc="left")
    fig.text(0.01, 0.47, "b", fontweight="bold", fontsize=11)

    # (c) 容限表
    a = fig.add_subplot(gs[1, 3:]); a.axis("off")
    hdr = ["范式", "σ_p (nm)\nα / β / twist", "σ_A (%)\nα / β / twist", "注入时间谱", "斩波方差/\n光子 (max)"]
    cell = []
    for p in PARADIGMS[1:]:
        s = specs[p["key"]]
        cell.append([p["key"],
                     " / ".join(f"{v * 1e9:.2g}" for v in s["sp_modes"][1:]),
                     " / ".join(f"{v * 1e2:.2g}" for v in s["sa_modes"][1:]),
                     TIME_LABEL[p["time"]], f"{s['max_var_ratio']:.2g}"])
    tb = a.table(cellText=cell, colLabels=hdr, loc="center", cellLoc="center")
    tb.auto_set_font_size(False); tb.set_fontsize(6.5); tb.scale(1.0, 1.75)
    for (r, c), cl in tb.get_celld().items():
        cl.set_edgecolor("#cccccc")
        if r > 0 and c == 0:
            cl.get_text().set_color(PARADIGMS[r]["color"]); cl.get_text().set_fontweight("bold")
    a.set_title("各范式定出的误差水平（逐模式 RMS；四臂 i.i.d. 时三模式相等）", loc="left")
    fig.text(0.50, 0.47, "c", fontweight="bold", fontsize=11)
    T = rows and specs.get("_target", {})
    fig.suptitle(f"G2V @ {T.get('distance_pc', 5)} pc，{T.get('planet_temperature', 255)} K 地球孪生，"
                 f"{SEP_MAS:g} mas / PA {PA_DEG:g}°，{INT_HOURS:g} h，{N_PHI} 步；"
                 "估计器：逐谱道去 0ω + 匹配滤波（P4 先白化）",
                 x=0.01, y=1.0, ha="left", fontsize=7.5)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
def main(m=300, quick=False):
    import pandas as pd

    global NDRAW_TOL, NDRAW_MAP, K_CAL
    if quick:
        NDRAW_TOL, NDRAW_MAP, K_CAL = 800, 200, 40
    rng = np.random.default_rng(SEED)
    t0 = time.time()
    bud = budget()
    print(f"budget ready ({time.time() - t0:.0f}s), n_wl={len(bud['wl'])}")

    specs = derive_specs(bud, rng)
    specs["_target"] = {k: v for k, v in bud["target"].items()}
    ser = {k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else vv) for kk, vv in v.items()}
           for k, v in specs.items()}
    json.dump(ser, open(OUT / "paradigm_specs.json", "w"), ensure_ascii=False, indent=1)
    srows = []
    for p in PARADIGMS:
        s = specs[p["key"]]
        srows.append(dict(paradigm=p["key"], criterion=p["crit"], time_model=p["time"], estimator=p["est"],
                          **{f"sp_{n}_nm": s["sp_modes"][i] * 1e9 for i, n in enumerate(MODE_NAMES)},
                          **{f"sa_{n}_pct": s["sa_modes"][i] * 1e2 for i, n in enumerate(MODE_NAMES)},
                          max_var_ratio=s["max_var_ratio"], max_leak_zodi=s["max_leak_zodi"],
                          max_null_over_req=s["max_null_over_req"]))
    pd.DataFrame(srows).to_csv(OUT / "paradigm_specs.csv", index=False)
    print(f"P3 selfcheck: converged {specs['P3']['selfcheck_full_nm']:.4f} nm; "
          f"tolerance_core recipe reproduced {specs['P3']['selfcheck_tolerance_core_repro_nm']:.4f} nm "
          f"(file value {TOL_CORE_NM} nm)")

    for wl in (10.0e-6, float(bud["wl"][0])):
        S = map_statistics(specs, wl, np.random.default_rng(SEED + 1))
        tag = f"{wl * 1e6:.1f}"
        np.savez_compressed(OUT / f"tp_maps_{tag}um.npz", **{k: v for k, v in S.items()})
        plot_maps(S, specs, OUT / f"tp_maps_{tag}um.png")
        print(f"maps {tag} µm done; check vs perturbed_transmission = {S['check_vs_perturbed_transmission']:.1e}")

    rows, samples, crb = run_localization(bud, specs, m, np.random.default_rng(SEED + 2))
    pd.DataFrame(rows).to_csv(OUT / "tp_localization.csv", index=False)
    np.savez_compressed(OUT / "tp_localization_samples.npz", **samples)
    plot_localization(rows, samples, specs, crb, OUT / "tp_localization.png", m)
    print(f"done ({time.time() - t0:.0f}s) -> {OUT}")
    return dict(bud=bud, specs=specs, rows=rows, samples=samples, crb=crb)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--m", type=int, default=300, help="每种情形的 Monte Carlo 观测数")
    ap.add_argument("--quick", action="store_true", help="小样本冒烟测试")
    a = ap.parse_args()
    main(m=a.m, quick=a.quick)
