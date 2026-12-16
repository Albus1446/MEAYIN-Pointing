"""amplitude_error_study.py —— 正态振幅误差：解析框架 + 不同 RMS 下的差分（斩波）透射图
=========================================================================================

与 piston_error_study.py 同一套"定义—注入—传播—评价"流程、同一网格、同一随机种子，
只把误差轴从 e_k = exp(2πi x_k/λ) 换成 A_k = 1 + ε_k，ε_k ~ N(0, σ_A²) 四臂 i.i.d.
（与 tolerance_norm.tex 振幅项口径一致：σ_A 是**场振幅**的相对 RMS，容限 0.20%）。

解析框架（推导见 notebook/amplitude_error_analytic.md）
----------------------------------------------------------
记 c_k 为第 k 臂的复因子（振幅误差时 c_k = A_k 为实数），按两个 Bracewell 对写
    S_A = (c0+c3)/2, D_A = (c0−c3)/2,   S_B = (c1+c2)/2, D_B = (c1−c2)/2,
    u = 2πLα/λ, w = 2πqLβ/λ,
    a = D_A cos u + i S_A sin u,   b = D_B cos u + i S_B sin u,
则对任意 c_k **精确**成立
    T₃ = ¼(|a|²+|b|²) + ½ T_dif,   T₄ = ¼(|a|²+|b|²) − ½ T_dif,
    T_dif = T₃ − T₄ = Im(e^{2iw} a b*).
piston 论文的 (d_A, d_B, Δs) 闭式就是 c_k = e^{iφ_k} 时的特例；振幅误差时 c_k 实，得
    T_dif = sin2w·[D_A D_B cos²u + S_A S_B sin²u] + cos2w·sin u cos u·(S_A D_B − D_A S_B).

输出：output/amp/amp_gauss/
  amp_gauss_diffmaps.png / .npz   不同 σ_A 下的差分图（单次实现、偏差、系综平均、起伏）
  amp_mode_diffmaps.png           四个振幅模式与四个 piston 模式的一阶差分响应（对照）
  amp_scaling.png / .csv          轴上/离轴解析式与 MC 的标度核对，含振幅×piston 交叉项
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm, TwoSlopeNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gradio_visualization"))

from nulling_ext.transmission import perturbed_transmission  # noqa: E402
from nulling_ext.opd_error import PISTON_MODES  # noqa: E402
from transmission_maps import BASELINE_M, RATIO_Q, MAS  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "output" / "amp" / "amp_gauss"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

L = BASELINE_M / 2.0
Q = RATIO_Q
XK = np.array([L, L, -L, -L])
YK = np.array([Q * L, -Q * L, -Q * L, Q * L])
A3 = 0.5 * np.array([1.0, 1j, -1j, -1.0])
A4 = 0.5 * np.array([1.0, -1j, 1j, -1.0])
MODE_NAMES = ("common", "alpha", "beta", "twist")
EM = np.stack([PISTON_MODES[m] for m in MODE_NAMES])        # (模式, 臂)，行正交归一

TOL_PCT = 0.20                     # 振幅容限（tolerance_norm.tex，G2V@5 pc，4.10 µm）
MAP_WL = 10.0e-6
# 三档：容限；与 piston λ/200、λ/20 等轴上泄漏的振幅（σ_A = 2πσ_δ/λ）
MAP_LEVELS_PCT = [TOL_PCT, 100 * 2 * np.pi / 200, 100 * 2 * np.pi / 20]
MAP_LEVEL_NOTES = ["振幅容限", "等效 piston λ/200", "等效 piston λ/20"]
FOV_MAS, NPIX, NDRAW_MAP = 180.0, 241, 1500
SEED = 20260927


# ---------------------------------------------------------------------------
# 基本传播（与 piston_error_study 相同，只是复因子换成实振幅）
# ---------------------------------------------------------------------------
def geo_basis(alpha, beta, wl):
    ph = 2 * np.pi * (np.multiply.outer(alpha, XK) + np.multiply.outer(beta, YK)) / wl
    return np.exp(1j * ph)


def trans_from_basis(G, c):
    """G(...,4) 与复因子 c(...,4) -> (T3, T4)。"""
    v = G * c
    return np.abs(v @ A3) ** 2 / 4.0, np.abs(v @ A4) ** 2 / 4.0


def uw(alpha, beta, wl):
    return 2 * np.pi * L * alpha / wl, 2 * np.pi * Q * L * beta / wl


def pair_form(c, u, w):
    """解析框架：任意复因子 c(4,) -> (T3, T4, Tdif)，精确。"""
    SA, DA = (c[0] + c[3]) / 2, (c[0] - c[3]) / 2
    SB, DB = (c[1] + c[2]) / 2, (c[1] - c[2]) / 2
    a = DA * np.cos(u) + 1j * SA * np.sin(u)
    b = DB * np.cos(u) + 1j * SB * np.sin(u)
    td = np.imag(np.exp(2j * w) * a * np.conj(b))
    base = (np.abs(a) ** 2 + np.abs(b) ** 2) / 4
    return base + td / 2, base - td / 2, td


def amp_mean_T3(t3_ideal, s):
    """E[T₃] = T₃⁰ + σ_A²/4（全视场均匀底，精确）。"""
    return t3_ideal + s ** 2 / 4


def amp_std_chop(u, w, s):
    """std[T_dif] 精确闭式（ε_k i.i.d. 正态），ν = σ_A²/2。"""
    nu = s ** 2 / 2
    su, cu, s2w, c2w = np.sin(u), np.cos(u), np.sin(2 * w), np.cos(2 * w)
    var = s2w ** 2 * (cu ** 4 * nu ** 2 + su ** 4 * (2 * nu + nu ** 2)) \
        + c2w ** 2 * su ** 2 * cu ** 2 * 2 * nu * (1 + nu)
    return np.sqrt(var)


def self_check():
    """快速路径 vs 内核 perturbed_transmission；解析框架 vs 快速路径（含复因子）。"""
    rng = np.random.default_rng(1)
    a = rng.uniform(-150, 150, 500) * MAS
    b = rng.uniform(-150, 150, 500) * MAS
    G = geo_basis(a, b, MAP_WL)
    u, w = uw(a, b, MAP_WL)
    worst = 0.0
    for _ in range(5):
        A = 1 + rng.normal(0, 0.1, 4)
        x = rng.normal(0, 200e-9, 4)
        c = A * np.exp(2j * np.pi * x / MAP_WL)
        t3, t4 = trans_from_basis(G, c)
        r3, r4 = perturbed_transmission(a, b, MAP_WL, L, Q, pistons=x, amps=A)
        p3, p4, pd = pair_form(c, u, w)
        worst = max(worst, *(np.abs(z).max() for z in (t3 - r3, t4 - r4, p3 - t3, p4 - t4,
                                                       pd - (t3 - t4))))
    assert worst < 1e-12, worst
    return worst


# ---------------------------------------------------------------------------
# 差分图：单次实现 / 偏差 / 系综平均 / 起伏
# ---------------------------------------------------------------------------
def map_statistics(ndraw=NDRAW_MAP, npix=NPIX, seed=SEED):
    ax_mas = np.linspace(-FOV_MAS, FOV_MAS, npix)
    Aa, Bb = np.meshgrid(ax_mas * MAS, ax_mas * MAS, indexing="xy")
    G = geo_basis(Aa, Bb, MAP_WL)
    u, w = uw(Aa, Bb, MAP_WL)
    t3_id, t4_id = trans_from_basis(G, np.ones(4))
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((ndraw, 4))
    u0 = U[0] / np.sqrt(np.mean(U[0] ** 2))      # 单次实现：保留共模（振幅共模有物理效应）
    out = dict(ax_mas=ax_mas, t3_ideal=t3_id, chop_ideal=t3_id - t4_id,
               levels_pct=np.array(MAP_LEVELS_PCT), u0=u0, u0_modes=EM @ u0)
    for j, pct in enumerate(MAP_LEVELS_PCT):
        s = pct / 100
        t3, t4 = trans_from_basis(G, 1 + u0 * s)
        out[f"{j}_single_chop"] = t3 - t4
        s1 = np.zeros_like(t3_id); c1 = np.zeros_like(t3_id); c2 = np.zeros_like(t3_id)
        for z in U:
            t3, t4 = trans_from_basis(G, 1 + z * s)
            c = t3 - t4
            s1 += t3; c1 += c; c2 += c * c
        out[f"{j}_meanT3"] = s1 / ndraw
        out[f"{j}_meanchop"] = c1 / ndraw
        out[f"{j}_stdchop"] = np.sqrt(np.maximum(c2 / ndraw - (c1 / ndraw) ** 2, 0))
        out[f"{j}_stdchop_an"] = amp_std_chop(u, w, s)
    return out


def _fmt_vec(v):
    return "(" + ", ".join(f"{x:+.2f}" for x in v) + ")"


def plot_diffmaps(S, fname):
    lv = S["levels_pct"]; ax = S["ax_mas"]; ext = [ax[0], ax[-1], ax[0], ax[-1]]
    c = len(ax) // 2
    ic = np.argmin(np.abs(ax - 0.0)); ioff = np.argmin(np.abs(ax - 60.0))   # 离轴核对点 (60, 60) mas
    fig, axs = plt.subplots(4, len(lv), figsize=(3.4 * len(lv) + 1.4, 12.6),
                            constrained_layout=True)
    box = dict(fc="w", ec="none", alpha=0.8, pad=1.5)
    for j, pct in enumerate(lv):
        s = pct / 100
        # (1) 单次实现差分图
        M = S[f"{j}_single_chop"]
        im_a = axs[0, j].imshow(M, origin="lower", extent=ext, cmap="RdBu_r",
                                norm=TwoSlopeNorm(0, -1, 1))
        axs[0, j].text(0.03, 0.04, "ε = " + _fmt_vec(S["u0"] * pct) + " %\n"
                       f"中心 {M[c, c]:.1e}", transform=axs[0, j].transAxes, fontsize=7.2,
                       va="bottom", bbox=box)
        axs[0, j].set_title(f"σ_A = {pct:.3g}%（{MAP_LEVEL_NOTES[j]}）", loc="left", fontsize=9.5)
        # (2) 偏差 ΔT_dif = 单次 − 理想
        dM = M - S["chop_ideal"]
        vmax = np.abs(dM).max()
        im_b = axs[1, j].imshow(dM / s, origin="lower", extent=ext, cmap="PuOr_r",
                                norm=TwoSlopeNorm(0, -1.2, 1.2))
        axs[1, j].text(0.03, 0.04, f"max|ΔT_dif| {vmax:.2e}\n中心 {dM[c, c]:.0e}",
                       transform=axs[1, j].transAxes, fontsize=7.2, bbox=box)
        # (3) 系综平均 E[T3]
        E3 = S[f"{j}_meanT3"]
        im_c = axs[2, j].imshow(np.maximum(E3, 1e-9), origin="lower", extent=ext, cmap="magma",
                                norm=LogNorm(1e-9, 1.0))
        axs[2, j].text(0.03, 0.04, f"中心 {E3[c, c]:.3e}\n解析 σ_A²/4 = {s ** 2 / 4:.3e}\n"
                       f"max|E[T_dif]−T_dif⁰| {np.abs(S[f'{j}_meanchop'] - S['chop_ideal']).max():.1e}",
                       transform=axs[2, j].transAxes, fontsize=7.2, bbox=box)
        # (4) 起伏 std[T_dif]
        sg = S[f"{j}_stdchop"]; sa = S[f"{j}_stdchop_an"]
        lo = sg.max() * 1e-4
        im_d = axs[3, j].imshow(np.maximum(sg, lo), origin="lower", extent=ext, cmap="viridis",
                                norm=LogNorm(lo, sg.max()))
        axs[3, j].text(0.03, 0.04, f"(60,60) mas: MC {sg[ioff, ioff]:.2e} / 解析 {sa[ioff, ioff]:.2e}\n"
                       f"零线 (0,60): MC {sg[ioff, ic]:.1e} / 解析 {sa[ioff, ic]:.1e}",
                       transform=axs[3, j].transAxes, fontsize=7.0, bbox=box)
        fig.colorbar(im_d, ax=axs[3, j], shrink=0.85, location="bottom", pad=0.02,
                     label="std[T₃ − T₄]")
    fig.colorbar(im_a, ax=axs[0, :], shrink=0.7, location="right", label="T_dif = T₃ − T₄")
    fig.colorbar(im_b, ax=axs[1, :], shrink=0.7, location="right", label="ΔT_dif / σ_A（单次 − 理想，按 σ_A 归一）")
    fig.colorbar(im_c, ax=axs[2, :], shrink=0.7, location="right", label="E[T₃]")
    labs = ["单次实现 T_dif", "偏差 ΔT_dif/σ_A", "系综平均 E[T₃]", "差分起伏 std[T_dif]"]
    for i, lab in enumerate(labs):
        axs[i, 0].set_ylabel(f"{lab}\nΔDec (mas)")
    for a in axs[-1, :]:
        a.set_xlabel("ΔRA (mas)")
    for a in axs.flat:
        a.set_xticks([-150, 0, 150]); a.set_yticks([-150, 0, 150])
    fig.suptitle(f"λ = {MAP_WL * 1e6:g} µm，b = {BASELINE_M:g} m，q = {Q:g}；四臂 A_k = 1+ε_k，"
                 f"ε_k ~ N(0, σ_A²)，系综 {NDRAW_MAP} 次；第 2 行按 σ_A 归一后三列相同即为一阶线性区",
                 x=0.01, ha="left", fontsize=9)
    fig.savefig(fname, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 模式分解：一阶差分响应 ∂T_dif/∂(模式系数)，振幅与 piston 对照
# ---------------------------------------------------------------------------
def mode_maps(npix=NPIX, h=1e-6):
    ax_mas = np.linspace(-FOV_MAS, FOV_MAS, npix)
    Aa, Bb = np.meshgrid(ax_mas * MAS, ax_mas * MAS, indexing="xy")
    G = geo_basis(Aa, Bb, MAP_WL)
    u, w = uw(Aa, Bb, MAP_WL)
    R = dict(ax_mas=ax_mas)
    # 振幅一阶解析式（模式系数 m，臂 ε = m·e_mode）
    an_amp = dict(common=np.sin(2 * w) * np.sin(u) ** 2,        # 2·(1/2)·sin²u sin2w：等比缩放
                  alpha=np.zeros_like(u), beta=np.zeros_like(u),
                  twist=-0.5 * np.sin(2 * u) * np.cos(2 * w))
    an_pis = dict(common=np.zeros_like(u),
                  alpha=0.5 * np.sin(2 * u) * np.sin(2 * w),
                  beta=np.sin(u) ** 2 * np.cos(2 * w),
                  twist=np.zeros_like(u))
    for m, e in zip(MODE_NAMES, EM):
        tp, mp = trans_from_basis(G, 1 + h * e), trans_from_basis(G, 1 - h * e)
        R[f"amp_{m}"] = ((tp[0] - tp[1]) - (mp[0] - mp[1])) / (2 * h)
        ph = h * e                                                         # 相位 h·e rad
        tp, mp = trans_from_basis(G, np.exp(1j * ph)), trans_from_basis(G, np.exp(-1j * ph))
        R[f"pis_{m}"] = ((tp[0] - tp[1]) - (mp[0] - mp[1])) / (2 * h)
        R[f"amp_{m}_err"] = np.abs(R[f"amp_{m}"] - an_amp[m]).max()
        R[f"pis_{m}_err"] = np.abs(R[f"pis_{m}"] - an_pis[m]).max()
    # 二阶（只在一阶为零的振幅模式上有意义）
    h2 = 1e-3
    for m, e in zip(MODE_NAMES, EM):
        tp, mp = trans_from_basis(G, 1 + h2 * e), trans_from_basis(G, 1 - h2 * e)
        t0 = trans_from_basis(G, np.ones(4))
        R[f"amp2_{m}"] = ((tp[0] - tp[1]) + (mp[0] - mp[1]) - 2 * (t0[0] - t0[1])) / (2 * h2 ** 2)
    R["amp2_an"] = dict(common=np.sin(2 * w) * np.sin(u) ** 2 / 4,
                        alpha=np.sin(2 * w) * np.cos(u) ** 2 / 4,
                        beta=-np.sin(2 * w) * np.sin(u) ** 2 / 4,
                        twist=-np.sin(2 * w) * np.cos(u) ** 2 / 4)
    for m in MODE_NAMES:
        R[f"amp2_{m}_err"] = np.abs(R[f"amp2_{m}"] - R["amp2_an"][m]).max()
    return R


def plot_mode_maps(R, fname):
    ax = R["ax_mas"]; ext = [ax[0], ax[-1], ax[0], ax[-1]]
    fig, axs = plt.subplots(3, 4, figsize=(14.2, 10.6), constrained_layout=True)
    rows = [("amp", "振幅模式 一阶 ∂T_dif/∂m"), ("amp2", "振幅模式 二阶 ½∂²T_dif/∂m²"),
            ("pis", "piston 模式 一阶 ∂T_dif/∂m (1/rad)")]
    form_amp = dict(common="sin²u·sin2w（等比缩放）", alpha="≡ 0", beta="≡ 0",
                    twist="−½ sin2u·cos2w")
    form_amp2 = dict(common="+¼ sin²u·sin2w", alpha="+¼ cos²u·sin2w",
                     beta="−¼ sin²u·sin2w", twist="−¼ cos²u·sin2w")
    form_pis = dict(common="≡ 0", alpha="½ sin2u·sin2w", beta="sin²u·cos2w", twist="≡ 0")
    box = dict(fc="w", ec="none", alpha=0.85, pad=1.5)
    for i, (key, lab) in enumerate(rows):
        for j, m in enumerate(MODE_NAMES):
            M = R[f"{key}_{m}"]
            vm = max(np.abs(M).max(), 1e-12)
            im = axs[i, j].imshow(M, origin="lower", extent=ext, cmap="RdBu_r",
                                  norm=TwoSlopeNorm(0, -1.0, 1.0))
            f = (form_amp if key == "amp" else form_amp2 if key == "amp2" else form_pis)[m]
            axs[i, j].text(0.03, 0.04, f"解析 {f}\nmax|数值| {vm:.2g}，|数值−解析| {R[f'{key}_{m}_err']:.0e}",
                           transform=axs[i, j].transAxes, fontsize=7.2, bbox=box)
            if i == 0:
                axs[i, j].set_title(f"{m}  e = {_fmt_vec(EM[j] * 2)}/2", loc="left", fontsize=9.5)
            if j == 0:
                axs[i, j].set_ylabel(f"{lab}\nΔDec (mas)")
            axs[i, j].set_xticks([-150, 0, 150]); axs[i, j].set_yticks([-150, 0, 150])
            axs[i, j].axvline(0, color="k", lw=0.4, ls=":")
    for a in axs[-1, :]:
        a.set_xlabel("ΔRA (mas)")
    fig.colorbar(im, ax=axs, shrink=0.5, location="right", label="差分响应系数")
    fig.suptitle(f"差分透射 T_dif 对四个正交模式的逐阶响应（λ = {MAP_WL * 1e6:g} µm；u = 2πLα/λ，w = 2πqLβ/λ；"
                 "竖点线为零线 α = 0）", x=0.01, ha="left", fontsize=9.5)
    fig.savefig(fname, dpi=170)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 标度核对：轴上零深、离轴起伏、振幅×piston 交叉项
# ---------------------------------------------------------------------------
def scaling_check(ndraw=20000, seed=SEED + 1):
    rng = np.random.default_rng(seed)
    sig = np.geomspace(1e-4, 0.3, 14)
    a_off, b_off = 60 * MAS, 60 * MAS
    u_off, w_off = uw(np.array(a_off), np.array(b_off), MAP_WL)
    G0 = geo_basis(np.array(0.0), np.array(0.0), MAP_WL)
    Go = geo_basis(np.array(a_off), np.array(b_off), MAP_WL)
    rows = []
    Z = rng.standard_normal((ndraw, 4))
    Zp = rng.standard_normal((ndraw, 4))
    sp_rad = 2 * np.pi * 1.2753e-9 / MAP_WL            # piston 容限对应相位（10 µm）
    for s in sig:
        c = 1 + Z * s
        t3, t4 = trans_from_basis(G0, c)
        o3, o4 = trans_from_basis(Go, c)
        # 交叉项：振幅 σ_A + piston（容限）同时注入
        cc = c * np.exp(1j * Zp * sp_rad)
        x3, x4 = trans_from_basis(G0, cc)
        xp3, xp4 = trans_from_basis(G0, np.exp(1j * Zp * sp_rad))
        rows.append(dict(sigma_A=s, mc_onaxis_meanT3=t3.mean(), an_onaxis_meanT3=s ** 2 / 4,
                         mc_onaxis_maxabs_chop=np.abs(t3 - t4).max(),
                         mc_off_std_chop=(o3 - o4).std(), an_off_std_chop=float(amp_std_chop(u_off, w_off, s)),
                         an_off_std_chop_lin=float(s * np.abs(np.sin(u_off)) *
                                                   np.sqrt(np.sin(2 * w_off) ** 2 * np.sin(u_off) ** 2 +
                                                           np.cos(2 * w_off) ** 2 * np.cos(u_off) ** 2)),
                         mc_cross_onaxis_std_chop=(x3 - x4).std(),
                         mc_pistononly_onaxis_std_chop=(xp3 - xp4).std(),
                         an_cross_onaxis_std_chop=s * sp_rad / np.sqrt(2)))
    return rows, sp_rad, (float(u_off), float(w_off))


def plot_scaling(rows, sp_rad, fname):
    s = np.array([r["sigma_A"] for r in rows]) * 100
    g = lambda k: np.array([r[k] for r in rows])
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    axs[0].loglog(s, g("mc_onaxis_meanT3"), "o", color="#1f1f1f", ms=4, label="MC E[T₃(0,0)]")
    axs[0].loglog(s, g("an_onaxis_meanT3"), "-", color="#C44E52", label="解析 σ_A²/4（精确）")
    axs[0].loglog(s, np.maximum(g("mc_onaxis_maxabs_chop"), 1e-20), "x", color="#4C72B0", ms=4,
                  label="MC max|T_dif(0,0)|（恒为 0，画在 1e-20）")
    axs[0].set_title("(a) 轴上：零深与差分", loc="left")
    axs[1].loglog(s, g("mc_off_std_chop"), "o", color="#1f1f1f", ms=4, label="MC")
    axs[1].loglog(s, g("an_off_std_chop"), "-", color="#C44E52", label="解析（精确）")
    axs[1].loglog(s, g("an_off_std_chop_lin"), "--", color="#8172B2", label="一阶 ∝σ_A")
    axs[1].set_title("(b) 离轴 (60,60) mas：std[T_dif]", loc="left")
    axs[2].loglog(s, g("mc_cross_onaxis_std_chop"), "o", color="#1f1f1f", ms=4,
                  label="MC 振幅 + piston(1.28 nm)")
    axs[2].loglog(s, g("an_cross_onaxis_std_chop"), "-", color="#C44E52",
                  label="解析交叉项 σ_A·σ_φ/√2")
    axs[2].axhline(g("mc_pistononly_onaxis_std_chop")[0], color="#4C72B0", ls=":",
                   label="仅 piston（三阶）")
    axs[2].set_title("(c) 轴上 std[T_dif]：振幅×piston 交叉", loc="left")
    for a in axs:
        a.set_xlabel("σ_A (%)"); a.grid(alpha=0.3, which="both", lw=0.4); a.legend(fontsize=7.5)
        a.axvline(TOL_PCT, color="0.5", lw=0.8, ls="--")
    axs[0].set_ylabel("透射率")
    fig.suptitle(f"λ = {MAP_WL * 1e6:g} µm，每点 {20000} 次抽样；灰虚线为振幅容限 0.20%",
                 x=0.01, ha="left", fontsize=9)
    fig.savefig(fname, dpi=170)
    plt.close(fig)


def main():
    import csv, json
    w = self_check()
    print(f"self_check worst = {w:.1e}")
    S = map_statistics()
    np.savez_compressed(OUT / "amp_gauss_diffmaps.npz", **S)
    plot_diffmaps(S, OUT / "amp_gauss_diffmaps.png")
    R = mode_maps()
    plot_mode_maps(R, OUT / "amp_mode_diffmaps.png")
    rows, sp_rad, uw_off = scaling_check()
    with open(OUT / "amp_scaling.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader(); wr.writerows(rows)
    plot_scaling(rows, sp_rad, OUT / "amp_scaling.png")
    c = len(S["ax_mas"]) // 2
    summ = dict(self_check=w, u0=S["u0"].tolist(), u0_modes=S["u0_modes"].tolist(),
                levels_pct=list(MAP_LEVELS_PCT),
                center_meanT3=[float(S[f"{j}_meanT3"][c, c]) for j in range(3)],
                center_meanT3_an=[(p / 100) ** 2 / 4 for p in MAP_LEVELS_PCT],
                max_bias_chop=[float(np.abs(S[f"{j}_meanchop"] - S["chop_ideal"]).max()) for j in range(3)],
                max_dchop_single=[float(np.abs(S[f"{j}_single_chop"] - S["chop_ideal"]).max()) for j in range(3)],
                std_relerr_median=[float(np.median(np.abs(S[f"{j}_stdchop"] / np.maximum(S[f"{j}_stdchop_an"], 1e-30) - 1)
                                                   [S[f"{j}_stdchop_an"] > 1e-3 * S[f"{j}_stdchop_an"].max()]))
                                   for j in range(3)],
                std_max=[float(S[f"{j}_stdchop"].max()) for j in range(3)],
                std_max_an=[float(S[f"{j}_stdchop_an"].max()) for j in range(3)],
                mode_err={k: float(v) for k, v in R.items() if k.endswith("_err")},
                piston_tol_rad_10um=sp_rad)
    json.dump(summ, open(OUT / "amp_summary.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
