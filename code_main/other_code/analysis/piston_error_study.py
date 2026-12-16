"""piston_error_study.py —— 正态 piston 误差：不同 RMS 下的透射图 + 对行星观测的影响
=====================================================================================

回答两个问题：
  (Q1) 逐臂 piston ~ N(0, σ²)，σ 取三档时，X 阵列的透射图如何变化？
  (Q2) 这些变化传到行星观测（匹配滤波 SNR、噪声膨胀、逐谱道系统误差）后的代价是多少？

物理模型（推导见 nulling_ext/opd_error.py 模块头与 paper/sec_piston_error.tex）
-------------------------------------------------------------------------------
* piston 定义：条纹跟踪闭环后的逐臂残差光程 x_k（k=0..3，单位 m），是外光程、内光程、
  延迟线残差、热漂移等全部来源之和；只有臂间差分进入零深。
* 分布：x_k ~ N(0, σ²)，四臂独立同分布（与 tolerance_core.mc_leakage:196 同口径）。
* 注入：v_k = G_k(α,β)·e_k，G_k = exp[2πi(x_k^geo α + y_k^geo β)/λ]，e_k = exp(2πi x_k/λ)；
  w₃ = a₃·v，w₄ = a₄·v，a₃ = ½(1, i, −i, −1)，a₄ = ½(1, −i, i, −1)，T = |w|²/4
  —— 与 nulling_ext.transmission.perturbed_transmission 逐点一致（self_check 断言 < 1e-12）。
* 恒星盘泄露的精确二次型：Σ_p m_p T₃(p) = e^† H₃ e / 4，H₃_jk = Σ_p m_p (a₃_j G_pj)^* (a₃_k G_pk)，
  每次抽样只需 4×4 运算，可做大样本 MC 而不失精度（self_check 同样断言）。
* 时间结构的两个极限：
    fast   逐自转步（dt = 100 s）独立抽样，步内视为常数（= 内核 random 模式）
    static 整段观测（10 h）一次抽样，全程不变

输出：output/opd/piston_gauss/
  piston_gauss_maps.png / .npz          透射图（Q1）
  piston_gauss_planet.png / .csv        行星观测影响（Q2）
  piston_gauss_sysratio.csv             逐波长 系统/光子 方差比
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gradio_visualization"))

from nulling_ext.transmission import perturbed_transmission  # noqa: E402
from nulling_ext.noise_budget import InstrumentNoiseConfig, instrument_photon_rates  # noqa: E402
from transmission_maps import BASELINE_M, RATIO_Q, MAS  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "output" / "opd" / "piston_gauss"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

L = BASELINE_M / 2.0
Q = RATIO_Q
XK = np.array([L, L, -L, -L])
YK = np.array([Q * L, -Q * L, -Q * L, Q * L])
A3 = 0.5 * np.array([1.0, 1j, -1j, -1.0])
A4 = 0.5 * np.array([1.0, -1j, 1j, -1.0])

TOL_NM = 1.2753                    # 相位容限（zodi 判据，G2V@5 pc，4.10 µm）
MAP_WL = 10.0e-6                   # 透射图波长（与 transmission_maps.py 一致）
MAP_LEVELS_NM = [TOL_NM, 50.0, 500.0]
MAP_LEVEL_NOTES = ["相位容限", "λ/200", "λ/20"]
FOV_MAS, NPIX, NDRAW_MAP = 180.0, 241, 1500
SEP_MAS, PA_DEG, N_PHI, INT_HOURS = 100.0, 0.0, 360, 10.0
PLANET_LEVELS_NM = [0.5, TOL_NM, 3.0, 10.0, 30.0]
M_REAL = 1500
SEED = 20260927
C_FAST, C_STATIC = "#1f1f1f", "#4C72B0"


# ---------------------------------------------------------------------------
# 基本传播
# ---------------------------------------------------------------------------
def draw_pistons(rng, size, s_nm):
    """逐臂正态 piston [m]。"""
    return rng.standard_normal(size) * s_nm * 1e-9


def geo_basis(alpha, beta, wl):
    """G_k(α,β)，末轴为采集器 k。"""
    ph = 2 * np.pi * (np.multiply.outer(alpha, XK) + np.multiply.outer(beta, YK)) / wl
    return np.exp(1j * ph)


def trans_from_basis(G, e):
    """G(...,4) 与 e(4,) 或可广播形状 -> (T3, T4)。"""
    v = G * e
    w3 = v @ A3
    w4 = v @ A4
    return np.abs(w3) ** 2 / 4.0, np.abs(w4) ** 2 / 4.0


def hermitian_forms(G, weight):
    """恒星盘二次型 H₃、H₄：Σ_p m_p T(p) = e^† H e / 4。G:(P,4)，weight:(P,)。"""
    B3 = G * A3
    B4 = G * A4
    H3 = np.einsum("p,pj,pk->jk", weight, B3.conj(), B3)
    H4 = np.einsum("p,pj,pk->jk", weight, B4.conj(), B4)
    return H3, H4


def self_check():
    """快速路径与内核一致性、二次型精确性。"""
    rng = np.random.default_rng(1)
    a = rng.uniform(-150, 150, 500) * MAS
    b = rng.uniform(-150, 150, 500) * MAS
    G = geo_basis(a, b, MAP_WL)
    m = rng.uniform(0, 1, a.size)
    H3, H4 = hermitian_forms(G, m)
    worst = 0.0
    for _ in range(5):
        x = rng.normal(0, 200e-9, 4)
        e = np.exp(2j * np.pi * x / MAP_WL)
        t3, t4 = trans_from_basis(G, e)
        r3, r4 = perturbed_transmission(a, b, MAP_WL, L, Q, pistons=x)
        worst = max(worst, np.abs(t3 - r3).max(), np.abs(t4 - r4).max())
        for H, r in ((H3, r3), (H4, r4)):
            s = np.real(e.conj() @ H @ e) / 4.0
            worst = max(worst, abs(s - (m * r).sum()) / (m * r).sum())
    assert worst < 1e-12, worst
    return worst


# ---------------------------------------------------------------------------
# (Q1) 透射图
# ---------------------------------------------------------------------------
def map_statistics(ndraw=NDRAW_MAP, npix=NPIX, seed=SEED):
    """单次实现 + 系综平均 E[T₃] + 斩波起伏 std[T₃−T₄]；各 σ 共用同一组单位样本。"""
    ax_mas = np.linspace(-FOV_MAS, FOV_MAS, npix)
    A, B = np.meshgrid(ax_mas * MAS, ax_mas * MAS, indexing="xy")
    G = geo_basis(A, B, MAP_WL)
    t3_id, t4_id = trans_from_basis(G, np.ones(4))
    rng = np.random.default_rng(seed)
    U = rng.standard_normal((ndraw, 4))
    u0 = U[0] - U[0].mean()                       # 单次实现：去共模后按逐臂 RMS 归一
    u0 = u0 / np.sqrt(np.mean(u0 ** 2))
    out = dict(ax_mas=ax_mas, t3_ideal=t3_id, chop_ideal=t3_id - t4_id,
               levels_nm=np.array(MAP_LEVELS_NM), u0=u0)
    for j, s_nm in enumerate(MAP_LEVELS_NM):
        e0 = np.exp(2j * np.pi * u0 * s_nm * 1e-9 / MAP_WL)
        out[f"{j}_single_T3"], _ = trans_from_basis(G, e0)
        s1 = np.zeros_like(t3_id); c1 = np.zeros_like(t3_id); c2 = np.zeros_like(t3_id)
        for u in U:
            e = np.exp(2j * np.pi * u * s_nm * 1e-9 / MAP_WL)
            t3, t4 = trans_from_basis(G, e)
            c = t3 - t4
            s1 += t3; c1 += c; c2 += c * c
        out[f"{j}_meanT3"] = s1 / ndraw
        mc = c1 / ndraw
        out[f"{j}_stdchop"] = np.sqrt(np.maximum(c2 / ndraw - mc ** 2, 0))
    return out


def plot_maps(S, fname):
    """行：单次实现 T₃ / 系综平均 E[T₃] / 斩波起伏 std[T₃−T₄]；列：σ。"""
    lv = S["levels_nm"]; ax = S["ax_mas"]; ext = [ax[0], ax[-1], ax[0], ax[-1]]
    fig, axs = plt.subplots(3, len(lv), figsize=(3.3 * len(lv) + 1.3, 9.4),
                            constrained_layout=True)
    c = len(ax) // 2
    box = dict(fc="w", ec="none", alpha=0.75, pad=1.5)
    for j, s_nm in enumerate(lv):
        x0 = S["u0"] * s_nm
        for i, (key, row_lab) in enumerate(((f"{j}_single_T3", "单次实现 T₃"),
                                            (f"{j}_meanT3", "系综平均 E[T₃]"))):
            M = S[key]
            im0 = axs[i, j].imshow(np.maximum(M, 1e-9), origin="lower", extent=ext,
                                   cmap="magma", norm=LogNorm(1e-9, 1.0))
            txt = f"中心 {M[c, c]:.2e}"
            if i == 0:
                txt = "δ = (" + ", ".join(f"{v:+.3g}" for v in x0) + ") nm\n" + txt
            else:
                txt += f"\n解析 π²σ²/λ² = {np.pi ** 2 * (s_nm * 1e-9) ** 2 / MAP_WL ** 2:.2e}"
            axs[i, j].text(0.03, 0.04, txt, transform=axs[i, j].transAxes, fontsize=7.5,
                           va="bottom", bbox=box)
            if j == 0:
                axs[i, j].set_ylabel(f"{row_lab}\nΔDec (mas)")
        axs[0, j].set_title(f"σ = {s_nm:g} nm（{MAP_LEVEL_NOTES[j]}）", loc="left")
        sg = S[f"{j}_stdchop"]
        im1 = axs[2, j].imshow(np.maximum(sg, sg.max() * 1e-4), origin="lower", extent=ext,
                               cmap="viridis", norm=LogNorm(sg.max() * 1e-4, sg.max()))
        axs[2, j].text(0.03, 0.04, f"中心 {sg[c, c]:.2e}", transform=axs[2, j].transAxes,
                       fontsize=7.5, bbox=box)
        fig.colorbar(im1, ax=axs[2, j], shrink=0.85, location="bottom", pad=0.02,
                     label="std[T₃ − T₄]")
    fig.colorbar(im0, ax=axs[:2, :], shrink=0.5, location="right", label="T₃")
    axs[2, 0].set_ylabel("斩波起伏 std[T₃−T₄]\nΔDec (mas)")
    for a in axs[-1, :]:
        a.set_xlabel("ΔRA (mas)")
    for a in axs.flat:
        a.set_xticks([-150, 0, 150]); a.set_yticks([-150, 0, 150])
    fig.suptitle(f"λ = {MAP_WL * 1e6:g} µm，b = {BASELINE_M:g} m，q = {Q:g}；四臂 δ_k ~ N(0, σ²)，"
                 f"系综 {NDRAW_MAP} 次抽样；模式 3 暗输出", x=0.01, ha="left", fontsize=9)
    fig.savefig(fname, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# (Q2) 行星观测
# ---------------------------------------------------------------------------
def budget():
    """OSM 正演 + 噪声预算；与 opd_waterfall.budget 同口径，另加恒星盘二次型与行星几何基。"""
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
    H3 = np.empty((len(wl), 4, 4), complex); H4 = np.empty_like(H3)
    psi = np.linspace(0.0, 2 * np.pi, N_PHI, endpoint=False)
    ang = np.deg2rad(PA_DEG) - psi
    a_p, b_p = SEP_MAS * np.cos(ang) * MAS, SEP_MAS * np.sin(ang) * MAS
    Gp = np.empty((len(wl), N_PHI, 4), complex)
    for i, w in enumerate(wl):
        Gs = geo_basis(P["a_s"].ravel(), P["b_s"].ravel(), w)
        H3[i], H4[i] = hermitian_forms(Gs, P["map_star"][i].ravel() * scale[i])
        Gp[i] = geo_basis(a_p, b_p, w)
    return dict(wl=wl, scale=scale, n_planet=fgamma * scale,
                n_const=(P["lz3_id"] + P["ez3_id"]) * eff * dt + therm * dt + dark * dt,
                read_var=float(ncfg.read_noise ** 2 * ncfg.pixels_per_bin),
                H3=H3, H4=H4, Gp=Gp)


def expected_counts(bud, x, planet=True):
    """x: (N_PHI,4) 逐步 piston [m] -> 期望计数 N3, N4 (n_wl, N_PHI)。"""
    wl = bud["wl"]
    e = np.exp(2j * np.pi * x[None, :, :] / wl[:, None, None])        # (c,t,4)
    s3 = np.einsum("ctj,cjk,ctk->ct", e.conj(), bud["H3"], e).real / 4.0
    s4 = np.einsum("ctj,cjk,ctk->ct", e.conj(), bud["H4"], e).real / 4.0
    N3 = s3 + bud["n_const"][:, None]
    N4 = s4 + bud["n_const"][:, None]
    if planet:
        t3p, t4p = trans_from_basis(bud["Gp"], e)
        N3 = N3 + bud["n_planet"][:, None] * t3p
        N4 = N4 + bud["n_planet"][:, None] * t4p
    return N3, N4


def analyst_model(bud):
    """分析者的模型：理想仪器下的行星模板与光子噪声方差。"""
    z = np.zeros((N_PHI, 4))
    N3, N4 = expected_counts(bud, z, planet=True)
    t3p, t4p = trans_from_basis(bud["Gp"], np.ones(4))
    tau = bud["n_planet"][:, None] * (t3p - t4p)
    tau = tau - tau.mean(axis=1, keepdims=True)
    var = N3 + N4 + 2 * bud["read_var"]
    norm = np.sqrt((tau ** 2 / var).sum())
    return tau, var, norm


def snr_hat(d, model):
    tau, var, norm = model
    d = d - d.mean(axis=1, keepdims=True)                             # 拟合并扣除逐道 DC
    return float((tau * d / var).sum() / norm)


def simulate(bud, model, s_nm, regime, planet, rng, m=M_REAL):
    out = np.empty(m)
    for r in range(m):
        if regime == "fast":
            x = draw_pistons(rng, (N_PHI, 4), s_nm)
        else:
            x = np.broadcast_to(draw_pistons(rng, (1, 4), s_nm), (N_PHI, 4))
        N3, N4 = expected_counts(bud, x, planet=planet)
        d = (rng.poisson(N3) - rng.poisson(N4)
             + rng.normal(0, np.sqrt(bud["read_var"]), N3.shape)
             - rng.normal(0, np.sqrt(bud["read_var"]), N3.shape))
        out[r] = snr_hat(d, model)
    return out


def sys_ratio(bud, s_nm, rng, n=4000):
    """逐波长：恒星斩波计数的步间方差 / 光子方差（fast 极限）；另给平均泄露增量 / 理想泄露。"""
    x = draw_pistons(rng, (n, 4), s_nm)
    wl = bud["wl"]
    e = np.exp(2j * np.pi * x[None] / wl[:, None, None])
    c = np.einsum("ctj,cjk,ctk->ct", e.conj(), bud["H3"] - bud["H4"], e).real / 4.0
    s = np.einsum("ctj,cjk,ctk->ct", e.conj(), bud["H3"] + bud["H4"], e).real / 4.0
    s_id = (bud["H3"] + bud["H4"]).sum(axis=(1, 2)).real / 4.0      # e ≡ 1 时的几何泄露
    photon = s.mean(axis=1) + 2 * bud["n_const"] + 2 * bud["read_var"]
    return dict(var_ratio=c.var(axis=1) / photon,
                leak_excess=(s.mean(axis=1) - s_id) / (2 * bud["n_const"]))


def run_planet(bud):
    model = analyst_model(bud)
    rows, samples = [], {}
    rng = np.random.default_rng(SEED + 1)
    base0 = simulate(bud, model, 0.0, "fast", False, rng)
    base1 = simulate(bud, model, 0.0, "fast", True, rng)
    samples[("ideal", 0.0)] = (base0, base1)

    def row(regime, s_nm, h0, h1):
        return dict(regime=regime, sigma_nm=s_nm, snr_true=model[2],
                    h1_mean=h1.mean(), h1_std=h1.std(), h0_std=h0.std(),
                    p_det_5=np.mean(h1 > 5.0), p_fa_5=np.mean(h0 > 5.0))

    rows.append(row("ideal", 0.0, base0, base1))
    for regime in ("fast", "static"):
        for s_nm in PLANET_LEVELS_NM:
            h0 = simulate(bud, model, s_nm, regime, False, rng)
            h1 = simulate(bud, model, s_nm, regime, True, rng)
            samples[(regime, s_nm)] = (h0, h1)
            rows.append(row(regime, s_nm, h0, h1))
    return rows, samples


def plot_planet(rows, samples, bud, ratios, fname):
    import pandas as pd
    df = pd.DataFrame(rows)
    ideal = df[df.regime == "ideal"].iloc[0]
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.0), constrained_layout=True)
    cm = plt.get_cmap("viridis")
    # (a) 逐波长 系统/光子 方差比（fast）
    a = axs[0]
    for k, s_nm in enumerate(PLANET_LEVELS_NM):
        a.loglog(bud["wl"] * 1e6, ratios[s_nm]["var_ratio"], color=cm(k / (len(PLANET_LEVELS_NM) - 0.5)),
                 lw=2.0 if s_nm == TOL_NM else 1.2, label=f"σ = {s_nm:g} nm")
    a.axhline(1.0, color="#8c8c8c", ls=":", lw=1)
    a.text(18.2, 1.4, "= 光子噪声", fontsize=7.5, color="#777", ha="right", va="bottom")
    a.set_xlabel("波长 (µm)"); a.set_ylabel("恒星斩波步间方差 / 光子方差")
    a.set_title("逐步独立：系统起伏在短波端最先超过光子噪声", loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="lower left")
    a.set_xticks([4, 6, 10, 18]); a.set_xticklabels(["4", "6", "10", "18"])
    # (b) 噪声膨胀因子 std[SNR | H0] vs σ
    a = axs[1]
    for regime, col, mk, lab in (("fast", C_FAST, "o", "逐步独立（100 s）"),
                                 ("static", C_STATIC, "s", "整段静态（10 h）")):
        sub = df[df.regime == regime]
        a.loglog(sub.sigma_nm, sub.h0_std, "-", marker=mk, ms=5, color=col, label=lab)
    a.axhline(ideal.h0_std, color="#8c8c8c", lw=0.8, ls=":")
    a.axvline(TOL_NM, color="#bbbbbb", lw=0.8)
    a.text(TOL_NM * 1.08, 6, "相位容限", fontsize=7.5, color="#777")
    a.set_xlabel("逐臂 piston RMS σ (nm)"); a.set_ylabel("无行星时 SNR 估计的标准差")
    a.set_title("噪声膨胀：时间结构决定代价", loc="left")
    a.legend(frameon=False, fontsize=8, loc="upper left")
    # (c) 有行星时 SNR 估计的分布（fast）
    a = axs[2]
    bins = np.linspace(-15, 45, 121)
    show = [("ideal", 0.0, "#bbbbbb", "理想仪器")] + \
        [("fast", s, cm(k / (len(PLANET_LEVELS_NM) - 0.5)), f"σ = {s:g} nm")
         for k, s in enumerate(PLANET_LEVELS_NM) if s in (TOL_NM, 10.0, 30.0)]
    for regime, s_nm, col, lab in show:
        h1 = samples[(regime, s_nm)][1]
        a.hist(h1, bins=bins, histtype="step", color=col, lw=1.5, density=True,
               label=f"{lab}：{h1.mean():.1f} ± {h1.std():.1f}")
    a.axvline(ideal.snr_true, color="#C44E52", ls="--", lw=1)
    a.axvline(5.0, color="#8c8c8c", ls=":", lw=1)
    a.text(5.3, 0.33, "5σ 阈值", fontsize=7.5, color="#777")
    a.set_xlabel("匹配滤波 SNR 估计（有行星）"); a.set_ylabel("概率密度")
    a.set_title("逐步独立：信号无偏，散布随 σ 增大", loc="left")
    a.legend(frameon=False, fontsize=7.5, loc="upper right")
    a.set_ylim(0, 0.45)
    for ax_, L_ in zip(axs, "abc"):
        ax_.text(-0.12, 1.06, L_, transform=ax_.transAxes, fontweight="bold", fontsize=11)
    fig.savefig(fname, dpi=180)
    plt.close(fig)


def main():
    import pandas as pd
    chk = self_check()
    S = map_statistics()
    np.savez_compressed(OUT / "piston_gauss_maps.npz", **S)
    plot_maps(S, OUT / "piston_gauss_maps.png")

    bud = budget()
    rng = np.random.default_rng(SEED + 2)
    ratios, rr = {}, []
    for s_nm in PLANET_LEVELS_NM:
        ratios[s_nm] = sys_ratio(bud, s_nm, rng)
        for i, w in enumerate(bud["wl"]):
            rr.append(dict(sigma_nm=s_nm, wl_um=w * 1e6, var_ratio=ratios[s_nm]["var_ratio"][i],
                           leak_excess_over_bg=ratios[s_nm]["leak_excess"][i]))
    pd.DataFrame(rr).to_csv(OUT / "piston_gauss_sysratio.csv", index=False)
    rows, samples = run_planet(bud)
    pd.DataFrame(rows).to_csv(OUT / "piston_gauss_planet.csv", index=False)
    plot_planet(rows, samples, bud, ratios, OUT / "piston_gauss_planet.png")
    return dict(check=chk, S=S, bud=bud, ratios=ratios, rows=rows, samples=samples)


if __name__ == "__main__":
    main()
