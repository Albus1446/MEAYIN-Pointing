"""pointing_modal_chain.py —— 指向误差的模式传递链：物理量 → 模式系数 → 通道 → 判据 → 逐波长容限

全部由 ``nulling_ext/modal_budget.py`` 的解析二阶矩给出（无光学 MC）；场景同 coupling_common
（G2V @ 5 pc、100 mas / PA 45°、31 谱道、10 h / 360 步、b = 14.5 m、q = 6、D = 4 m）。

传递链（Jacobian 与时间属性；k = 2π/λ，σ_t = πDσ_θ/λ，κ = ⟨ρ²⟩_W/4）
  视线偏置 α₀   → p_α = 2kLα₀                → 总泄漏（二阶）              阵列系 0ω；天球固定 DC+2ω
  视线偏置 β₀   → p_β = 2kqLβ₀               → 斩波（一阶，经恒星盘 E_geo） 阵列系 0ω（逐道扣均值可去）；天球固定 1ω
  视线抖动 σ    → p_α、p_β 方差               → 泄漏（α）+ 逐步斩波方差（β）
  波束抖动 σ_θ  → a_α,a_β,a_tw 方差 4κ²σ_t⁴；a_common 均值 −4κσ_t²
                                              → 泄漏（∝σ_θ⁴）+ 通光损失（∝σ_θ²）
  杠杆臂 ℓ      → 各相位模式方差 (kℓσ_θ)²       → 泄漏（α、tw）+ 逐步斩波方差（β，∝ℓ²σ_θ²）
  交叉          p_α × a_tw、p_tw × a_α         → 斩波（二阶交叉；视线偏置天球固定时落 1ω）

产出（output/modal_budget/）
  pointing_modal_chain.png      (a) 传递链示意；(b) 视线偏置容限 vs λ；(c) 视线抖动；(d) 波束抖动 × 杠杆臂
  pointing_modal_jacobian.csv   每条链的系数（4.10 µm 数值）、阶次、谐波、判据
  pointing_modal_tolerance_by_wl.csv
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for p in (HERE.parent, HERE, HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))

import coupling_common as cc  # noqa: E402
from nulling_ext import modal_budget as mb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = cc.REPO / "output" / "modal_budget"
OUT.mkdir(parents=True, exist_ok=True)
UAS = mb.MAS * 1e-3
PA_SKY = 0.5            # 天球固定偏置的位置角（rad），结果对其不敏感（逐步口径）


def per_wl_tol(B, make, crit, xs, planet=None):
    """在网格 xs 上评估判据，对每个谱道插值求比值 = 1 的位置（对数内插）。"""
    R = np.array([B.evaluate([make(x)], planet=planet)[crit] for x in xs])
    tol = np.full(R.shape[1], np.inf)
    for j in range(R.shape[1]):
        k = np.where(R[:, j] >= 1)[0]
        if len(k) == 0:
            continue
        i = k[0]
        if i == 0:
            tol[j] = xs[0]
            continue
        tol[j] = np.exp(np.interp(0.0, np.log(R[i - 1:i + 1, j]), np.log(xs[i - 1:i + 1])))
    return tol


def run():
    b = cc.load_budget("G2V")
    rt = mb.ResponseTable.from_budget(b, L=cc.L, q=cc.Q, n_t=cc.N_PHI)
    B = mb.Budget(rt)
    planet = mb.planet_chop_template(b, rt, sep_mas=cc.SEP_MAS, pa_deg=cc.PA_DEG)
    xs = np.logspace(-3, 3.3, 64)            # µas
    xm = np.logspace(-1.5, 2.2, 48)          # mas

    def bj(x, lev):
        return mb.BeamJitter(sigma=x * mb.MAS, D=cc.D_AP, lever=np.tile([lev, 0.0], (4, 1)), n_draw=8000)

    C = {}
    C["los_a0_leak"] = per_wl_tol(B, lambda x: mb.LOSOffset(alpha0=x * UAS), "r_leak", xs)
    C["los_sky_leak"] = per_wl_tol(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA_SKY, frame="sky"), "r_leak", xs)
    C["los_sky_bias"] = per_wl_tol(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA_SKY, frame="sky"), "r_bias", xs)
    C["los_sky_mf"] = per_wl_tol(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA_SKY, frame="sky"), "r_mf", xs, planet)
    C["los_sky_bias_trkB"] = per_wl_tol(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA_SKY, frame="sky",
                                                                  tracker="B"), "r_bias", xs)
    C["los_jit_leak"] = per_wl_tol(B, lambda x: mb.LOSJitter(x * UAS), "r_leak", xs)
    C["los_jit_var"] = per_wl_tol(B, lambda x: mb.LOSJitter(x * UAS), "r_var", xs)
    for lev, tag in ((0.0, "0"), (0.01, "1cm"), (0.05, "5cm")):
        C[f"bj_{tag}_leak"] = per_wl_tol(B, lambda x: bj(x, lev), "r_leak", xm)
        C[f"bj_{tag}_var"] = per_wl_tol(B, lambda x: bj(x, lev), "r_var", xm)
    C["bj_thru"] = per_wl_tol(B, lambda x: bj(x, 0.0), "r_thru", xm)
    return b, rt, C


def jacobian_rows(rt):
    i = 0
    wl = rt.wl[i]; k = 2 * np.pi / wl; Sg = rt.S0[i] / 2
    sig_t_per_mas = np.pi * cc.D_AP * mb.MAS / wl
    kap = 0.0996
    return [
        ["视线偏置 α₀", "p_α", f"2kL·α₀ = {k * 2 * cc.L * UAS:.3e} rad/µas", "总泄漏", 2,
         f"ΔS/S_geo = {0.5 * rt.HS[i, 1, 1] / Sg:.1f}·p_α²", "阵列系 0ω；天球固定 DC+2ω", "加噪声型"],
        ["视线偏置 β₀", "p_β", f"2kqL·β₀ = {k * 2 * cc.Q * cc.L * UAS:.3e} rad/µas", "斩波", 1,
         f"C/S_geo = {rt.gC[i, 2] / Sg:.3f}·p_β", "阵列系 0ω（可扣除）；天球固定 1ω", "扣信号型"],
        ["波束抖动 σ_θ", "a_α,a_β,a_tw（方差）", f"Var = 4κ²σ_t⁴，σ_t = {sig_t_per_mas:.4f}/mas", "总泄漏", 4,
         f"ΔS/S_geo = {0.5 * rt.HS[i, 5, 5] / Sg:.1f}·Σ Var(a_α,a_tw)", "逐步随机", "加噪声型"],
        ["波束抖动 σ_θ", "a_common（均值）", f"−4κσ_t²（κ = {kap}）", "通光（行星信号）", 2,
         "损失 ≈ 4κσ_t²", "逐步随机（均值为常数）", "扣信号型（通光）"],
        ["杠杆臂 ℓ（指向镜偏心/模场偏心）", "全部相位模式（方差）", "Var(p_m) = (kℓσ_θ)²", "斩波（经 p_β）+ 泄漏（经 p_α,p_tw）", 2,
         f"Var[C]/S_geo² = {(rt.gC[i, 2] / Sg) ** 2:.2f}·Var(p_β)", "逐步随机", "扣信号型 + 加噪声型"],
        ["交叉：视线偏置 α₀ × 振幅 twist", "p_α·a_tw", "", "斩波", 2,
         f"C/S_geo = {rt.HC[i, 1, 7] / Sg:.0f}·p_α·a_tw", "天球固定时 1ω", "扣信号型"],
        ["交叉：piston twist × 振幅 α", "p_tw·a_α", "", "斩波", 2,
         f"C/S_geo = {rt.HC[i, 3, 5] / Sg:.0f}·p_tw·a_α", "随源", "扣信号型"],
    ]


STY = dict(color="#333")


def plot(rt, C, fname):
    wl = rt.wl * 1e6
    fig = plt.figure(figsize=(13.2, 7.4))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.25, 1, 1], hspace=0.38, wspace=0.32)
    # (a) 传递链示意
    a0 = fig.add_subplot(gs[:, 0]); a0.axis("off"); a0.set_xlim(0, 10.5); a0.set_ylim(0, 12)
    cols = dict(p="#0072B2", a="#D55E00", x="#6a3d9a", g="#555555")

    def box(x, y, w, h, txt, c, fs=7.2):
        a0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08", fc="white", ec=c, lw=1.3))
        a0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=c)

    def arr(x1, y1, x2, y2, c):
        a0.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.0))
    a0.text(0.2, 11.6, "物理指向量", fontsize=8, **STY); a0.text(3.7, 11.6, "模式系数", fontsize=8, **STY)
    a0.text(7.0, 11.6, "通道 / 判据", fontsize=8, **STY)
    box(0.1, 9.9, 2.8, 1.1, "视线偏置 α₀\n（沿消零基线）", cols["p"])
    box(0.1, 8.1, 2.8, 1.1, "视线偏置 β₀\n（沿成像基线）", cols["p"])
    box(0.1, 5.6, 2.8, 1.5, "波束抖动 σ_θ\n（单孔径 tip/tilt）", cols["a"])
    box(0.1, 3.3, 2.8, 1.3, "杠杆臂 ℓ\n（转轴/模场偏心）", cols["p"])
    box(3.6, 10.0, 2.4, 0.9, "p_α = 2kLα₀", cols["p"])
    box(3.6, 8.2, 2.4, 0.9, "p_β = 2kqLβ₀", cols["p"])
    box(3.6, 6.4, 2.4, 0.9, "a_α, a_β, a_tw\nVar ∝ σ_θ⁴", cols["a"], 6.8)
    box(3.6, 5.1, 2.4, 0.9, "a_common\n均值 ∝ −σ_θ²", cols["a"], 6.8)
    box(3.6, 3.4, 2.4, 1.0, "p_α, p_β, p_tw\nVar ∝ ℓ²σ_θ²", cols["p"], 6.8)
    box(6.6, 9.2, 3.4, 1.4, "总泄漏 S（二阶）\n加噪声型\nΔS ≤ 2N_zodi", cols["g"], 6.4)
    box(6.6, 6.4, 3.4, 1.8, "斩波 C（扣信号型）\n一阶：仅 p_β（×E_geo）\n二阶：p_α·a_tw\n与 p_tw·a_α", cols["x"], 6.3)
    box(6.6, 4.6, 3.4, 1.1, "通光（行星信号）\n损失 ≤ η_max", cols["a"], 6.4)
    arr(2.9, 10.45, 3.6, 10.45, cols["p"]); arr(2.9, 8.65, 3.6, 8.65, cols["p"])
    arr(2.9, 6.6, 3.6, 6.85, cols["a"]); arr(2.9, 6.1, 3.6, 5.55, cols["a"])
    arr(2.9, 3.95, 3.6, 3.9, cols["p"])
    arr(6.0, 10.45, 6.6, 10.0, cols["p"]); arr(6.0, 8.65, 6.6, 7.6, cols["p"])
    arr(6.0, 6.85, 6.6, 9.5, cols["a"]); arr(6.0, 6.85, 6.6, 7.0, cols["x"])
    arr(6.0, 5.55, 6.6, 5.1, cols["a"])
    arr(6.0, 3.9, 6.6, 6.7, cols["p"]); arr(6.0, 3.9, 6.6, 9.3, cols["p"])
    a0.text(0.1, 2.3, "时间属性：阵列系静态 → 0ω（斩波逐道扣均值可去）；\n天球固定 → 泄漏 DC+2ω、斩波 1ω（扣不掉）；\n"
                      "逐步随机 → 斩波逐步方差。\n合成：同模式确定性量系数相加；独立随机量协方差相加。",
            fontsize=7, color="#333", va="top", linespacing=1.6)
    a0.text(0.4, 12.25, "指向误差的模式传递链", fontsize=9, color="#111")
    a0.text(-0.02, 1.01, "a", transform=a0.transAxes, fontweight="bold", fontsize=11, va="bottom")

    def curve(ax, key, lab, col, ls="-", lw=1.6):
        y = np.where(np.isfinite(C[key]), C[key], np.nan)
        ax.semilogy(wl, y, ls, color=col, lw=lw, label=lab)

    # (b) 视线偏置
    ax = fig.add_subplot(gs[0, 1])
    curve(ax, "los_a0_leak", "阵列系 α₀：泄漏", "#0072B2")
    curve(ax, "los_sky_leak", "天球固定 Δ：泄漏", "#56B4E9", "--")
    curve(ax, "los_sky_bias", "天球固定 Δ：斩波 1ω（逐步）", "#D55E00", lw=2.0)
    curve(ax, "los_sky_mf", "天球固定 Δ：斩波 1ω（匹配滤波）", "#E69F00", "--")
    ax.text(0.03, 0.04, "阵列系 β₀：斩波落 0ω，逐道扣除后不设限", transform=ax.transAxes, fontsize=6.5, color="#555")
    ax.set_ylabel("允许幅度 (µas)"); ax.set_xlabel("波长 (µm)")
    ax.set_title("视线偏置：4.1 µm 处斩波判据比泄漏判据严约 20 倍", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.3, loc="upper left")
    ax.text(-0.14, 1.04, "b", transform=ax.transAxes, fontweight="bold", fontsize=11)
    # (c) 视线抖动
    ax = fig.add_subplot(gs[0, 2])
    curve(ax, "los_jit_leak", "泄漏（经 p_α）", "#0072B2")
    curve(ax, "los_jit_var", "逐步斩波方差（经 p_β）", "#D55E00", lw=2.0)
    ax.set_ylabel("逐轴 RMS (µas)"); ax.set_xlabel("波长 (µm)")
    ax.set_title("视线抖动：β 方向决定容限", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left")
    ax.text(-0.14, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=11)
    # (d) 波束抖动
    ax = fig.add_subplot(gs[1, 1:])
    curve(ax, "bj_0_leak", "泄漏，ℓ = 0（∝σ_θ⁴）", "#0072B2")
    curve(ax, "bj_1cm_leak", "泄漏，ℓ = 1 cm", "#0072B2", "--", 1.2)
    curve(ax, "bj_5cm_leak", "泄漏，ℓ = 5 cm", "#0072B2", ":", 1.2)
    curve(ax, "bj_1cm_var", "逐步斩波方差，ℓ = 1 cm", "#D55E00", "--", 1.8)
    curve(ax, "bj_5cm_var", "逐步斩波方差，ℓ = 5 cm", "#D55E00", ":", 1.8)
    curve(ax, "bj_thru", "通光损失 1 %（a_common）", "#009E73")
    ax.text(0.99, 0.04, "ℓ = 0 时斩波方差为 0（纯振幅不单独进斩波）", transform=ax.transAxes, fontsize=6.5, color="#555", ha="right")
    ax.set_ylim(1.0, 400)
    ax.set_ylabel("逐轴 RMS σ_θ (mas)"); ax.set_xlabel("波长 (µm)")
    ax.set_title("波束抖动：杠杆臂把它从\"振幅、四次方\"变成\"相位、经 β 模一阶进斩波\"", loc="left", fontsize=8)
    ax.legend(frameon=False, fontsize=6.5, ncol=2, loc="upper left")
    ax.text(-0.065, 1.04, "d", transform=ax.transAxes, fontweight="bold", fontsize=11)
    fig.suptitle("G2V @ 5 pc，b = 14.5 m，q = 6，D = 4 m，10 h / 360 步；判据：泄漏 ≤ 2N_zodi、斩波 ≤ 光子噪声、"
                 "通光损失 ≤ 1 %；匹配滤波口径取行星 100 mas / PA 45°；曲线断开处 = 在扫描上限内未超标", x=0.01, ha="left", fontsize=7.5)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    cc.setup_style()
    b, rt, C = run()
    with open(OUT / "pointing_modal_jacobian.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["物理源", "激发模式", "Jacobian（4.10 µm）", "通道", "阶次（对物理量）", "响应系数（4.10 µm）", "时间属性", "判据类型"])
        w.writerows(jacobian_rows(rt))
    with open(OUT / "pointing_modal_tolerance_by_wl.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        keys = list(C)
        w.writerow(["wl_um"] + keys)
        for j, x in enumerate(rt.wl):
            w.writerow([f"{x * 1e6:.4f}"] + [f"{C[k][j]:.6g}" for k in keys])
    plot(rt, C, OUT / "pointing_modal_chain.png")
    return b, rt, C


if __name__ == "__main__":
    main()
