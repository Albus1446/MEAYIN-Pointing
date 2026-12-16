"""paper_figs.py —— 论文《觅音 X 型阵列的指向误差》统一期刊版式重绘
=====================================================================================
统一规范：成图宽 16 cm（= 正文宽）、字号 8/7/6 pt（PingFang SC）、面板标签 (a)(b)…、
模式、观测量和热图色标统一由 figure_colors.py 定义。线型和标记区分工况。
图内不放标题行与代码名，参数与说明一律写进图注。

数据来源（与原各分析脚本一致，数值未改动）：
  图 1  analysis/transmission_maps.transmission_grid（λ = 10 µm；b = 14.5 m 及 8/22/36 m）
  图 2/3 analysis/paper_fig_modes.py（图 3 数据 amplitude_error_study.mode_maps）
  模式投影和数值验证分别由 pointing_modal_proof.render_figures 生成
  图 5  beta_mode_schematic.py 的计算部分（tolerance_core + nulling_ext），内嵌于本文件 beta_data()
  图 6  pointing_modal_chain.run()（模式叠加引擎，约 15 s）
  图 7  output/modal_budget/modal_validation.csv、modal_validation_combos.csv
  图 8  pointing_modal_tolerance.Calculator（config/pointing_budget_example.toml，约 30 s）
  图 9  output/modal_budget/baseline_sweep/pointing_tol_vs_baseline.csv（analysis/pointing_baseline_sweep.py，约 4 min）

用法：python analysis/paper_figs.py [输出目录，默认 paper/pointing_modal/figures]
"""
from __future__ import annotations
import os, sys, time, tomllib
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for p in (HERE.parent, HERE, HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))
import paper_fig_modes as pfm                  # noqa: E402
import figure_colors as colors                 # noqa: E402
import transmission_maps as tm                 # noqa: E402
import pointing_modal_proof as pmp             # noqa: E402
import pointing_modal_chain as pmc             # noqa: E402
import pointing_modal_tolerance as pmt         # noqa: E402
import tolerance_core as tc                    # noqa: E402
from nulling_ext.transmission import perturbed_transmission as ptr   # noqa: E402
from nulling_ext.opd_error import chop_bias_firstorder                # noqa: E402

REPO = HERE.parents[2]
OUTMB = REPO / "output" / "modal_budget"


def style():
    """各模块导入时会改 rcParams（如 image.origin），出图前一律复位。"""
    mpl.rcdefaults(); pfm.style(); mpl.rcParams.update({"axes.spines.top": True, "axes.spines.right": True})


C_MODE = {m[0]: m[2] for m in pfm.MODES}
C_LEAK, C_CHOP = colors.LEAKAGE, colors.CHOP
C_BIAS, C_THRU = colors.BIAS, colors.THROUGHPUT
C_SRC = {"los_offset_sky": "#E69F00", "los_offset_array": "#E69F00", "los_jitter": "#56B4E9",
         "beam_jitter": "#009E73", "piston_iid": "#7a7a7a", "amplitude_iid": "#CC79A7"}


def letter(fig, ax, s, dx=-0.0, dy=0.0, x=None, y=None):
    bb = ax.get_position()
    fig.text(bb.x0 + dx if x is None else x, bb.y1 + 0.012 + dy if y is None else y, f"({s})",
             fontsize=9, fontweight="semibold", ha="left", va="bottom")


# ---------------------------------------------------------------- 图 5 数据（源自 beta_mode_schematic.py）
def beta_data():
    MAS = np.pi / 180 / 3600 / 1e3
    L, Q = 14.5 / 2, 6.0
    P = tc.prep_target(tc.target_from_preset("G2V", ang_sep_arcsec=0.1, ang_pa_deg=0.0))
    wl = float(P["wl"][0]); m = P["map_star"][0]; As, Bs = P["a_s"], P["b_s"]
    pat = {"alpha": np.array([1, 1, -1, -1.]), "beta": np.array([1, -1, -1, 1.])}
    t3i, t4i = ptr(As, Bs, wl, L, Q); Ngeo = (m * t3i).sum(); S0 = (m * (t3i + t4i)).sum()
    avals = np.linspace(-5, 5, 101); cur = {}
    for k, v in pat.items():
        S, C = [], []
        for a in avals:
            t3, t4 = ptr(As, Bs, wl, L, Q, pistons=a * 1e-9 * v)
            S.append((m * (t3 + t4)).sum()); C.append((m * (t3 - t4)).sum())
        cur[k] = dict(dS=(np.array(S) - S0) / S0, C=np.array(C) / Ngeo)
    fo = [chop_bias_firstorder(As, Bs, m, wl, L, Q, a * 1e-9 * pat["beta"])[0] / Ngeo for a in avals]
    W = 3.0; ax_ = np.linspace(-W, W, 301); AA, BB = np.meshgrid(ax_ * MAS, ax_ * MAS, indexing="xy")
    T3m, T4m = ptr(AA, BB, wl, L, Q)
    return dict(W=W, ax_=ax_, T3m=T3m, T4m=T4m, CH=T3m - T4m, rs=0.93, b0=0.6, avals=avals, cur=cur, fo=fo, wl=wl)


COMBO_LAB = ['静态 α 模 piston + 阵列系 $\\alpha_0$（同号）\n泄露', '静态 α 模 piston + 阵列系 $\\alpha_0$（反号）\n泄露', '天球系 Δ + 静态 twist 振幅\n系统残差', '波束抖动 $\\ell=1$ cm + 独立 piston\n斩波方差', '视线抖动 + 波束抖动 + 静态 twist 振幅\n斩波方差']
SRC_LAB = {'los_offset_sky': '视线偏置（天球系）', 'los_offset_array': '视线偏置（阵列系）', 'los_jitter': '视线抖动', 'beam_jitter': '波束抖动（$\\ell=1$ cm）', 'piston_iid': 'piston 残差', 'amplitude_iid': '振幅失配'}
SC_STY_LIST = [
    ('视线偏置 $\\alpha_0$（阵列系）· 泄露', '#E69F00', '-', 'o'),
    ('视线偏置 Δ（天球系）· 系统残差', '#E69F00', (0, (4, 2)), 's'),
    ('视线抖动 · 斩波方差', '#56B4E9', '-', 'D'),
    ('波束抖动 $\\ell=0$ · 泄露', '#009E73', '-', 'o'),
    ('波束抖动 $\\ell=0$ · 通光', '#009E73', (0, (4, 2)), 's'),
    ('波束抖动 $\\ell=1$ cm · 斩波方差', '#009E73', ':', '^'),
]


FIG1_WL = 10.0e-6                 # 图 1 波长
FIG1_B_REF = 14.5                  # 参考基线（m）
FIG1_B_ROW2 = (8.0, 22.0, 36.0)    # 变基线示例（m），与 pointing_baseline_sweep.py 的扫描范围一致


def fig1(path):
    """觅音 4+1 理想透射图。三类图共用同一发散色标（白 = 0、同色 = 同值），
    第 2 行为同一波长下不同消零基线的差分透射图（觅音变基线）。"""
    style()
    cmap = colors.SIGNED; norm = TwoSlopeNorm(0, -1, 1)

    def grid(b):
        ax_mas, _, T3, T4, ch = tm.transmission_grid(wl=FIG1_WL, baseline=b, npix=601)
        pk = max(T3.max(), T4.max())
        return ax_mas, T3 / pk, T4 / pk, ch / pk
    fig = plt.figure(figsize=(6.3, 4.55))
    gs = GridSpec(2, 4, figure=fig, width_ratios=[1, 1, 1, 0.05], wspace=0.10, hspace=0.42,
                  left=0.085, right=0.915, top=0.93, bottom=0.10)
    axs = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]
    ax_mas, T3, T4, ch = grid(FIG1_B_REF)
    ext = [ax_mas[0], ax_mas[-1]] * 2
    for a, d, t in zip(axs[0], (T3, T4, ch), ("$T_3$", "$T_4$", "$T_3-T_4$")):
        im = a.imshow(d, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="bilinear")
        a.set_title(f"{t}，$b={FIG1_B_REF:g}$ m", loc="center")
    for a, b in zip(axs[1], FIG1_B_ROW2):
        _, _, _, chb = grid(b)
        a.imshow(chb, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="bilinear")
        a.set_title(f"$T_3-T_4$，$b={b:g}$ m", loc="center")
    for r in range(2):
        for c, a in enumerate(axs[r]):
            a.set_xticks([-150, 0, 150]); a.set_yticks([-150, 0, 150])
            a.set_xlabel("ΔRA (mas)", labelpad=1)
            if c == 0:
                a.set_ylabel("ΔDec (mas)", labelpad=1)
            else:
                a.set_yticklabels([])
            a.plot(0, 0, marker="*", ms=6, mfc="w", mec="k", mew=0.5)
            if r == 1 or c == 2:
                a.add_patch(Circle((0, 0), 100.0, fc="none", ec="k", ls=(0, (3, 2)), lw=0.6))
    cax = fig.add_subplot(gs[:, 3])
    cb = fig.colorbar(im, cax=cax); cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_label("归一化透射")
    for s_, a in zip("abcdef", axs[0] + axs[1]):
        letter(fig, a, s_, dx=-0.01)
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def pointing_figures(outdir):
    style()
    return pmp.render_figures(outdir, language="zh")


def fig5(path):
    style()
    g = G5; W_ = g["W"]; rs, b0 = g["rs"], g["b0"]; avals = g["avals"]; cur = g["cur"]; fo = np.array(g["fo"])
    CA, CB = C_MODE["α 模"], C_MODE["β 模"]
    fig = plt.figure(figsize=(6.3, 4.5))
    # top row: a (schematic), b, c maps
    a0 = fig.add_axes([0.0, 0.52, 0.27, 0.42]); a0.set_xlim(-2.4, 2.4); a0.set_ylim(-3.3, 3.0); a0.set_aspect("equal"); a0.axis("off")
    arms = {0: (1, 2), 3: (-1, 2), 1: (1, -2), 2: (-1, -2)}
    for k, (x, y) in arms.items():
        sgn = +1 if k in (0, 3) else -1
        a0.add_patch(Circle((x, y), 0.36, fc="#f3f3f3", ec="#333", lw=0.8))
        a0.text(x, y, str(k), ha="center", va="center", fontsize=7)
        a0.text(x + (0.5 if x > 0 else -0.5), y, ("+δ" if sgn > 0 else "−δ"), color=CB,
                ha="left" if x > 0 else "right", va="center", fontsize=7)
    for y, lab in ((2, "消零对 A"), (-2, "消零对 B")):
        a0.plot([-0.6, 0.6], [y, y], ls=(0, (3, 2)), color=CA, lw=0.7)
        a0.text(0, y + 0.48, lab, ha="center", fontsize=7, color=CA)
    a0.add_patch(FancyArrowPatch((0, -0.8), (0, 0.8), arrowstyle="-|>", mutation_scale=8, color=CB, lw=1.1))
    a0.text(0.15, 0.0, "视线偏置 $\\beta_0$", color=CB, fontsize=7, va="center")
    a0.annotate("", xy=(1.6, -3.05), xytext=(-1.6, -3.05), arrowprops=dict(arrowstyle="<->", color=CA, lw=0.6))
    a0.text(0, -3.2, "消零基线 $x$", ha="center", va="top", fontsize=7, color=CA)
    a0.annotate("", xy=(-2.2, 2.3), xytext=(-2.2, -2.3), arrowprops=dict(arrowstyle="<->", color=CB, lw=0.6))
    a0.text(-2.35, 0, "成像基线 $y$", rotation=90, ha="right", va="center", fontsize=7, color=CB)
    fig.text(0.01, 0.955, "(a)", fontsize=9, fontweight="semibold", va="bottom")
    fig.text(0.05, 0.955, "β 模（每对内两臂同号）", fontsize=8, va="bottom", color=CB)
    ext = [-W_, W_, -W_, W_]
    a1 = fig.add_axes([0.36, 0.56, 0.235, 0.36]); c1 = fig.add_axes([0.600, 0.56, 0.012, 0.36])
    im = a1.imshow(np.maximum(g["T3m"] + g["T4m"], 1e-6), origin="lower", extent=ext, cmap=colors.SUMMED, norm=LogNorm(1e-6, 3e-2))
    for cy, ls in ((0, (0, (3, 2))), (b0, "-")): a1.add_patch(Circle((0, cy), rs, fc="none", ec="k", ls=ls, lw=0.9))
    a1.set_xlabel("ΔRA (mas)"); a1.set_ylabel("ΔDec (mas)", labelpad=1)
    a1.set_title("$T_3+T_4$", loc="center"); cb = fig.colorbar(im, cax=c1); cb.set_ticks([1e-6, 1e-4, 1e-2])
    a2 = fig.add_axes([0.715, 0.56, 0.235, 0.36]); c2 = fig.add_axes([0.955, 0.56, 0.012, 0.36])
    CH = g["CH"] * 1e3; ax_ = g["ax_"]; vm = np.abs(CH[np.abs(ax_) < 1.6][:, np.abs(ax_) < 1.6]).max()
    im2 = a2.imshow(CH, origin="lower", extent=ext, cmap=colors.SIGNED, norm=TwoSlopeNorm(0, -vm, vm))
    for cy, ls in ((0, (0, (3, 2))), (b0, "-")): a2.add_patch(Circle((0, cy), rs, fc="none", ec="k", ls=ls, lw=0.9))
    a2.set_xlabel("ΔRA (mas)"); a2.tick_params(labelleft=False); a2.set_title("$T_3-T_4$", loc="center")
    cb2 = fig.colorbar(im2, cax=c2, extend="both"); cb2.ax.set_title(r"$\times10^{-3}$", fontsize=7, pad=3)
    for a in (a1, a2): a.set_xticks([-2, 0, 2]); a.set_yticks([-2, 0, 2])
    letter(fig, a1, "b", dx=-0.065); letter(fig, a2, "c", dx=-0.02)
    # bottom row: d, e
    a3 = fig.add_axes([0.085, 0.10, 0.37, 0.32]); a4 = fig.add_axes([0.585, 0.10, 0.37, 0.32])
    a3.plot(avals, cur["alpha"]["dS"] * 100, color=CA, lw=1.3)
    a3.plot(avals, cur["beta"]["dS"] * 100, color=CB, lw=1.6)
    a3.text(2.6, 4.2, "α 模", color=CA, fontsize=7, ha="right"); a3.text(-4.8, 0.7, "β 模（恒为 0）", color=CB, fontsize=7)
    a3.set_xlabel("每臂 piston 幅度 δ (nm)"); a3.set_ylabel("总泄露相对变化 (%)")
    a4.axhline(0, color="#bbb", lw=0.6)
    a4.plot(avals, cur["beta"]["C"] * 100, color=CB, lw=1.6)
    a4.plot(avals, fo * 100, color="k", ls=":", lw=0.9)
    a4.plot(avals, cur["alpha"]["C"] * 100, color=CA, lw=1.3)
    a4.text(-4.8, 2.5, "β 模（分辨恒星）", color=CB, fontsize=7)
    a4.text(1.0, -0.75, "α 模（恒为 0）", color=CA, fontsize=7)
    a4.text(1.9, 2.2, "一阶式", color="k", fontsize=7, ha="right")
    a4.annotate("", xy=(3.2, 1.92), xytext=(2.0, 2.3), arrowprops=dict(arrowstyle="-", color="k", lw=0.5))
    sec = a4.secondary_xaxis("top", functions=(lambda d: d * 4.7417, lambda b: b / 4.7417))
    sec.set_xlabel("等效视线偏置 $\\beta_0$ (µas)", labelpad=4); a4.tick_params(top=False)
    a4.set_xlabel("每臂 piston 幅度 δ (nm)"); a4.set_ylabel("斩波净信号 / 几何泄露 (%)")
    for a in (a3, a4): a.margins(x=0.02)
    letter(fig, a3, "d", x=0.01, y=0.445); letter(fig, a4, "e", x=0.51, y=0.445)
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def fig6(path, *, language="zh"):
    from fig6a import WIDTH, HEIGHT, draw_panel

    _, rt6, C6 = pmc.run()
    style()
    if language == "zh":
        mpl.rcParams["font.sans-serif"] = [
            "PingFang SC", "Arial Unicode MS", "Noto Sans CJK SC", "Hiragino Sans GB", "DejaVu Sans"
        ]
    # Keep the original wavelength plots at their physical size below (a).
    fig = plt.figure(figsize=(WIDTH, HEIGHT + 2.73))
    draw_panel(fig, language=language)
    # bottom plots
    wl = rt6.wl * 1e6
    scale = 4.9 / fig.get_figheight()
    axs = [fig.add_axes([x, 0.085 * scale, 0.245, 0.40 * scale])
           for x in (0.085, 0.405, 0.735)]
    i410 = int(np.argmin(np.abs(wl - 4.10)))
    def tolfmt(v):   # 与表 1 的写法一致（23.87 / 6.41 / 1.157 / 0.818）
        return f"{v:.2f}" if v >= 10 else (f"{v:.3g}" if v >= 2 else (f"{v:.4g}" if v >= 1 else f"{v:.3g}"))
    def mark(ax, key, col, unit, label=True, dy=-2, va="top"):
        v = float(C6[key][i410]); ax.plot([wl[i410]], [v], "o", ms=3.6, mfc=col, mec="white", mew=0.5, zorder=5, clip_on=False)
        if label: ax.annotate(f"{tolfmt(v)} {unit}", (wl[i410], v), xytext=(5, dy), textcoords="offset points",
                              fontsize=7, color=col, ha="left", va=va)
        return v
    def cv(ax, key, col, ls="-", lw=1.2, lab=None):
        y = np.where(np.isfinite(C6[key]), C6[key], np.nan); ax.semilogy(wl, y, ls=ls, color=col, lw=lw, label=lab)
    ax = axs[0]
    cv(ax, "los_a0_leak", C_LEAK, lab="泄露（$\\alpha_0$）")
    cv(ax, "los_sky_leak", C_LEAK, (0, (4, 2)), lab="泄露（Δ）")
    cv(ax, "los_sky_bias", C_BIAS, lab="系统残差（Δ）")
    cv(ax, "los_sky_mf", colors.PROJECTION, (0, (4, 2)), 0.9, lab="假信号（Δ）")
    mark(ax, "los_a0_leak", C_LEAK, "µas", label=False); mark(ax, "los_sky_bias", C_BIAS, "µas")
    ax.set_ylabel("视线偏置容限 (µas)"); ax.set_ylim(0.3, 1e5)
    ax = axs[1]
    cv(ax, "los_jit_leak", C_LEAK, lab="泄露（经 $p_\\alpha$）"); cv(ax, "los_jit_var", C_CHOP, lab="斩波方差（经 $p_\\beta$）")
    mark(ax, "los_jit_leak", C_LEAK, "µas", dy=-4); mark(ax, "los_jit_var", C_CHOP, "µas", dy=0, va="center")
    ax.set_ylabel("视线抖动容限 (µas)"); ax.set_ylim(0.3, 3e4)
    ax = axs[2]
    cv(ax, "bj_0_leak", C_LEAK); cv(ax, "bj_1cm_leak", C_LEAK, (0, (4, 2)), 0.9)
    cv(ax, "bj_5cm_leak", C_LEAK, ":", 0.9)
    cv(ax, "bj_1cm_var", C_CHOP, (0, (4, 2))); cv(ax, "bj_5cm_var", C_CHOP, ":")
    cv(ax, "bj_thru", C_THRU)
    mark(ax, "bj_5cm_var", C_CHOP, "mas")
    ax.set_ylabel("波束抖动容限 (mas)"); ax.set_ylim(0.5, 400)
    from matplotlib.lines import Line2D
    hd = [Line2D([], [], color=C_LEAK, lw=1.2), Line2D([], [], color=C_CHOP, lw=1.2), Line2D([], [], color=C_THRU, lw=1.2),
          Line2D([], [], color="0.35", lw=1.0), Line2D([], [], color="0.35", lw=1.0, ls=(0, (4, 2))), Line2D([], [], color="0.35", lw=1.0, ls=":")]
    lg1 = ax.legend(hd[:3], ["泄露", "斩波方差", "通光损失 1%"], loc="upper left", handlelength=1.6, borderaxespad=0.25, labelspacing=0.25)
    ax.add_artist(lg1)
    ax.legend(hd[3:], ["$\\ell=0$", "$\\ell=1$ cm", "$\\ell=5$ cm"], loc="lower right", handlelength=1.8, borderaxespad=0.25, labelspacing=0.25)
    for a, s in zip(axs, "bcd"):
        a.set_xlabel("波长 (µm)"); a.set_xlim(3.6, 18.8); a.set_xticks([5, 10, 15])
        if s != "d": a.legend(loc="upper left", handlelength=1.8, borderaxespad=0.25, labelspacing=0.25)
        letter(fig, a, s, dx=-0.075, dy=0.012 * (scale - 1))
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def fig7(path):
    style()
    fig = plt.figure(figsize=(6.3, 5.2))
    axa = fig.add_axes([0.095, 0.625, 0.40, 0.315]); axb = fig.add_axes([0.575, 0.625, 0.40, 0.315], sharey=axa)
    for ax, wl0 in ((axa, 4.1026), (axb, 10.0926)):
        sub = val[np.isclose(val.wl_um, wl0, atol=1e-3)]
        ax.axhspan(-2, 2, color="#e6e6e6", lw=0, zorder=0)
        ax.axhline(0, color="#888", lw=0.5); pfm.ref_vline(ax, 1)
        for sc, (lab, col, ls, mk) in zip(scans, SC_STY_LIST):
            s = sub[sub.scan == sc]
            ax.semilogx(s.x_over_tol, (s.ratio - 1) * 100, ls=ls, marker=mk, color=col, ms=2.8, lw=0.9,
                        mfc=col if ls == "-" else "white", mew=0.7, label=lab)
        ax.set_xlabel("误差幅度 / 4.10 µm 容限")
        ax.set_yscale("symlog", linthresh=2.0, linscale=1.0); ax.set_ylim(-15, 90)
        ax.set_yticks([-10, -2, 0, 2, 10, 50]); ax.set_yticklabels(["−10", "−2", "0", "2", "10", "50"])
        ax.yaxis.set_minor_locator(mpl.ticker.NullLocator())
        ax.set_title(f"λ = {wl0:.2f} µm", loc="left")
    axa.set_ylabel("模式叠加相对精确正演的偏差 (%)"); plt.setp(axb.get_yticklabels(), visible=False)
    hh, ll = axa.get_legend_handles_labels()
    fig.legend(hh, ll, loc="upper center", bbox_to_anchor=(0.535, 0.552), ncol=2, handlelength=2.2, columnspacing=1.6, labelspacing=0.3)
    letter(fig, axa, "a", dx=-0.08); letter(fig, axb, "b", dx=-0.04)
    # (c) dot plot
    axc = fig.add_axes([0.405, 0.07, 0.565, 0.33])
    y = np.arange(len(comb))[::-1]
    for yi, (_, r) in zip(y, comb.iterrows()):
        axc.plot([min(r.exact, r.naive_sum_of_parts), max(r.exact, r.naive_sum_of_parts)], [yi, yi], color="#cccccc", lw=0.8, zorder=0)
    axc.scatter(comb.exact, y, s=46, facecolor="white", edgecolor="k", lw=0.8, label="精确正演", zorder=2)
    axc.scatter(comb.engine, y, s=10, color="k", label="模式叠加", zorder=3)
    axc.scatter(comb.naive_sum_of_parts, y, s=26, marker="x", color=C_CHOP, lw=1.0, label="各源单独结果之和", zorder=3)
    axc.set_yticks(y); axc.set_yticklabels(COMBO_LAB, fontsize=7); axc.tick_params(axis="y", length=0)
    axc.set_xscale("log"); axc.set_xlim(0.03, 20); axc.set_ylim(-0.6, len(comb) - 0.4)
    axc.set_xlabel("判据比值（4.10 µm）"); pfm.ref_vline(axc, 1)
    axc.legend(frameon=False, loc="lower right", handletextpad=0.3, borderaxespad=0.3)
    fig.text(0.01, 0.415, "(c)", fontsize=9, fontweight="semibold", va="bottom")
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def fig8(path):
    style()
    fig = plt.figure(figsize=(6.3, 2.8))
    axs = [fig.add_axes([0.085, 0.285, 0.25, 0.625]), fig.add_axes([0.405, 0.285, 0.25, 0.625]), fig.add_axes([0.745, 0.285, 0.24, 0.625])]
    w = calc.wl_um; H = {}
    for ax, c in ((axs[0], "r_var"), (axs[1], "r_leak")):
        for n in calc.specs:
            v = fw["single"][n][c]
            if np.max(v) <= 1e-6: continue
            H[SRC_LAB[n]], = ax.semilogy(w, v, color=C_SRC[n], lw=1.0)
        H["各源单独之和"], = ax.semilogy(w, sum(fw["single"][n][c] for n in calc.specs), color="k", ls=":", lw=0.9)
        H["联合（含交叉项）"], = ax.semilogy(w, fw["joint"][c], color="k", lw=1.4)
        pfm.req_line(ax, calc.limits.get(c, 1.0), "上限", x_text=0.96)
        ax.set_xlabel("波长 (µm)"); ax.set_xlim(w[0], w[-1]); ax.set_ylim(1e-4, 2.5); ax.set_xticks([5, 10, 15])
        ax.set_title({"r_var": "斩波方差判据", "r_leak": "泄露判据"}[c], loc="left")
    axs[0].set_ylabel("判据比值 $r$")
    order = [SRC_LAB[n] for n in calc.specs if SRC_LAB[n] in H] + ["各源单独之和", "联合（含交叉项）"]
    fig.legend([H[k] for k in order], order, frameon=False, ncol=3, loc="lower left",
               bbox_to_anchor=(0.06, 0.0), handlelength=1.8, columnspacing=1.0, labelspacing=0.25)
    ax = axs[2]; xs, ys, out = reg
    V, Lk = out["with_others"]; V0, L0 = out["alone"]
    ax.contourf(xs, ys, np.maximum(V, Lk), levels=[0, 1], colors=["#eeeeee"])
    c0 = ax.contour(xs, ys, V0, levels=[1.0], colors="#888888", linewidths=0.8, linestyles=":")
    c1 = ax.contour(xs, ys, V, levels=[1.0], colors=C_CHOP, linewidths=1.2)
    c2 = ax.contour(xs, ys, Lk, levels=[1.0], colors=C_LEAK, linewidths=1.2, linestyles=[(0, (4, 2))])
    ax.text(0.058, 3.55, "斩波方差 = 1", color=C_CHOP, fontsize=7, ha="left", va="center")
    ax.clabel(c2, fmt={1.0: "泄露 = 1"}, fontsize=7, inline_spacing=2)
    ax.clabel(c0, fmt={1.0: "其余源为零"}, fontsize=7, inline_spacing=2)
    sl = calc.specs["los_jitter"]["sigma_uas"]; sb = calc.specs["beam_jitter"]["sigma_mas"]
    ax.plot(sl, sb, marker="*", color="k", ms=7, ls="none")
    ax.annotate("配置规格", (sl, sb), xytext=(-10, -6), textcoords="offset points", fontsize=7, ha="center", va="top")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("视线抖动（逐轴 RMS，µas）"); ax.set_ylabel("波束抖动（逐轴 RMS，mas）", labelpad=1)
    ax.set_title("可行域（灰色）", loc="left")
    for a, s in zip(axs, "abc"): letter(fig, a, s, dx=-0.07)
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def fig9(path):
    """指向容限随消零基线 b 的变化（output/modal_budget/baseline_sweep/pointing_tol_vs_baseline.csv，
    由 analysis/pointing_baseline_sweep.py 生成；G2V @ 5 pc，最严谱道）。"""
    style()
    d = pd.read_csv(OUTMB / "baseline_sweep" / "pointing_tol_vs_baseline.csv")
    T = d.pivot(index="b_m", columns="key", values="tol"); b = T.index.values
    fig = plt.figure(figsize=(6.3, 2.75))
    gs = GridSpec(1, 3, figure=fig, wspace=0.42, left=0.08, right=0.985, top=0.92, bottom=0.32)
    a1, a2, a3 = (fig.add_subplot(gs[0, i]) for i in range(3))
    a1.plot(b, T.los_a0_leak, color=C_LEAK, marker="o", ms=3, lw=1.2, label=r"视线偏置 $\alpha_0$ / 视线抖动 · 泄露")
    a1.plot(b, T.los_sky_bias, color=C_BIAS, ls=(0, (4, 2)), marker="s", ms=3, mfc="w", lw=1.2, label="视线偏置 Δ（天球系）· 系统残差")
    a1.plot(b, T.los_jit_var, color=C_CHOP, marker="D", ms=3, lw=1.2, label="视线抖动 · 斩波方差")
    for p, y0, f_, lab in ((-0.7, T.los_a0_leak.loc[14.5], 0.5, "$b^{-0.7}$"), (-2.0, T.los_jit_var.loc[14.5], 0.55, "$b^{-2}$")):
        bb = np.array([8, 36.0]); a1.plot(bb, y0 * (bb / 14.5) ** p * f_, color="#999", lw=0.6, ls=":")
        a1.text(9.0, y0 * (9.0 / 14.5) ** p * f_ * (1.25 if f_ > 1 else 0.62), lab, fontsize=7, color="#666",
                ha="left", va="bottom" if f_ > 1 else "top")
    a1.set_ylabel("视线容限 (µas)"); a1.set_yscale("log"); a1.set_ylim(0.06, 200)
    a2.plot(b, T.bj_0_leak, color=C_LEAK, marker="o", ms=3, lw=1.2, label=r"$\ell=0$ · 泄露")
    a2.plot(b, T.bj_thru, color=C_THRU, marker="s", ms=3, mfc="w", lw=1.2, label="通光 1%")
    a2.plot(b, T.bj_1cm_var, color=C_CHOP, ls=(0, (4, 2)), marker="^", ms=3, lw=1.2, label=r"$\ell=1$ cm · 斩波方差")
    a2.plot(b, T.bj_5cm_var, color=C_CHOP, ls=":", marker="v", ms=3, lw=1.2, label=r"$\ell=5$ cm · 斩波方差")
    a2.set_ylabel("波束抖动容限 (mas)"); a2.set_yscale("log"); a2.set_ylim(0.5, 15)
    a3.plot(b, T.los_jit_leak / T.los_jit_var, color=colors.RATIO, marker="D", ms=3, lw=1.2)
    a3.set_ylabel("泄露容限 / 斩波容限")
    for a in (a1, a2, a3):
        a.set_xscale("log"); a.set_xticks([8, 10, 14.5, 22, 36]); a.set_xticklabels(["8", "10", "14.5", "22", "36"])
        a.xaxis.set_minor_locator(mpl.ticker.NullLocator())
        pfm.ref_vline(a, 14.5)
        a.set_xlabel("消零基线 $b$ (m)", labelpad=1)
    h1, l1 = a1.get_legend_handles_labels(); h2, l2 = a2.get_legend_handles_labels()
    fig.legend(h1 + h2, l1 + l2, loc="lower left", bbox_to_anchor=(0.03, 0.0), ncol=3, handlelength=2.2, columnspacing=1.2, labelspacing=0.3)
    for s_, a in zip("abc", (a1, a2, a3)):
        letter(fig, a, s_, dx=-0.05)
    fig.savefig(path, dpi=300); plt.close(fig); pfm.trim(str(path))


def main(outdir):
    outdir = Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    global G5, val, comb, scans, calc, fw, reg
    t0 = time.time()
    G5 = beta_data()
    val = pd.read_csv(OUTMB / "modal_validation.csv", encoding="utf-8-sig")
    comb = pd.read_csv(OUTMB / "modal_validation_combos.csv", encoding="utf-8-sig")
    scans = list(dict.fromkeys(val.scan))
    cfg = tomllib.load(open(HERE.parent / "config" / "pointing_budget_example.toml", "rb"))
    calc = pmt.Calculator(cfg); fw = calc.forward()
    reg = calc.region(lever_cm=cfg.get("sources", {}).get("beam_jitter", {}).get("lever_cm", 1.0))
    print(f"data ready in {time.time() - t0:.1f} s")
    fig1(outdir / "fig_ideal_maps.png")
    style(); pfm.fig_piston_modes(outdir / "fig_piston_modes.png")
    mpl.rcdefaults(); pfm.fig_mode_response(outdir / "fig_mode_response_maps.png")
    print("pointing validation counts:", pointing_figures(outdir))
    fig5(outdir / "fig_beta_mode.png")
    fig6(outdir / "fig_modal_chain.png")
    fig7(outdir / "fig_modal_validation.png")
    fig8(outdir / "fig_modal_budget.png")
    fig9(outdir / "fig_baseline_sweep.png")
    print("written:", outdir)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else REPO / "paper" / "pointing_modal" / "figures")
