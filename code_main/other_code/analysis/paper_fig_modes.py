"""paper_fig_modes.py —— 论文图 2（piston 四模式与任意叠加）与图 3（差分透射逐模式响应）
=====================================================================================
2026-10-15 按作者批注重绘：子图标题只保留「共模 / α 模 / β 模 / twist 模」；
图 2 分为 (a) 四个模式、(b) 任意图样及其投影；模式颜色在两图间一致。
图 3 的数据来自 amplitude_error_study.mode_maps()（λ=10 µm，241²，±180 mas）。

用法：python analysis/paper_fig_modes.py [输出目录，默认 paper/pointing_modal/figures]
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.gridspec import GridSpec
from PIL import Image, ImageChops

HERE = Path(__file__).resolve().parent
for p in (HERE.parent, HERE, HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))
import figure_colors as colors

REPO = HERE.parents[2]
OUTDIR = Path(sys.argv[1]) if len(sys.argv) > 1 else REPO / "paper" / "pointing_modal" / "figures"


def style():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["PingFang SC", "Helvetica", "Arial Unicode MS", "DejaVu Sans"],
        "axes.unicode_minus": False, "mathtext.fontset": "stixsans",
        "axes.labelcolor": colors.NAVY, "axes.edgecolor": colors.NAVY,
        "xtick.color": colors.NAVY, "ytick.color": colors.NAVY, "text.color": colors.NAVY,
        # 2026-10-27 按 JATIS 范本（Nemati 2020、Leboulleux 2018）统一：四边封闭坐标框、刻度朝内且四边都有；
        # 字号三级 8（轴标签/标题）/ 7（图例/注释）/ 7（刻度），面板字母 9 pt 粗体。
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.minor.size": 1.6, "ytick.minor.size": 1.6,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
        "axes.spines.top": True, "axes.spines.right": True, "axes.titlelocation": "left",
        "legend.frameon": False, "legend.handlelength": 1.8, "legend.labelspacing": 0.3, "legend.borderaxespad": 0.3,
        "savefig.dpi": 300, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


REQ_COL = "#B22222"      # 需求/上限线（全文唯一的告警色）
REF_COL = colors.REFERENCE


def req_line(ax, y, label=None, x_text=0.98, va="bottom", **kw):
    """需求线：深红虚线，端头标注同色文字（仿 Nemati 2020 图 28 的分配线）。"""
    ax.axhline(y, color=REQ_COL, ls=(0, (4, 2)), lw=0.8, zorder=1, **kw)
    if label:
        ax.text(x_text, y, label, transform=ax.get_yaxis_transform(), color=REQ_COL, fontsize=7,
                ha="right" if x_text > 0.5 else "left", va=va)


def ref_vline(ax, x, **kw):
    """参考竖线：灰色虚线，置于数据之下（基准基线 b=14.5 m、容限比 = 1 等）。"""
    ax.axvline(x, color=REF_COL, lw=0.6, ls=(0, (3, 2)), zorder=0, **kw)


XK = np.array([1, 1, -1, -1.]); YK = np.array([2, -2, -2, 2.])   # 示意：长边按 q=2 绘制
MODES = [("共模", np.array([1, 1, 1, 1.]), colors.COMMON),
         ("α 模", np.array([1, 1, -1, -1.]), colors.ALPHA),
         ("β 模", np.array([1, -1, -1, 1.]), colors.BETA),
         ("twist 模", np.array([1, -1, 1, -1.]), colors.TWIST)]
DELTA = np.array([1, 0.2, -0.6, 0.3])


def trim(path, pad=24):
    im = Image.open(path).convert("RGB")
    bbox = ImageChops.difference(im, Image.new("RGB", im.size, (255, 255, 255))).getbbox()
    l, t, r, b = bbox
    im.crop((max(l - pad, 0), max(t - pad, 0), min(r + pad, im.width), min(b + pad, im.height))).save(path, dpi=(300, 300))


def bilinear(h, n=21):
    S, Tt = np.meshgrid(np.linspace(-1, 1, n), np.linspace(-1, 1, n))
    Z = (h[0]*(1+S)*(1+Tt) + h[1]*(1+S)*(1-Tt) + h[2]*(1-S)*(1-Tt) + h[3]*(1-S)*(1+Tt)) / 4
    return S, 2.0 * Tt, Z


def draw3d(ax, h, col, zlim=1.15, *, outer_labels=False):
    X, Y, Z = bilinear(h)
    ax.patch.set_alpha(0)
    ax.plot_surface(X, Y, Z, color=col, alpha=0.28, linewidth=0, antialiased=True, shade=False)
    ax.plot_wireframe(X, Y, Z, rstride=5, cstride=5, color=col, lw=0.3, alpha=0.6)
    ax.plot([1, 1, -1, -1, 1], [2, -2, -2, 2, 2], [0]*5, color=REF_COL, lw=0.6, ls=(0, (3, 2)))
    for k in range(4):
        ax.plot([XK[k]]*2, [YK[k]]*2, [0, h[k]], color=col, lw=1.6, solid_capstyle="butt")
        ax.scatter([XK[k]], [YK[k]], [h[k]], s=14, color=col, edgecolor="k", linewidth=0.4, depthshade=False, zorder=5)
        if outer_labels:
            # Move the inner two labels beyond the mesh, even for mixed signs.
            # At azimuth -60 degrees, (cos 30, sin 30) is screen-horizontal.
            x, y = 1.4*XK[k], YK[k] + 0.4*XK[k]/np.sqrt(3)
            zl = (0, min(0, h[1]) - 0.06, 0, max(0, h[3]) + 0.06)[k]
        else:
            x, y = 1.22*XK[k], 1.08*YK[k]
            zl = -0.28*np.sign(h[k]) if abs(h[k]) > 0.05 else -0.25
        ax.text(x, y, zl, str(k), fontsize=7, color="0.35", ha="center", va="center")
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-2.5, 2.5); ax.set_zlim(-zlim, zlim)
    ax.set_box_aspect((1.5, 2.5, 1.4)); ax.view_init(elev=24, azim=-60); ax.set_axis_off()


def fig_piston_modes(path):
    coef = np.array([0.5 * e @ DELTA for _, e, _ in MODES])        # (0.45, 0.75, 0.85, -0.05)
    fig = plt.figure(figsize=(6.3, 3.6))
    cw, ch, y0 = 0.32, 0.66, 0.40
    for j, (nm, e, col) in enumerate(MODES):
        xc = 0.125 + 0.25*j
        draw3d(fig.add_axes([xc - cw/2, y0, cw, ch], projection="3d"), e, col)
        fig.text(xc, 0.975, nm, color=col, fontsize=8, ha="center", va="top")
    draw3d(fig.add_axes([0.03, -0.10, 0.40, 0.64], projection="3d"), DELTA, "#333333")
    fig.text(0.23, 0.465, "任意 piston 图样", fontsize=8, ha="center", va="top", color="#333333")
    axl = fig.add_axes([0.58, 0.075, 0.40, 0.33])
    for i, (nm, e, col) in enumerate(MODES):
        axl.plot([i, i], [0, coef[i]], color=col, lw=1.6, solid_capstyle="butt")
        axl.scatter([i], [coef[i]], s=22, color=col, edgecolor="k", linewidth=0.4, zorder=3)
        axl.text(i + 0.14, coef[i] + (0.02 if coef[i] >= 0 else -0.02), f"{coef[i]:+.2f}", fontsize=7,
                 ha="left", va="bottom" if coef[i] >= 0 else "top")
    axl.axhline(0, color="0.3", lw=0.6)
    axl.set_xticks(range(4)); axl.set_xticklabels([m[0] for m in MODES])
    for t, m in zip(axl.get_xticklabels(), MODES): t.set_color(m[2])
    axl.set_xlim(-0.5, 3.7); axl.set_ylim(-0.25, 1.0); axl.set_yticks([0, 0.5, 1.0])
    axl.set_ylabel(r"投影系数 $c_m=\mathbf{e}_m\cdot\boldsymbol{\delta}$")
    axl.set_title(r"按模式分解：$\boldsymbol{\delta}=\Sigma_m\, c_m\,\mathbf{e}_m$", fontsize=8, loc="left")
    fig.text(0.01, 0.985, "(a)", fontsize=9, fontweight="semibold", va="top")
    fig.text(0.01, 0.475, "(b)", fontsize=9, fontweight="semibold", va="top")
    fig.savefig(path, dpi=300); plt.close(fig); trim(path)


def fig_mode_response(path):
    import amplitude_error_study as aes
    R = aes.mode_maps()
    style()
    keys = ("common", "alpha", "beta", "twist")
    form = {"amp":  dict(common=r"$\sin^2u\,\sin2w$", alpha=r"$\equiv0$", beta=r"$\equiv0$", twist=r"$-\frac{1}{2}\sin2u\,\cos2w$"),
            "amp2": dict(common=r"$+\frac{1}{4}\sin^2u\,\sin2w$", alpha=r"$+\frac{1}{4}\cos^2u\,\sin2w$",
                         beta=r"$-\frac{1}{4}\sin^2u\,\sin2w$", twist=r"$-\frac{1}{4}\cos^2u\,\sin2w$"),
            "pis":  dict(common=r"$\equiv0$", alpha=r"$\frac{1}{2}\sin2u\,\sin2w$", beta=r"$\sin^2u\,\cos2w$", twist=r"$\equiv0$")}
    rows = [("amp", "振幅 一阶"), ("amp2", "振幅 二阶"), ("pis", "piston 一阶")]
    a = R["ax_mas"]; ext = [a[0], a[-1], a[0], a[-1]]
    fig = plt.figure(figsize=(6.3, 5.0))
    gs = GridSpec(3, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.08, hspace=0.12,
                  left=0.115, right=0.92, top=0.95, bottom=0.08)
    for i, (key, lab) in enumerate(rows):
        for j, m in enumerate(keys):
            ax = fig.add_subplot(gs[i, j])
            im = ax.imshow(R[f"{key}_{m}"], origin="lower", extent=ext, cmap=colors.SIGNED,
                           norm=TwoSlopeNorm(0, -1.0, 1.0), interpolation="bilinear", rasterized=True)
            ax.axvline(0, color="k", lw=0.4, ls=":")
            ax.set_xticks([-150, 0, 150]); ax.set_yticks([-150, 0, 150])
            if i < 2: ax.set_xticklabels([])
            else: ax.set_xlabel("ΔRA (mas)")
            if j > 0: ax.set_yticklabels([])
            else: ax.set_ylabel(f"{lab}\nΔDec (mas)")
            if i == 0: ax.set_title(MODES[j][0], color=MODES[j][2], fontsize=8)
            err = R[f"{key}_{m}_err"]
            ax.text(0.04, 0.05, f"{form[key][m]}\n残差 {err:.0e}" if err > 0 else f"{form[key][m]}\n残差 0",
                    transform=ax.transAxes, fontsize=7, va="bottom", ha="left",
                    bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.2))
    cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 4])); cb.set_label("差分透射响应系数")
    cb.set_ticks([-1, -0.5, 0, 0.5, 1])
    fig.savefig(path, dpi=300); plt.close(fig); trim(path)


if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    style(); fig_piston_modes(OUTDIR / "fig_piston_modes.png")
    fig_mode_response(OUTDIR / "fig_mode_response_maps.png")
    print("written:", OUTDIR)
