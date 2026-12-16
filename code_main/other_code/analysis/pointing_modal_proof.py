"""pointing_modal_proof.py —— 数值证明：任意指向误差组合都可由模式叠加导出

模式投影图：每个物理扰动在 8 维模式坐标上的峰值、均值幅度或标准差，逐行归一。
验证图 (a)(b)：随机复合场景，每个场景同时含有以下源（各自以 0.7 概率出现，幅度在 0.1–1.5 倍各自
    4.10 µm 容限之间对数均匀抽取，方向随机）：
      阵列系视线偏置 (α₀, β₀)；天球固定视线偏置 (Δ, PA)；视线抖动 σ_L；
      逐臂静态 tip/tilt θ₀,k（4×2）；逐臂波束抖动 σ_θ；逐臂杠杆臂 ℓ_k（4×2，方向随机）；
      跟踪器 none / B（B 型只补偿 α 方向的视线偏置）。
    精确正演：几何 piston（不展开）+ 精确模态耦合积分 |c(θ_k)| + 精确杠杆相位 k ℓ_k·θ_k，
    200 次实现 × 360 步；模式叠加引擎：各源矩相加后代入响应表。比较 r_leak、⟨Var C⟩/σ²_ph、r_bias。
产出：fig_pointing_modes.png、fig_pointing_validation.png、pointing_modal_proof.csv
只重绘投稿图（从项目根目录执行，复用 600 行验证数据）：
python code_main/other_code/analysis/pointing_modal_proof.py --figures-only paper/jatis_submission/figures
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for p in (HERE.parent, HERE, HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))

import coupling_common as cc  # noqa: E402
from nulling_ext import coupling as cp  # noqa: E402
from nulling_ext import modal_budget as mb  # noqa: E402
import modal_validation as mv  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import figure_colors as colors  # noqa: E402
from figure_colors import NAVY, BLUE, PALE  # noqa: E402

OUT = cc.REPO / "output" / "modal_budget"
UAS = mb.MAS * 1e-3
N_SCEN = 300
N_REAL = 200
REJ = 2.8e-5
TOL = dict(a0=23.87 * UAS, sky=1.157 * UAS, losj=0.818 * UAS, th0=6.0 * mb.MAS, bj=4.81 * mb.MAS, lev=0.03)


class ExactGeneral(mv.Exact):
    def arms_general(self, sp, wl, rng, n):
        nt = cc.N_PHI
        fa = REJ if sp["tracker"] == "B" else 1.0
        a0 = np.full(nt, sp["a0"]) + sp["sky"] * np.cos(self.psi + sp["pa"])
        b0 = np.full(nt, sp["b0"]) + sp["sky"] * np.sin(self.psi + sp["pa"])
        d = np.broadcast_to(np.outer(fa * a0, self.xk) + np.outer(b0, self.yk), (n, nt, 4)).copy()
        if sp["losj"]:
            d += rng.normal(0, sp["losj"], (n, nt, 1)) * self.xk + rng.normal(0, sp["losj"], (n, nt, 1)) * self.yk
        th = np.asarray(sp["th0"])[None, None] + sp["bj"] * rng.standard_normal((n, nt, 4, 2))
        t = np.pi * cc.D_AP * np.hypot(th[..., 0], th[..., 1]) / wl
        A = self.coupling(t)
        d += (th * np.asarray(sp["lev"])[None, None]).sum(axis=-1)
        return d, A

    def metrics_general(self, sp, i, seed):
        wl = self.rt.wl[i]
        rng = np.random.default_rng(seed)
        d, A = self.arms_general(sp, wl, rng, N_REAL)
        H3, H4 = self.b["H3"][i], self.b["H4"][i]
        An = A / A.mean(axis=-1, keepdims=True)
        s3, s4, _ = cp.disk_response(An * np.exp(2j * np.pi * d / wl), H3, H4)
        _, _, C = cp.disk_response(A * np.exp(2j * np.pi * d / wl), H3, H4)
        vp = self.rt.var_photon[i]
        varm = C.var(axis=0, ddof=1).mean() / vp
        mC = C.mean(axis=0); resid = mC - mC.mean()
        b2 = (resid ** 2).mean() / vp - varm / N_REAL          # 扣除有限实现数带来的噪声底
        return dict(r_leak=(s3 + s4).mean() / 1.0, r_varm=varm, r_bias2=b2)


def engine_sources(sp):
    trk = sp["tracker"] if sp["tracker"] != "none" else None
    s = [mb.LOSOffset(alpha0=sp["a0"], beta0=sp["b0"], tracker=trk, rej=REJ)]
    if sp["sky"]:
        s.append(mb.LOSOffset(delta=sp["sky"], pa=sp["pa"], frame="sky", tracker=trk, rej=REJ))
    if sp["losj"]:
        s.append(mb.LOSJitter(sp["losj"]))
    s.append(mb.BeamJitter(sigma=sp["bj"], D=cc.D_AP, theta0=np.asarray(sp["th0"]), lever=np.asarray(sp["lev"]),
                           n_draw=20000))
    return s


def draw_scenario(rng):
    def amp(key):
        return TOL[key] * np.exp(rng.uniform(np.log(0.1), np.log(1.5))) if rng.random() < 0.7 else 0.0
    ang = rng.uniform(0, 2 * np.pi)
    r0 = amp("a0")
    th_mag = amp("th0")
    th0 = rng.standard_normal((4, 2)); th0 *= th_mag / np.sqrt((th0 ** 2).sum(axis=1).mean())
    lev_mag = amp("lev")
    lev = rng.standard_normal((4, 2)); lev *= lev_mag / np.sqrt((lev ** 2).sum(axis=1).mean())
    return dict(a0=r0 * np.cos(ang), b0=r0 * np.sin(ang), sky=amp("sky"), pa=rng.uniform(0, 2 * np.pi),
                losj=amp("losj"), th0=th0.tolist(), bj=amp("bj") or 1e-3 * mb.MAS, lev=lev.tolist(),
                tracker=str(rng.choice(["none", "B"])))


class ModeRow(NamedTuple):
    code: str
    values: np.ndarray
    label_zh: str


def jacobian_rows(rt, i):
    """Representative inputs at one wavelength, before row normalization.

    A sky-fixed displacement peaks at different rotation steps in the two modes.
    The last two rows share the same independent tilts, including in arms with
    zero lever length. Only the phase conversion changes.
    """
    wl = rt.wl[i]
    rows = []

    def add(source, statistic, code, zh):
        mu, cov = source.moments(wl, rt)
        if statistic == "sd":
            values = np.sqrt(np.maximum(np.diag(cov), 0))
        else:
            values = np.max(np.abs(mu), axis=0)
        rows.append(ModeRow(code, values, zh))

    add(mb.LOSOffset(alpha0=UAS), "fixed", "LOS-x", "阵列偏置 α₀")
    add(mb.LOSOffset(beta0=UAS), "fixed", "LOS-y", "阵列偏置 β₀")
    add(mb.LOSOffset(delta=UAS, frame="sky"), "peak", "LOS-sky", "天球偏置 Δ")
    add(mb.LOSJitter(UAS), "sd", "LOS-jit", "视线抖动")

    tilt = np.zeros((4, 2))
    tilt[0, 0] = mb.MAS
    add(mb.BeamJitter(sigma=0, D=cc.D_AP, theta0=tilt, n_draw=2),
        "fixed", "Tilt-0", "臂 0 静态倾斜")
    jitter = dict(sigma=mb.MAS, D=cc.D_AP, n_draw=40000)
    beam = mb.BeamJitter(**jitter)
    add(beam, "mean", "BJ-mean", "波束抖动均值")
    add(beam, "sd", "BJ-sd", "波束抖动标准差")
    one = np.zeros((4, 2))
    one[0, 0] = 0.01
    add(mb.BeamJitter(**jitter, lever=one), "sd",
        "BJ-1L", "仅臂 0 有杠杆臂")
    add(mb.BeamJitter(**jitter, lever=np.tile(one[0], (4, 1))), "sd",
        "BJ-4L", "四臂杠杆臂同向")
    return rows


def main():
    cc.setup_style()
    b = cc.load_budget("G2V")
    rt = mb.ResponseTable.from_budget(b, L=cc.L, q=cc.Q, n_t=cc.N_PHI)
    B = mb.Budget(rt)
    ex = ExactGeneral(b, rt)
    iw = [0, int(np.argmin(np.abs(rt.wl - 10.09e-6)))]
    rng = np.random.default_rng(20261015)
    rows = []
    for s in range(N_SCEN):
        sp = draw_scenario(rng)
        r = B.evaluate(engine_sources(sp))
        for i in iw:
            e = ex.metrics_general(sp, i, seed=1000 + s)
            S0 = rt.S0[i]; nz = rt.n_zodi[i]
            rows.append(dict(
                scen=s, wl_um=float(rt.wl[i] * 1e6), tracker=sp["tracker"],
                a0_uas=float(np.hypot(sp["a0"], sp["b0"]) / UAS), sky_uas=sp["sky"] / UAS, losj_uas=sp["losj"] / UAS,
                th0_mas=float(np.sqrt((np.asarray(sp["th0"]) ** 2).sum(axis=1).mean()) / mb.MAS),
                bj_mas=sp["bj"] / mb.MAS, lev_cm=float(np.sqrt((np.asarray(sp["lev"]) ** 2).sum(axis=1).mean()) * 100),
                leak_engine=float(r["r_leak"][i]), leak_exact=float((e["r_leak"] - S0) / (2 * nz)),
                var_engine=float(r["vC"][i].mean() / rt.var_photon[i]), var_exact=float(e["r_varm"]),
                bias_engine=float(r["r_bias"][i]), bias_exact=float(np.sqrt(max(e["r_bias2"], 0.0)))))
        if s % 50 == 0:
            print(s, flush=True)
    with open(OUT / "pointing_modal_proof.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    jac = jacobian_rows(rt, 0)
    plot(rows, jac, OUT, language="zh")
    return rows, jac


def valid_mask(rows, k):
    """判据值 > 1e-3；系统残差另要求精确值超过其有限实现噪声底的 5 倍（否则比较的是 MC 噪声）。"""
    x = np.array([r[f"{k}_exact"] for r in rows])
    m = x > 1e-3
    if k == "bias":
        noise = np.sqrt(np.array([r["var_exact"] for r in rows]) / N_REAL) * (2 / cc.N_PHI) ** 0.25
        m &= x > 5 * noise
    return m


def plot_modes(jac, path, zh=False):
    """Plot modal magnitudes relative to the maximum in each row."""
    data = np.stack([row.values for row in jac])
    maxima = data.max(axis=1, keepdims=True)
    norm = np.divide(data, maxima, out=np.zeros_like(data), where=maxima > 0)
    # The row codes match the key in Table~\ref{tab:projection} of article.tex.
    fig, ax = plt.subplots(figsize=(4.8 if zh else 4.55, 4.25))
    fig.subplots_adjust(left=.21 if zh else .14, right=.87, bottom=.085, top=.92)
    mesh = ax.pcolormesh(norm, vmin=0, vmax=1, cmap=colors.MAGNITUDE, edgecolors="white", lw=.65)
    ax.invert_yaxis()
    ax.set_aspect("equal")
    ax.set_yticks(np.arange(len(jac)) + .5, [r.label_zh if zh else r.code for r in jac])
    modes = [r"\mathrm{c}", r"\alpha", r"\beta", r"\tau"]
    ax.set_xticks(np.arange(8) + .5, [rf"${symbol}_{{{mode}}}$" for symbol in "pa" for mode in modes])
    ax.tick_params(which="both", length=0, pad=5, colors=NAVY, labelsize=9)
    ax.tick_params(axis="x", labelsize=11)
    for label, color in zip(ax.get_xticklabels(), colors.MODES * 2):
        label.set_color(color)
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)
    groups = ("相位模式", "振幅模式") if zh else ("Phase modes", "Amplitude modes")
    for x, title in zip([2, 6], groups):
        ax.text(x, 1.025, title, transform=ax.get_xaxis_transform(), ha="center",
                va="bottom", fontsize=9.5, fontweight="bold", color=BLUE)
    ax.axvline(4, lw=2, color="white")
    for (i, j), val in np.ndenumerate(norm):
        number = "0" if val == 0 else ("<0.01" if val < .01 else f"{val:.2f}")
        ax.text(j + .5, i + .5, number, ha="center", va="center",
                fontsize=8.2, color="white" if val > .78 else NAVY)

    scale = fig.colorbar(mesh, cax=ax.inset_axes([1.045, .2, .032, .6]),
                         ticks=np.linspace(0, 1, 6))
    scale.outline.set_visible(False)
    scale.ax.tick_params(length=0, colors=NAVY, labelsize=8, pad=3)
    scale.set_label("行归一化值" if zh else "Fraction of row maximum",
                    color=NAVY, fontsize=8.5, labelpad=5)
    fig.savefig(path, dpi=450, facecolor="white")
    plt.close(fig)


def plot_validation(rows, path, zh=False):
    """Compare the retained configuration–wavelength pairs without clipping tails."""
    series = [("leak", "泄漏" if zh else "Leakage", colors.LEAKAGE, "o", "-"),
              ("var", "斩波方差" if zh else "Chop variance", colors.CHOP, "s", "--"),
              ("bias", "系统残差" if zh else "Systematic residual", colors.BIAS, "^", "-.")]
    fig = plt.figure(figsize=(6.5, 2.82))
    left = fig.add_axes([.098, .184, .361, .674])
    right = fig.add_axes([.599, .184, .383, .674])
    for panel, ax in zip(("(a)", "(b)"), (left, right)):
        ax.set_axisbelow(True)
        ax.tick_params(which="both", direction="out", top=False, right=False, labelsize=7.5,
                       length=3, width=.55, colors=NAVY)
        ax.tick_params(which="minor", length=1.6)
        ax.spines[["top", "right"]].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color(NAVY)
            ax.spines[side].set_linewidth(.65)
        ax.text(-.22, 1.02, panel, transform=ax.transAxes, fontsize=9, color=NAVY, weight="bold")
    left.grid(which="major", color=PALE, lw=.45)
    right.grid(axis="y", color=PALE, lw=.45)
    right.axvspan(-2, 2, color=PALE, alpha=.55, lw=0, zorder=0)
    right.axvline(0, color=NAVY, lw=.55, alpha=.5)
    counts = {}
    errors = {}
    for key, label, color, marker, ls in series:
        mask = valid_mask(rows, key)
        x = np.array([r[key+"_exact"] for r in rows])[mask]
        y = np.array([r[key+"_engine"] for r in rows])[mask]
        counts[key] = len(x)
        errors[key] = 100*(y/x - 1)
        left.loglog(x, y, marker, ms=2.6, mec="none", alpha=.7, color=color)
    limits = [min(left.get_xlim()[0], left.get_ylim()[0]), max(left.get_xlim()[1], left.get_ylim()[1])]
    left.plot(limits, limits, color=NAVY, lw=.7, ls="--", zorder=1)
    left.set(xlim=limits, ylim=limits)
    left.set_xticks(10.**np.arange(-3, 3))
    left.set_yticks(10.**np.arange(-3, 3))
    width = .25
    bound = width * (1 + np.ceil(max(np.abs(v).max() for v in errors.values()) / width))
    bins = np.arange(-bound, bound + width/2, width)
    for key, label, color, marker, ls in series:
        right.hist(errors[key], bins=bins, histtype="step", color=color, ls=ls, lw=1.25)
    right.set_xlim(-bound, bound)
    right.set_ylim(bottom=0)
    left.set_xlabel("直接光学传播" if zh else "Direct optical propagation")
    left.set_ylabel("联合模态模型" if zh else "Joint modal model")
    right.set_xlabel("相对偏差 (%)" if zh else "Relative deviation (%)")
    right.set_ylabel("配置与波长组合数" if zh else "Configuration–wavelength pairs")
    handles = [plt.Line2D([], [], color=c, label=lab, ls=ls, marker=mk, ms=4, lw=1.2)
               for _, lab, c, mk, ls in series]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=8,
               handlelength=2.3, handletextpad=.6, columnspacing=2, borderaxespad=.3)
    fig.savefig(path, dpi=450, facecolor="white")
    plt.close(fig)
    return counts


def plot(rows, jac, outdir, language="en"):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    zh = language == "zh"
    fonts = ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"] if zh else ["Arial", "DejaVu Sans"]
    with plt.rc_context({"font.family": "sans-serif", "font.sans-serif": fonts,
                         "mathtext.fontset": "dejavusans", "text.color": NAVY,
                         "axes.labelsize": 8.5, "axes.labelcolor": NAVY, "axes.unicode_minus": not zh}):
        plot_modes(jac, outdir / "fig_pointing_modes.png", zh)
        return plot_validation(rows, outdir / "fig_pointing_validation.png", zh)


def render_figures(outdir, language="en"):
    """Recompute the projection rows and plot the saved validation ensemble."""
    rt = mb.ResponseTable.from_budget(cc.load_budget("G2V"), L=cc.L, q=cc.Q, n_t=cc.N_PHI)
    with (OUT / "pointing_modal_proof.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = [{key: val if key == "tracker" else float(val) for key, val in row.items()}
                for row in csv.DictReader(stream)]
    return plot(rows, jacobian_rows(rt, 0), outdir, language)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures-only", type=Path, metavar="OUTDIR",
                        help="Draw the two manuscript figures from existing simulation data.")
    args = parser.parse_args()
    if args.figures_only:
        print(render_figures(args.figures_only))
        sys.exit(0)
    rows, jac = main()
    for k in ("leak", "var", "bias"):
        x = np.array([r[f"{k}_exact"] for r in rows]); y = np.array([r[f"{k}_engine"] for r in rows])
        m = valid_mask(rows, k)
        d = (y[m] / x[m] - 1) * 100
        print(k, m.sum(), "median %.2f" % np.median(d), "p95|d| %.2f" % np.percentile(np.abs(d), 95),
              "max|d| %.2f" % np.abs(d).max())
