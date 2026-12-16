"""Generate English modules, or redraw the JATIS manuscript with --all [DIR].

Use --fig6 [PNG] to render only the modal pathways and tolerance curves.
Without a custom output path, --fig6 also updates the separate panel (a).
"""
import argparse
import io
import re
import sys
import tokenize
from pathlib import Path
from tempfile import TemporaryDirectory

SUBMISSION = Path(__file__).resolve().parents[1]
A = SUBMISSION.parents[1] / "code_main" / "other_code" / "analysis"
FR = {
 "视线偏置 α₀（阵列系）": "LOS offset $\\\\alpha_0$ (array frame)",
 "视线偏置 β₀（阵列系）": "LOS offset $\\\\beta_0$ (array frame)",
 "单臂静态倾斜": "Static tilt, one arm", "波束抖动（均值）": "Beam jitter (mean)", "波束抖动（涨落）": "Beam jitter (fluctuation)",
 "单臂杠杆臂": "Lever arm, one arm", "四臂同向杠杆臂": "Lever arm, four arms aligned",
 "静态 α 模 piston": "Static α-mode piston", "（同号）": " (same sign)", "（反号）": " (opposite sign)",
 "天球系 Δ": "sky-frame Δ", "静态 twist 振幅": "static twist amplitude", "独立 piston": "independent piston",
 " + 波束抖动": " + beam jitter", "piston 残差": "Piston residual", "振幅失配": "Amplitude mismatch",
 "归一化透射": "Normalized transmission", "相位模式": "Phase modes", "振幅模式": "Amplitude modes",
 "模式叠加相对精确正演的偏差 (%)": "Deviation from exact model (%)", "场景数": "Number of scenarios",
 "消零对 A": "Nulling pair A", "消零对 B": "Nulling pair B",
 "消零基线 $x$": "Nulling baseline $x$", "成像基线 $y$": "Imaging baseline $y$",
 "β 模（每对内两臂同号）": "β mode (same sign within each pair)", "β 模（恒为 0）": "β mode ($\\\\equiv 0$)",
 "α 模（恒为 0）": "α mode ($\\\\equiv 0$)", "β 模（分辨恒星）": "β mode (resolved star)",
 "每臂 piston 幅度 δ (nm)": "Piston amplitude per arm δ (nm)", "总泄露相对变化 (%)": "Total leakage change (%)",
 "一阶式": "First order", "等效视线偏置": "Equivalent LOS offset",
 "斩波净信号 / 几何泄露 (%)": "Net chop / geometric leakage (%)",
 "物理指向量": "Pointing error", "模式系数": "Modal coefficient", "通道": "Channel",
 "（沿消零基线）": "(along nulling baseline)", "（沿成像基线）": "(along imaging baseline)",
 "（单孔径倾斜）": "(single-aperture tilt)", "（转轴或模场偏心）": "(pivot or mode-field offset)",
 "：方差 ": ": variance ", "：均值 ": ": mean ",
 "总泄露（二阶，加噪声型）": "Total leakage (2nd order, noise-adding)",
 "判据：泄露 ": "Criterion: leakage ", "判据：损失 ": "Criterion: loss ",
 "斩波（扣信号型）": "Chop (signal-degrading)", "一阶：仅 ": "1st order: only ", "二阶：": "2nd order: ",
 "通光（扣信号型）": "Throughput (signal-degrading)",
 "泄露（阵列系 ": "Leakage (array-frame ", "泄露（天球系 Δ）": "Leakage (sky-frame Δ)",
 "系统残差（天球系 Δ）": "Systematic residual (sky-frame Δ)", "假信号（天球系 Δ）": "False signal (sky-frame Δ)",
 "视线偏置容限 (µas)": "LOS offset tolerance (µas)", "泄露（经 ": "Leakage (via ", "斩波方差（经 ": "Chop variance (via ",
 "视线抖动容限 (µas)": "LOS jitter tolerance (µas)", "泄露，": "Leakage, ", "斩波方差，": "Chop variance, ",
 "通光损失 1%": "Throughput loss 1%", "波束抖动容限 (mas)": "Beam jitter tolerance (mas)", "波长 (µm)": "Wavelength (µm)",
 "误差幅度 / 4.10 µm 容限": "Error amplitude / 4.10 µm tolerance", "各源单独结果之和": "Sum of single-source results",
 "判据比值（4.10 µm）": "Criterion ratio (4.10 µm)", "各源单独之和": "Sum of single sources",
 "联合（含交叉项）": "Joint (incl. cross terms)", "上限": "Limit", "斩波方差判据": "Chop-variance criterion",
 "泄露判据": "Leakage criterion", "判据比值 $r$": "Criterion ratio $r$", "其余源为零": "Other sources zero",
 "配置规格": "Configured spec", "视线抖动（逐轴 RMS，µas）": "LOS jitter (per-axis RMS, µas)",
 "波束抖动（逐轴 RMS，mas）": "Beam jitter (per-axis RMS, mas)", "容限域（灰色为可行）": "Tolerance region (gray = feasible)",
 "视线容限 (µas)": "LOS tolerance (µas)", "通光 1%": "Throughput 1%",
 "视线抖动：泄露容限 / 斩波容限": "LOS jitter: leakage / chop tolerance", "消零基线 $b$ (m)": "Nulling baseline $b$ (m)",
 "任意 piston 图样": "Arbitrary piston pattern", "投影系数 ": "Projection coefficient ", "按模式分解：": "Modal decomposition: ",
 "振幅 一阶": "Amplitude, 1st order", "振幅 二阶": "Amplitude, 2nd order", "piston 一阶": "Piston, 1st order",
 "残差 ": "residual ", "假信号": "False signal", "可行域（灰色）": "Feasible region (gray)", "泄露容限 / 斩波容限": "Leakage / chop tolerance", "差分透射响应系数": "Differential transmission response",
 "twist 模": "twist mode", "α 模": "α mode", "β 模": "β mode", "共模": "Common mode",
 "视线偏置": "LOS offset", "视线抖动": "LOS jitter", "波束抖动": "Beam jitter", "杠杆臂": "Lever arm",
 "斩波方差": "Chop variance", "系统残差": "Systematic residual", "泄露": "Leakage", "精确正演": "Exact model",
 "模式叠加": "Modal superposition", "（阵列系）": " (array frame)", "（天球系）": " (sky frame)", "阵列系 ": "array-frame ",
 "通光": "Throughput", " 与 ": " and ", "）·": ") ·", "（天球系）·": " (sky frame) ·", "（阵列系）·": " (array frame) ·", "天球系 Δ + ": "Sky-frame Δ + ", "（": " (", "）": ")", "：": ": ", "，": ", ",
}
KEYS = sorted(FR, key=len, reverse=True)
CJK = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
# Python 3.12 tokenizes literal segments of f-strings separately.
STRING_PARTS = (tokenize.STRING, getattr(tokenize, "FSTRING_MIDDLE", None))

def needs_translation(t):
    return t.type in STRING_PARTS and CJK.search(t.string) and not t.string.startswith(('"""', "'''"))

def tr(s):
    for k in KEYS: s = s.replace(k, FR[k])
    return s
def convert(fn, out, extra):
    src = open(f"{A}/{fn}", encoding="utf-8").read()
    toks = list(tokenize.generate_tokens(io.StringIO(src).readline))
    lines = src.splitlines(keepends=True)
    # replace string tokens back-to-front
    reps = [(t.start, t.end, tr(t.string)) for t in toks if needs_translation(t)]
    off = [0]
    for l in lines: off.append(off[-1] + len(l))
    for (sr, sc), (er, ec), new in sorted(reps, reverse=True):
        a, b = off[sr-1] + sc, off[er-1] + ec
        src = src[:a] + new + src[b:]
    for o, n in extra:
        assert o in src, (fn, o); src = src.replace(o, n)
    left = [t for t in tokenize.generate_tokens(io.StringIO(src).readline) if needs_translation(t)]
    print(fn, "replaced", len(reps), "remaining CJK literals:", [t.string for t in left])
    open(out, "w", encoding="utf-8").write(src)
HERE_OLD = "HERE = Path(__file__).resolve().parent"
HERE_NEW = f"HERE = Path(r\"{A}\")"


def generate(directory):
    convert("paper_fig_modes.py", directory / "paper_fig_modes_en.py", [
        (HERE_OLD, HERE_NEW), ('"axes.unicode_minus": False', '"axes.unicode_minus": True'),
        ('"PingFang SC", "Helvetica", "Arial Unicode MS"', '"Arial", "Helvetica"'),
    ])
    convert("paper_figs.py", directory / "paper_figs_en.py", [
        (HERE_OLD, HERE_NEW), ("import paper_fig_modes as pfm", "import paper_fig_modes_en as pfm"),
        ('language="zh"', 'language="en"'),
        ('label=r"LOS offset $\\alpha_0$ / LOS jitter · Leakage"', 'label=r"$\\alpha_0$ offset, LOS jitter: leakage"'),
        ('label="LOS offset Δ (sky frame) · Systematic residual"', 'label="Sky-frame Δ: systematic residual"'),
        ('label="LOS jitter · Chop variance")', 'label="LOS jitter: chop variance")'),
    ])


def render_manuscript(plots, out):
    """Render exactly the eight plots referenced by article.tex and panel 6(a)."""
    import fig_configuration
    from fig6a import save_panel

    out.mkdir(parents=True, exist_ok=True)
    fig_configuration.make("en", out / "fig_configuration.png")
    plots.G5 = plots.beta_data()
    plots.fig5(out / "fig_beta_mode.png")
    plots.style()
    plots.pfm.fig_piston_modes(out / "fig_piston_modes.png")
    print("Validation sample sizes", plots.pointing_figures(out))
    plots.fig6(out / "fig_modal_chain.png")
    save_panel(out / "fig_modal_chain_a.png")
    plots.fig9(out / "fig_baseline_sweep.png")
    plots.style()
    plots.pfm.fig_mode_response(out / "fig_mode_response_maps.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fig6", nargs="?", type=Path, metavar="PNG",
                       const=SUBMISSION / "figures" / "fig_modal_chain.png")
    group.add_argument("--all", nargs="?", type=Path, metavar="DIR", const=SUBMISSION / "figures")
    args = parser.parse_args()
    if args.fig6 is None and args.all is None:
        generate(Path.cwd())
    else:
        with TemporaryDirectory() as folder:
            generate(Path(folder))
            sys.path.insert(0, folder)
            import paper_figs_en as plots

            if args.all:
                render_manuscript(plots, args.all)
            else:
                plots.fig6(args.fig6)
                if args.fig6.resolve() == SUBMISSION / "figures" / "fig_modal_chain.png":
                    from fig6a import save_panel
                    save_panel(args.fig6.with_name("fig_modal_chain_a.png"))
            print("Written", args.all or args.fig6)
