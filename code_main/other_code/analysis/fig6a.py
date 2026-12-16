"""Four-arm diagrams for Fig. 6(a). Run directly to export just the panel."""
from pathlib import Path

import numpy as np

import paper_fig_modes as modes
import figure_colors as colors
import matplotlib.pyplot as plt
from matplotlib.path import Path as Curve
from matplotlib.patches import FancyBboxPatch, PathPatch


WIDTH, HEIGHT = 6.3, 3.25  # inches at the same scale as the full figure
NAVY = colors.NAVY
LEAK, CHOP, LOSS = colors.LEAKAGE, colors.CHOP, colors.THROUGHPUT
MIXED = (0, (3, 2.2))

# One entry per mode box. Each destination stays directly under its source;
# repeated symbols denote the same output, as defined in the key below.
# (physical input, branch, horizontal centre, box width, label runs, output paths)
NODES = (
    (58, "los_alpha", 58, 76, ((r"$p_\alpha=kb\alpha_0$", colors.ALPHA),), ("leak", "mixed")),
    (170, "los_beta", 170, 76, ((r"$p_\beta=kqb\beta_0$", colors.BETA),), ("chop",)),
    (278, "lever_alpha_tau", 242, 50,
     ((r"$p_\alpha$", colors.ALPHA), (r"$p_\tau$", colors.TWIST)), ("leak", "mixed")),
    (290, "lever_beta", 296, 39, ((r"$p_\beta$", colors.BETA),), ("chop",)),
    (390, "coupling_alpha_tau", 352, 52,
     ((r"$a_\alpha$", colors.ALPHA), (r"$a_\tau$", colors.TWIST)), ("leak", "mixed")),
    (402, "coupling_common", 414, 52, ((r"$a_{\rm c}$", colors.COMMON),), ("mixed", "loss")),
)


def arm_patterns():
    """Relative arm values in Fig. 3 order. Each column has its own scale."""
    # One illustrative realization, not a new fit to the tolerance data.
    # Parallel lever arms along x sample the very same two-axis tilts as the
    # coupling calculation. The two LOS patterns are the signed Fig. 3 modes.
    tilt = np.array([[0.93, 0.32], [-0.46, 0.29],
                     [0.67, -0.57], [-0.27, -0.42]])
    amplitude = -np.sum(tilt**2, axis=1)
    phase = tilt[:, 0]
    return modes.MODES[1][1], modes.MODES[2][1], amplitude, phase


def response(ax, x, y, width, height, power, color, signed=False):
    """Shape of a leading term, in independently normalized coordinates."""
    t = np.linspace(-1 if signed else 0, 1, 81)
    axis_x = x + width / 2 if signed else x
    axis_y = y + height / 2 if signed and power == 1 else y
    u = x + (t + 1) * width / 2 if signed else x + t * width
    v = axis_y + (y + height - axis_y) * t**power
    line = dict(color=colors.REFERENCE, lw=0.55)
    ax.plot([x - 1, x + width + 1], [axis_y] * 2, **line)
    ax.plot([axis_x] * 2, [y - 1, y + height + 1], **line)
    ax.fill_between(u, axis_y, v, color=color, alpha=0.11, linewidth=0)
    ax.plot(u, v, color=color, lw=1.25, solid_capstyle="round")


def arrow(ax, start, end, color, *, mixed=False):
    """Route a downwards arrow inside its branch."""
    x0, y0 = start
    x1, y1 = end
    dy = (y0 - y1 - 3) * 0.43
    path = Curve([start, (x0, y0 - dy), (x1, y1 + 3 + dy), (x1, y1 + 3)],
                 [Curve.MOVETO] + [Curve.CURVE4] * 3)
    ax.add_patch(PathPatch(path, fc="none", ec=color, lw=1.0,
                           linestyle=MIXED if mixed else "solid"))
    ax.fill([x1 - 1.8, x1, x1 + 1.8], [y1 + 4, y1, y1 + 4],
            color=color, lw=0)


def draw_panel(fig, language="en"):
    """Trace each disturbance through its active modes to the measured outputs."""
    zh = language == "zh"
    width, height = 72 * WIDTH, 72 * HEIGHT
    fraction = HEIGHT / fig.get_figheight()
    ax = fig.add_axes([0, 1 - fraction, 1, fraction],
                      xlim=(0, width), ylim=(0, height))
    ax.set_axis_off()

    def text(x, y, s, col=NAVY, fs=8, **kw):
        ax.text(x, y, s, ha="center", va="center", fontsize=fs, color=col, **kw)

    text(10, height-10, "(a)", fs=9, fontweight="semibold")
    # Both right-hand surfaces come from the same four beam angles.
    for x, label in [(114, "视线偏移" if zh else "LOS offset"),
                     (340, ("波束抖动" if zh else "Beam jitter") + r"  $\sigma_\theta$")]:
        text(x, height - 10, label, fs=8.5, fontweight="semibold")
        for side in (-1, 1):
            ax.plot([x+side*32, x+side*56, x+side*56],
                    [height-10, height-10, height-16], lw=0.7, color="#8393A8")

    alpha, beta, amplitude, phase = arm_patterns()
    columns = [
        (58, "消零基线" if zh else "Nulling axis", alpha, colors.ALPHA, r"$\delta_i=x_i\alpha_0$"),
        (170, "成像基线" if zh else "Imaging axis", beta, colors.BETA, r"$\delta_i=y_i\beta_0$"),
        (284, "力臂" if zh else "Lever arm", phase, colors.LEVER,
         r"$\delta_i=\mathbf{\ell}_i\cdot\mathbf{\theta}_i$"),
        (396, "耦合" if zh else "Coupling", amplitude, colors.COUPLING,
         r"$\delta a_i\propto-|\mathbf{\theta}_i|^2$"),
    ]
    for x, title, h, col, equation in columns:
        text(x, height - 23, title, col)
        box = 110
        view = fig.add_axes([(x-box/2)/width, 1 - fraction*(height-164+box/2)/height,
                             box/width, fraction*box/height], projection="3d")
        modes.draw3d(view, h, col, outer_labels=True)
        is_jitter = x > width/2
        text(x, 124 if is_jitter else 115, equation, col, fs=8.5)
    # All four modes fluctuate. Only the dominant observable terms are routed.
    text(284, 112, r"$\mathrm{Var}(p_m)\propto\ell^2\sigma_\theta^2$", fs=7.5)
    text(396, 112, r"$\mathrm{Var}(a_m)\propto\sigma_\theta^4$", fs=7.5)

    # Dark arrows project physical perturbations onto the active modes.
    # The common piston does not affect intensity. The beta amplitude has
    # no leading term in the point-source sum or difference.
    outputs = {
        "leak": (LEAK, r"$\Delta S$"),
        "chop": (CHOP, r"$C$"),
        "mixed": (CHOP, r"$C$"),
        "loss": (LOSS, "损失" if zh else "Loss"),
    }
    for start, branch, x, w, labels, paths in NODES:
        arrow(ax, (start, 105), (x, 94), "#66758A")
        ax.add_patch(FancyBboxPatch((x-w/2, 75), w, 17, boxstyle="round,pad=0,rounding_size=4",
                                    lw=0.6, edgecolor="#9FAEC3", facecolor="#F1F5FA"))
        for i, (term, color) in enumerate(labels):
            text(x + (i - (len(labels)-1)/2) * 17, 84, term, color, fs=8.5)
        if len(labels) == 2:
            text(x, 84, ",", fs=8.5)
        for i, key in enumerate(paths):
            col, symbol = outputs[key]
            dx = (i - (len(paths)-1)/2) * 30
            arrow(ax, (x + dx/2, 73), (x + dx, 57), col, mixed=key == "mixed")
            text(x + dx, 50, symbol, col, fs=9)

    panels = [
        (8, 135, LEAK, ("恒星泄漏" if zh else "Stellar leakage") + r"  $\Delta S$",
         r"$p_\alpha^2,\ p_\tau^2,\ a_\alpha^2,\ a_\tau^2$", 2, True),
        (152, 164, CHOP, ("斩波差分" if zh else "Chop difference") + r"  $C$",
         None, 1, True),
        (325, 121, LOSS, "通光损失" if zh else "Throughput loss",
         r"$-\mathrm{E}[a_{\rm c}]\propto\sigma_\theta^2$", 2, False),
    ]
    ax.plot([8, 446], [38, 38], lw=0.65, color=colors.PALE)
    for left, w, col, title, terms, order, signed in panels:
        response(ax, left+6, 9, 26, 19, order, col, signed=signed)
        text(left+(w+33)/2, 26, title, col, fs=8)
        if terms:
            text(left+(w+33)/2, 12, terms, fs=8.2)

    # Inline key for the two kinds of arrows that enter the difference.
    ax.plot([193, 205], [12, 12], color=CHOP, lw=1)
    text(214, 12, r"$p_\beta$", fs=8.2)
    ax.plot([229, 243], [12, 12], color=CHOP, lw=1, ls=MIXED)
    text(277, 12, r"$p_\alpha a_\tau,\ p_\tau a_\alpha,\ p_\beta a_{\rm c}$", fs=8.2)


def save_panel(path):
    with plt.rc_context():
        modes.style()
        plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
        figure = plt.figure(figsize=(WIDTH, HEIGHT))
        draw_panel(figure)
        figure.savefig(path, dpi=300, facecolor="white")
        plt.close(figure)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=Path("fig6a.png"))
    save_panel(parser.parse_args().output)
