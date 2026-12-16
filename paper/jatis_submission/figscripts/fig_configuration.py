"""MEAYIN 4+1 X-array configuration figure (to scale), English + Chinese.
Geometry from Eq. (pos) (drawn with the reference b=14.5 m, q=6, D=4 m; labels are symbolic, no numeric values shown):  x_k=(L,L,-L,-L), y_k=(qL,-qL,-qL,qL), k=0..3,
reference b=2L=14.5 m, q=6, D=4 m.  Nulling pairs (0,3),(1,2) share y; imaging baseline along y.
Run:  python3 figscripts/fig_configuration.py   ->  figures/fig_configuration.png, figures/fig_configuration_zh.png
Style follows analysis/paper_fig_modes.py style() (8/7/7 pt, closed frames, ticks in)."""
import os, sys
from pathlib import Path
import numpy as np, matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, RegularPolygon
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "code_main" / "other_code" / "analysis"))
import figure_colors as colors

B, Q, D = 14.5, 6.0, 4.0
L = B / 2
XK = np.array([L, L, -L, -L]); YK = np.array([Q*L, -Q*L, -Q*L, Q*L])
C_ALPHA, C_BETA = colors.ALPHA, colors.BETA
C_BEAM, C_REF = "#A68958", colors.REFERENCE
C_MIRROR, C_SHIELD, C_BUS = "#bcd3e6", "#d9c79b", "#6b6b6b"

TXT = {
 "en": dict(a="(a) Oblique view", b="(b) Plan view in the array frame",
            comb="beam combiner", los="LOS to host star", rot="array rotation\nabout LOS",
            arm="arm", pair="nulling pair", bnull=r"nulling baseline $b=2L$",
            bimg=r"imaging baseline $2qL=qb$", xlab=r"$y$  —  imaging-baseline direction ($\beta$)",
            ylab=r"$x$  —  nulling ($\alpha$)", D=r"$D=4$ m", beams="beam relay"),
 "zh": dict(a="(a) 斜视图", b="(b) 阵列坐标系俯视图",
            comb="合束航天器", los="视线 → 主星", rot="阵列绕视线\n旋转",
            arm="臂", pair="消零对", bnull=r"消零基线 $b=2L$",
            bimg=r"成像基线 $2qL=qb$", xlab=r"$y$  —  成像基线方向（$\beta$）",
            ylab=r"$x$  —  消零（$\alpha$）", D=r"$D=4$ m", beams="光束中继"),
}

def style():
    mpl.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"],
        "text.color": colors.NAVY, "axes.edgecolor": colors.NAVY,
        "xtick.color": colors.NAVY, "ytick.color": colors.NAVY,
        "axes.unicode_minus": False, "mathtext.fontset": "stixsans",
        "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 3.0, "ytick.major.size": 3.0, "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True, "axes.titlelocation": "left", "savefig.dpi": 300})

def disc(cx, cy, cz, r, n=48):
    t = np.linspace(0, 2*np.pi, n)
    return list(zip(cx + r*np.cos(t), cy + r*np.sin(t), np.full(n, cz)))

def hexagon(cx, cy, cz, r):
    t = np.linspace(0, 2*np.pi, 7)[:-1] + np.pi/6
    return list(zip(cx + r*np.cos(t), cy + r*np.sin(t), np.full(6, cz)))

def box(cx, cy, cz, sx, sy, sz):
    x0, x1, y0, y1, z0, z1 = cx-sx/2, cx+sx/2, cy-sy/2, cy+sy/2, cz-sz/2, cz+sz/2
    v = np.array([[x0,y0,z0],[x1,y0,z0],[x1,y1,z0],[x0,y1,z0],[x0,y0,z1],[x1,y0,z1],[x1,y1,z1],[x0,y1,z1]])
    f = [[0,1,2,3],[4,5,6,7],[0,1,5,4],[2,3,7,6],[1,2,6,5],[0,3,7,4]]
    return [[tuple(v[i]) for i in face] for face in f]

def spacecraft(ax, cx, cy, mirror_r, shield_r, bus):
    ax.add_collection3d(Poly3DCollection([hexagon(cx, cy, -1.4, shield_r)], facecolor=C_SHIELD, edgecolor="#8c7a4f", lw=0.4, alpha=0.95))
    ax.add_collection3d(Poly3DCollection(box(cx, cy, -0.7, bus, bus, 1.2), facecolor=C_BUS, edgecolor="#333333", lw=0.3, alpha=1))
    if mirror_r:
        ax.add_collection3d(Poly3DCollection([disc(cx, cy, 0.0, mirror_r)], facecolor=C_MIRROR, edgecolor="#4a6f8f", lw=0.5, alpha=1))

AZ, EL = np.deg2rad(-24.0), np.deg2rad(24.0)      # orthographic view direction (to scale, no perspective)

def proj(x, y, z):
    x, y, z = map(np.asarray, (x, y, z))
    u = -np.sin(AZ)*x + np.cos(AZ)*y
    v = -np.sin(EL)*np.cos(AZ)*x - np.sin(EL)*np.sin(AZ)*y + np.cos(EL)*z
    d = np.cos(EL)*np.cos(AZ)*x + np.cos(EL)*np.sin(AZ)*y + np.sin(EL)*z     # toward viewer
    return u, v, d

def poly(ax, pts, z, **kw):
    pts = np.array(pts); u, v, _ = proj(pts[:, 0], pts[:, 1], pts[:, 2])
    ax.fill(u, v, zorder=z, **kw)

def craft2d(ax, cx, cy, z0, mirror=True):
    shield_r, bus = (D/2*1.55, 1.3) if mirror else (2.6, 2.4)
    poly(ax, hexagon(cx, cy, -1.4, shield_r), z0, facecolor=C_SHIELD, edgecolor="#8c7a4f", lw=0.5)
    faces = box(cx, cy, -0.7 if mirror else -0.4, bus, bus, 1.2 if mirror else 1.8)
    for f in sorted(faces, key=lambda f: np.mean(proj(*np.array(f).T)[2])):
        poly(ax, f, z0+0.1, facecolor=C_BUS if mirror else "#8a8a8a", edgecolor="#333", lw=0.3)
    if mirror:
        poly(ax, disc(cx, cy, 0.0, D/2), z0+0.2, facecolor=C_MIRROR, edgecolor="#4a6f8f", lw=0.6)
        poly(ax, disc(cx, cy, 0.02, D/2*0.45), z0+0.25, facecolor="#e4eef6", edgecolor="none")

def line3(ax, xs, ys, zs, **kw):
    u, v, _ = proj(xs, ys, zs); ax.plot(u, v, **kw)

def panel_a(ax, T):
    zp = -1.4
    line3(ax, [L, L, -L, -L, L], [Q*L, -Q*L, -Q*L, Q*L, Q*L], [zp]*5, color=C_REF, lw=0.6, ls=(0, (3, 2)), zorder=1)
    for yy in (Q*L, -Q*L):
        line3(ax, [L, -L], [yy, yy], [zp, zp], color=C_ALPHA, lw=1.8, zorder=1.2)
    line3(ax, [L, L], [-Q*L, Q*L], [zp, zp], color=C_BETA, lw=1.5, zorder=1.2)
    for k in range(4):
        line3(ax, [XK[k], 0], [YK[k], 0], [0.1, 0.6], color=C_BEAM, lw=1.3, zorder=2)
    order = sorted(range(5), key=lambda i: proj(*(([XK[i], YK[i], 0]) if i < 4 else [0, 0, 0]))[2])
    for n, i in enumerate(order):
        if i < 4: craft2d(ax, XK[i], YK[i], 3+n)
        else:     craft2d(ax, 0, 0, 3+n, mirror=False)
    for k in range(4):
        u, v, _ = proj(XK[k], YK[k] + (4.6 if YK[k] > 0 else -4.6), 0.0)
        ax.text(u, v, f"{k}", fontsize=9, weight="bold", ha="center", va="center", zorder=20)
    u, v, _ = proj(0, Q*L + 6.5, zp); ax.text(u, v, r"$b$", color=C_ALPHA, fontsize=9, ha="center", va="center")
    u, v, _ = proj(L + 4.0, Q*L/2, zp); ax.text(u, v, r"$2qL$", color=C_BETA, fontsize=9, ha="center", va="top")
    u, v, _ = proj(0, 0, -1.4); ax.annotate(T["comb"], xy=(u, v-0.8), xytext=(u+9, v-8.5), fontsize=7, ha="left",
                 arrowprops=dict(arrowstyle="-", lw=0.5, color="#333"), zorder=20)
    (u0, v0, _), (u1, v1, _) = proj(0, 0, 1.6), proj(0, 0, 17.0)
    ax.add_patch(FancyArrowPatch((u0, v0), (u1, v1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="k", zorder=30))
    ax.plot([u1], [v1+1.4], marker="*", ms=9, color="#f2b705", mec="#a77d00", mew=0.5, zorder=31)
    ax.text(u1+1.8, v1+1.4, T["los"], fontsize=7, ha="left", va="center")
    t = np.linspace(0.15*np.pi, 1.85*np.pi, 90); r = 4.8
    u, v, _ = proj(r*np.cos(t), r*np.sin(t), np.full_like(t, 10.0))
    ax.plot(u, v, color="k", lw=0.6, zorder=29)
    ax.add_patch(FancyArrowPatch((u[-3], v[-3]), (u[-1], v[-1]), arrowstyle="-|>", mutation_scale=7, lw=0.6, color="k", zorder=29))
    ax.text(u.min()-1.2, v.mean(), T["rot"], fontsize=7, ha="right", va="center")
    ax.set_aspect("equal"); ax.autoscale_view(); ax.margins(0.02); ax.set_axis_off()

def panel_b(ax, T):
    # horizontal axis = y (imaging, beta), vertical = x (nulling, alpha)
    ax.plot([Q*L, -Q*L, -Q*L, Q*L, Q*L], [L, L, -L, -L, L], color=C_REF, lw=0.6, ls=(0, (3, 2)), zorder=0)
    for k in range(4):
        ax.plot([YK[k], 0], [XK[k], 0], color=C_BEAM, lw=0.9, zorder=1)
        ax.add_patch(Circle((YK[k], XK[k]), D/2, facecolor=C_MIRROR, edgecolor="#4a6f8f", lw=0.6, zorder=3))
        ax.text(YK[k], XK[k], f"{k}", ha="center", va="center", fontsize=8, weight="bold", zorder=4)
        off = 3.3 if XK[k] > 0 else -3.3
        ax.text(YK[k], XK[k]+off, rf"$({'+' if XK[k]>0 else '-'}L,\,{'+' if YK[k]>0 else '-'}qL)$", ha="center",
                va="bottom" if off > 0 else "top", fontsize=7)
    ax.add_patch(RegularPolygon((0, 0), 6, radius=1.6, facecolor="#8a8a8a", edgecolor="#333", lw=0.5, zorder=3))
    ax.text(0, -2.6, T["comb"], ha="center", va="top", fontsize=7)
    for yy, lab in ((Q*L, "(0,3)"), (-Q*L, "(1,2)")):
        sgn = 1 if yy > 0 else -1
        ax.annotate("", xy=(yy+sgn*4.2, L), xytext=(yy+sgn*4.2, -L),
                    arrowprops=dict(arrowstyle="<->", color=C_ALPHA, lw=0.9, shrinkA=0, shrinkB=0))
        ax.text(yy+sgn*6.6, 0, f"{T['pair']} {lab}\n" + r"$b=2L$", color=C_ALPHA, rotation=90, ha="center", va="center", fontsize=7, linespacing=1.3)
    ax.annotate("", xy=(Q*L, -L-6.2), xytext=(-Q*L, -L-6.2),
                arrowprops=dict(arrowstyle="<->", color=C_BETA, lw=0.9, shrinkA=0, shrinkB=0))
    ax.text(0, -L-6.8, T["bimg"], color=C_BETA, ha="center", va="top", fontsize=7)
    ax.set_aspect("equal"); ax.set_xlim(-55, 55); ax.set_ylim(-L-12, L+6)
    ax.set_xticks([-Q*L, 0, Q*L]); ax.set_xticklabels([r"$-qL$", "0", r"$+qL$"])
    ax.set_yticks([-L, 0, L]); ax.set_yticklabels([r"$-L$", "0", r"$+L$"])
    ax.set_xlabel(T["xlab"], color=C_BETA); ax.set_ylabel(T["ylab"], color=C_ALPHA)

def make(lang, out):
    style(); T = TXT[lang]
    if lang == "en":
        mpl.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]
    fig = plt.figure(figsize=(7.0, 4.9))
    axa = fig.add_axes([0.02, 0.47, 0.96, 0.47]); panel_a(axa, T)
    fig.text(0.02, 0.975, T["a"], fontsize=8, weight="bold", va="top")
    axb = fig.add_axes([0.09, 0.07, 0.88, 0.33]); panel_b(axb, T)
    fig.text(0.02, 0.43, T["b"], fontsize=8, weight="bold", va="top")
    fig.savefig(out, dpi=300); plt.close(fig)
    from PIL import Image, ImageChops
    im = Image.open(out).convert("RGB"); bg = Image.new("RGB", im.size, (255, 255, 255))
    l, t, r, b = ImageChops.difference(im, bg).getbbox(); p = 20
    im.crop((max(l-p, 0), max(t-p, 0), min(r+p, im.width), min(b+p, im.height))).save(out, dpi=(300, 300))
    print("wrote", out, Image.open(out).size)

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__)); fd = os.path.join(here, "..", "figures")
    make("en", os.path.join(fd, "fig_configuration.png"))
    make("zh", os.path.join(fd, "fig_configuration_zh.png"))
