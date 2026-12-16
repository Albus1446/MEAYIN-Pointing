"""coupling_common.py —— 耦合分析各脚本共用的场景、噪声预算与图面设置。

场景与既有分析一致：G2V @ 5 pc、行星 100 mas、31 谱道 4.10–18.22 µm、10 h / 360 自转步、
每步 100 s；b = 14.5 m（L = 7.25 m）、q = 6；D = 4 m。噪声预算口径同
``analysis/piston_error_study.budget``（OSM 正演 + InstrumentNoiseConfig），
额外缓存 zodi 计数（容限判据的本底）与理想几何泄露计数。

缓存：output/coupling/budget_<star>.npz（OSM 一次约数十秒；之后秒级读入）。
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "gradio_visualization"))

from nulling_ext import coupling as cp  # noqa: E402
from nulling_ext.noise_budget import InstrumentNoiseConfig, instrument_photon_rates  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "output" / "coupling"
OUT.mkdir(parents=True, exist_ok=True)

MAS = np.pi / 180 / 3600 / 1e3
B_M = 14.5
L = B_M / 2.0
Q = 6.0
D_AP = 4.0
SEP_MAS = 100.0
PA_DEG = 45.0
N_PHI = 360
INT_HOURS = 10.0

# 既有基准（回归检验用）
PHASE_TOL_NM = 1.2753
AMP_TOL_PCT = 0.200
LOS_TOL_ZODI_UAS = 23.87
JITTER_TOL_ZODI_MAS = 6.54
SURF_TOL_NM = 38.6

C_PHASE = "#2166ac"   # 相位族（蓝）
C_AMP = "#b2182b"     # 振幅族（红）
C_CROSS = "#6a3d9a"   # 交叉项
C_GREY = "#555555"


def setup_style():
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["font.size"] = 9
    plt.rcParams["axes.titlesize"] = 10
    plt.rcParams["axes.labelsize"] = 9
    plt.rcParams["legend.fontsize"] = 8
    plt.rcParams["savefig.dpi"] = 200


def panel_label(ax, s, y=-0.30):
    """面板编号置于横轴标注下方、居中加粗（论文体例）。"""
    ax.text(0.5, y, s, transform=ax.transAxes, ha="center", va="top", fontweight="bold")


def _build_budget(star="G2V"):
    import tolerance_core as tc

    T = tc.target_from_preset(star, ang_sep_arcsec=SEP_MAS / 1e3, ang_pa_deg=PA_DEG)
    P = tc.prep_target(T)
    bus = P["hub"].get("osm.bus")
    wl, wlw, area = P["wl"], P["wlw"], P["area"]
    assert abs(P["L"] - L) < 1e-9 and abs(P["q"] - Q) < 1e-9, (P["L"], P["q"])
    eff = bus.data.inst["eff_tot"]
    fgamma = P["hub"].get("osm.planet_fgamma")
    dt = INT_HOURS * 3600.0 / N_PHI
    ncfg = InstrumentNoiseConfig.from_config(tc.make_config(T))
    therm, dark = instrument_photon_rates(
        wl, wlw, ncfg, quantum_eff=bus.data.options.array.get("quantum_eff", 0.7))
    scale = area * wlw * eff * dt
    H3 = np.empty((len(wl), 4, 4), complex)
    H4 = np.empty_like(H3)
    for i, w in enumerate(wl):
        Gs = cp.geo_basis(P["a_s"].ravel(), P["b_s"].ravel(), w, L, Q)
        H3[i], H4[i] = cp.hermitian_forms(Gs, P["map_star"][i].ravel() * scale[i])
    zodi = (P["lz3_id"] + P["ez3_id"]) * eff * dt
    return dict(wl=wl, wlw=wlw, scale=scale, n_planet=fgamma * scale,
                n_zodi=zodi, n_const=zodi + therm * dt + dark * dt,
                n_star_geo=P["sl3_id"] * eff * dt,
                read_var=np.array(float(ncfg.read_noise ** 2 * ncfg.pixels_per_bin)),
                H3=H3, H4=H4, star_rad=np.array(float(P["a_s"].max())))


def load_budget(star="G2V", rebuild=False):
    f = OUT / f"budget_{star}.npz"
    if f.exists() and not rebuild:
        z = np.load(f)
        return {k: z[k] for k in z.files}
    b = _build_budget(star)
    np.savez(f, **b)
    return b


def planet_basis(wl, sep_mas=SEP_MAS, pa_deg=PA_DEG, n_phi=N_PHI):
    """行星的几何基 G_p (n_wl, n_phi, 4)，自转约定同 piston_error_study。"""
    psi = np.linspace(0.0, 2 * np.pi, n_phi, endpoint=False)
    ang = np.deg2rad(pa_deg) - psi
    a_p, b_p = sep_mas * np.cos(ang) * MAS, sep_mas * np.sin(ang) * MAS
    return np.stack([cp.geo_basis(a_p, b_p, w, L, Q) for w in wl]), psi
