"""消零干涉透射图（mode 3 / mode 4 / 差分 chop）成图。

调用链
------
内核 ``nulling_main_indep.py:221-234`` 的 ``get_perturbed_transmission`` 给出
X 型阵列两个暗输出的透射率；扩展层 ``nulling_ext/transmission.py:133``
``perturbed_transmission`` 是它的超集（额外支持 amps / eps_x / dphi_x / U 四条
误差轴，理想参数下与内核逐点一致，由 tests/test_transmission.py:71 锁死）。
本脚本只做网格化 + 成图，不引入任何新物理。

几何与判据出处
--------------
* 采集器坐标 x=[L,L,-L,-L], y=[qL,-qL,-qL,qL]  -> 内核 :223-224
* L = baseline/2, q = ratio                     -> 内核 :647, :256
* baseline = 14.5 m, ratio = 6                  -> nulling_config_indep.yml:12
* 行星角距 0.1 arcsec（图中红色虚线圆）          -> nulling_config_indep.yml:26
* chop = T3 - T4                                -> 内核 :311-316

三张图的物理读法
----------------
mode 3 / mode 4 : 沿消零基线方向 (ΔRA, 即 α) 是 sin²，周期 λ/(2L)=λ/b，中心一条
    宽暗带 —— 消零是**一条零线**而非零点；沿成像基线方向 (ΔDec, 即 β) 是 cos²
    带 ∓π/4 偏置，周期 λ/(2qL)=λ/(qb)，比前者密 q=6 倍。
chop      : 两路相减，恒星（居中、对称）抵消，行星信号按 β 的奇函数保留
    -> 内核 :315 的 sin(4qπLβ/λ) 形式。这正是"扣信号型误差"能藏身的通道。

输出：output/transmission/ 下的 PNG 与 NPZ。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from nulling_ext.transmission import perturbed_transmission  # noqa: E402

REPO = HERE.parents[2]
OUT = REPO / "output" / "transmission"
OUT.mkdir(parents=True, exist_ok=True)

MAS = np.pi / (180.0 * 3600.0 * 1000.0)

# --- 配置（默认取 nulling_config_indep.yml 的基线场景）---
BASELINE_M = 14.5
RATIO_Q = 6.0
WAVELENGTH_M = 10.0e-6
FOV_MAS = 180.0
NPIX = 601
PLANET_SEP_MAS = 100.0

# 现行配色（红白蓝，ColorBrewer RdBu 反向）：零点为纯白、正向红、负向蓝。
# 差分图用满量程 [-1,1]，模式图只用正半程（白 -> 红）。
CMAP = LinearSegmentedColormap.from_list(
    "null_div_rwb",
    [(0.00, "#2166ac"), (0.25, "#87b6d8"), (0.50, "#ffffff"),
     (0.75, "#ef8a62"), (1.00, "#b2182b")],
)
CMAP_RWB = CMAP          # 兼容旧名

# 旧配色（黄灰蓝）：0 为中性灰，正向暖黄，负向深蓝。保留以复现改色前的图。
CMAP_YGB = LinearSegmentedColormap.from_list(
    "null_div",
    [(0.00, "#12305c"), (0.25, "#3f6ea3"), (0.50, "#9a9a9a"),
     (0.75, "#cfc79a"), (1.00, "#f8e33c")],
)


def transmission_grid(wl=WAVELENGTH_M, baseline=BASELINE_M, q=RATIO_Q,
                      fov_mas=FOV_MAS, npix=NPIX, **err):
    """返回 (alpha_mas, beta_mas, T3, T4, chop)。err 直接透传给 perturbed_transmission
    （pistons / amps / eps_x / dphi_x / U），因此同一函数可画理想图与受扰图。"""
    L = baseline / 2.0
    ax = np.linspace(-fov_mas, fov_mas, npix)
    A, B = np.meshgrid(ax * MAS, ax * MAS, indexing="xy")   # A->ΔRA(α), B->ΔDec(β)
    T3, T4 = perturbed_transmission(A, B, wl, L, q, **err)
    return ax, ax, T3, T4, T3 - T4


def plot_triptych(fname, wl=WAVELENGTH_M, baseline=BASELINE_M, q=RATIO_Q,
                  fov_mas=FOV_MAS, npix=NPIX, planet_sep_mas=PLANET_SEP_MAS,
                  suptitle=None, **err):
    ax_mas, _, T3, T4, chop = transmission_grid(wl, baseline, q, fov_mas, npix, **err)
    peak = max(np.nanmax(T3), np.nanmax(T4))
    T3n, T4n, chopn = T3 / peak, T4 / peak, chop / peak
    ext = [-fov_mas, fov_mas, -fov_mas, fov_mas]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.0), sharey=True)
    for a, data, title in zip(axes, (T3n, T4n, chopn),
                              ("Mode 3", "Mode 4", "Differential transmission map")):
        im = a.imshow(data, origin="lower", extent=ext, cmap=CMAP, vmin=-1.0, vmax=1.0,
                      interpolation="bilinear", aspect="equal")
        a.set_title(title, fontsize=13)
        a.set_xlabel(r"$\Delta$RA [mas]", fontsize=12)
        a.plot(0, 0, marker="*", mfc="white", mec="k", mew=0.8, markersize=12)
    axes[0].set_ylabel(r"$\Delta$Dec [mas]", fontsize=12)

    if planet_sep_mas:
        th = np.linspace(0, 2 * np.pi, 400)
        axes[2].plot(planet_sep_mas * np.cos(th), planet_sep_mas * np.sin(th),
                     ls="--", lw=2.0, color="red")

    cb = fig.colorbar(im, ax=axes, fraction=0.0165, pad=0.012)
    cb.set_label("Transmission [norm.]", fontsize=12)
    cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
    if suptitle:
        fig.suptitle(suptitle, fontsize=13)
    fig.savefig(fname, dpi=200, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return ax_mas, T3n, T4n, chopn


if __name__ == "__main__":
    lam_um = WAVELENGTH_M * 1e6
    ax_mas, T3, T4, chop = plot_triptych(
        OUT / "transmission_maps_ideal.png",
        suptitle=r"X-array  $b_{{null}}$={:.1f} m, $q$={:.0f}, $\lambda$={:.1f} $\mu$m"
                 .format(BASELINE_M, RATIO_Q, lam_um))

    np.savez_compressed(OUT / "transmission_maps_ideal.npz",
                        axis_mas=ax_mas, T3=T3, T4=T4, chop=chop,
                        baseline_m=BASELINE_M, ratio=RATIO_Q, wavelength_m=WAVELENGTH_M)

    # 条纹周期自检：α 向 λ/b，β 向 λ/(qb)
    p_a = WAVELENGTH_M / BASELINE_M / MAS
    p_b = WAVELENGTH_M / (RATIO_Q * BASELINE_M) / MAS
    print("条纹周期  ΔRA: {:.1f} mas (λ/b)   ΔDec: {:.1f} mas (λ/qb)".format(p_a, p_b))
    print("轴上透射  T3(0,0) = {:.3e}   chop(0,0) = {:.3e}".format(
        T3[NPIX // 2, NPIX // 2], chop[NPIX // 2, NPIX // 2]))
    print("chop 关于 ΔDec 的奇对称残差: {:.2e}".format(
        np.abs(chop + chop[::-1, :]).max()))
    print("written ->", OUT)
