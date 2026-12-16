"""pointing_baseline_sweep.py —— 指向容限随消零基线 b 的变化（觅音变基线）

觅音按目标选择基线并在多条基线上取数据（官方观测模型 L_list × theta_list）。本脚本固定目标
（G2V @ 5 pc、行星 100 mas / PA 45°、31 谱道、10 h / 360 步、q = 6、D = 4 m），只改 b，
对每条基线重建恒星盘 Hermitian 二次型（tolerance_core.target_from_preset(baseline_m=b)），
再用与 pointing_modal_chain.run() 完全相同的源与判据求逐谱道容限，取最严谱道。

产出 output/modal_budget/baseline_sweep/
  budget_G2V_b<b>.npz             每条基线的预算缓存
  pointing_tol_vs_baseline.csv    每条基线、每个(源, 判据)的最严谱道容限及该谱道
用法：PYTHONPATH=. python analysis/pointing_baseline_sweep.py [b1 b2 ...]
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
from nulling_ext import coupling as cp  # noqa: E402
from nulling_ext import modal_budget as mb  # noqa: E402
from nulling_ext.noise_budget import InstrumentNoiseConfig, instrument_photon_rates  # noqa: E402
import pointing_modal_chain as pmc  # noqa: E402

OUT = cc.REPO / "output" / "modal_budget" / "baseline_sweep"
OUT.mkdir(parents=True, exist_ok=True)
UAS = mb.MAS * 1e-3
B_DEFAULT = (8.0, 10.0, 12.0, 14.5, 18.0, 22.0, 28.0, 36.0)


def build_budget(b_m, star="G2V"):
    """同 coupling_common._build_budget，但基线 b_m 可变。"""
    import tolerance_core as tc
    T = tc.target_from_preset(star, ang_sep_arcsec=cc.SEP_MAS / 1e3, ang_pa_deg=cc.PA_DEG, baseline_m=b_m)
    P = tc.prep_target(T)
    L, Q = P["L"], P["q"]
    assert abs(L - b_m / 2) < 1e-9 and abs(Q - cc.Q) < 1e-9, (L, Q)
    bus = P["hub"].get("osm.bus")
    wl, wlw, area = P["wl"], P["wlw"], P["area"]
    eff = bus.data.inst["eff_tot"]
    fgamma = P["hub"].get("osm.planet_fgamma")
    dt = cc.INT_HOURS * 3600.0 / cc.N_PHI
    ncfg = InstrumentNoiseConfig.from_config(tc.make_config(T))
    therm, dark = instrument_photon_rates(wl, wlw, ncfg, quantum_eff=bus.data.options.array.get("quantum_eff", 0.7))
    scale = area * wlw * eff * dt
    H3 = np.empty((len(wl), 4, 4), complex); H4 = np.empty_like(H3)
    for i, w in enumerate(wl):
        Gs = cp.geo_basis(P["a_s"].ravel(), P["b_s"].ravel(), w, L, Q)
        H3[i], H4[i] = cp.hermitian_forms(Gs, P["map_star"][i].ravel() * scale[i])
    zodi = (P["lz3_id"] + P["ez3_id"]) * eff * dt
    return dict(wl=wl, wlw=wlw, scale=scale, n_planet=fgamma * scale, n_zodi=zodi,
                n_const=zodi + therm * dt + dark * dt, n_star_geo=P["sl3_id"] * eff * dt,
                read_var=np.array(float(ncfg.read_noise ** 2 * ncfg.pixels_per_bin)),
                H3=H3, H4=H4, star_rad=np.array(float(P["a_s"].max())), b_m=np.array(b_m))


def load(b_m, rebuild=False):
    f = OUT / f"budget_G2V_b{b_m:g}.npz"
    if f.exists() and not rebuild:
        z = np.load(f); return {k: z[k] for k in z.files}
    d = build_budget(b_m); np.savez(f, **d); return d


def tolerances(b_m):
    bud = load(b_m)
    rt = mb.ResponseTable.from_budget(bud, L=b_m / 2, q=cc.Q, n_t=cc.N_PHI)
    B = mb.Budget(rt)
    planet = mb.planet_chop_template(bud, rt, sep_mas=cc.SEP_MAS, pa_deg=cc.PA_DEG)
    xs = np.logspace(-3, 3.6, 72); xm = np.logspace(-1.5, 2.2, 48)
    PA = pmc.PA_SKY

    def bj(x, lev):
        return mb.BeamJitter(sigma=x * mb.MAS, D=cc.D_AP, lever=np.tile([lev, 0.0], (4, 1)), n_draw=8000)
    t = pmc.per_wl_tol
    C = {}
    C["los_a0_leak"] = t(B, lambda x: mb.LOSOffset(alpha0=x * UAS), "r_leak", xs)
    C["los_sky_leak"] = t(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA, frame="sky"), "r_leak", xs)
    C["los_sky_bias"] = t(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA, frame="sky"), "r_bias", xs)
    C["los_sky_mf"] = t(B, lambda x: mb.LOSOffset(delta=x * UAS, pa=PA, frame="sky"), "r_mf", xs, planet)
    C["los_jit_leak"] = t(B, lambda x: mb.LOSJitter(x * UAS), "r_leak", xs)
    C["los_jit_var"] = t(B, lambda x: mb.LOSJitter(x * UAS), "r_var", xs)
    for lev, tag in ((0.0, "0"), (0.01, "1cm"), (0.05, "5cm")):
        C[f"bj_{tag}_leak"] = t(B, lambda x: bj(x, lev), "r_leak", xm)
        C[f"bj_{tag}_var"] = t(B, lambda x: bj(x, lev), "r_var", xm)
    C["bj_thru"] = t(B, lambda x: bj(x, 0.0), "r_thru", xm)
    xp = np.logspace(-2, 2, 60)
    C["piston_leak"] = t(B, lambda x: mb.PistonIID(x * 1e-9), "r_leak", xp)
    # 几何量：恒星几何泄露 / 黄道光（4.10 µm）、行星在 4.10/10 µm 的平均 |斩波| 透射
    i0 = 0; i10 = int(np.argmin(abs(rt.wl - 10.09e-6)))
    extra = dict(geo_over_zodi_4um=float(bud["n_star_geo"][i0] / bud["n_zodi"][i0]),
                 planet_rms_chop_4um=float(np.sqrt(np.mean(planet[i0] ** 2)) / bud["n_planet"][i0]),
                 planet_rms_chop_10um=float(np.sqrt(np.mean(planet[i10] ** 2)) / bud["n_planet"][i10]))
    return rt, C, extra


def main(bs):
    rows = []
    for b_m in bs:
        rt, C, extra = tolerances(b_m)
        for k, v in C.items():
            j = int(np.argmin(v))
            rows.append(dict(b_m=b_m, key=k, tol=float(v[j]), wl_um=float(rt.wl[j] * 1e6)))
        for k, v in extra.items():
            rows.append(dict(b_m=b_m, key=k, tol=v, wl_um=4.10))
        print(f"b={b_m:5.1f} m  " + "  ".join(f"{k}={min(C[k]):.4g}" for k in
              ("los_a0_leak", "los_jit_var", "los_sky_bias", "bj_0_leak", "bj_1cm_var", "piston_leak")), flush=True)
    with open(OUT / "pointing_tol_vs_baseline.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["b_m", "key", "tol", "wl_um"]); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main([float(x) for x in sys.argv[1:]] or B_DEFAULT)
