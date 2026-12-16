"""modal_localization_check.py —— 工程后果检验：按"泄漏判据"与按"模式叠加（含斩波判据）"定的指向容限，
在同一星—行星源上给出的行星定位误差。

复用 tolerance_paradigms 的正演与定位估计器（G2V @ 5 pc、100 mas / PA 0°、10 h / 360 步、
逐道去 0ω + 匹配滤波），把指向误差以**精确**形式注入：
  视线抖动：逐步 α、β ~ N(0, σ²) → δ_k = x_k α + y_k β（几何精确）
  波束抖动：逐臂逐步 θ ~ N(0, σ_θ² I₂) → 振幅 = 精确模态耦合 c(θ) − 1，相位 = 杠杆臂 ℓθ_x
产出：output/modal_budget/modal_localization_check.csv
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

import tolerance_paradigms as tp  # noqa: E402
from nulling_ext.pointing_error import BeamPointingModel  # noqa: E402

OUT = tp.REPO / "output" / "modal_budget"
OUT.mkdir(parents=True, exist_ok=True)
UAS = tp.MAS * 1e-3
M = 200
CASES = [
    ("理想仪器", {}),
    ("视线抖动 23.9 µas（泄漏判据容限）", dict(los=23.87 * UAS)),
    ("视线抖动 0.82 µas（模式叠加：斩波判据容限）", dict(los=0.818 * UAS)),
    ("波束抖动 6.30 mas，ℓ = 1 cm（泄漏判据容限）", dict(theta=6.30 * tp.MAS, lever=0.01)),
    ("波束抖动 4.81 mas，ℓ = 1 cm（模式叠加：斩波判据容限）", dict(theta=4.81 * tp.MAS, lever=0.01)),
]


def main():
    bud = tp.budget()
    loc = tp.Locator(bud, "diag")
    Gp = tp.planet_basis(bud, [tp.SEP_MAS * np.cos(np.deg2rad(tp.PA_DEG))],
                         [tp.SEP_MAS * np.sin(np.deg2rad(tp.PA_DEG))])[0]
    bpm = BeamPointingModel(ngrid=96)
    s_tab = np.linspace(0, 36, 6001)
    c_tab = np.array([float(np.real(np.sum(bpm.W * np.cos(np.sqrt(x) * bpm._rho_x)))) for x in s_tab])
    wl0 = float(bud["wl"][0])
    rows = []
    for lab, sp in CASES:
        rng = np.random.default_rng(20261014)
        err = np.empty((M, 2)); edge = np.zeros(M, bool)
        for r in range(M):
            x = np.zeros((tp.N_PHI, 4)); da = np.zeros((tp.N_PHI, 4))
            if "los" in sp:
                a = rng.normal(0, sp["los"], (tp.N_PHI, 1)); b = rng.normal(0, sp["los"], (tp.N_PHI, 1))
                x += a * tp.XK + b * tp.YK
            if "theta" in sp:
                th = rng.normal(0, sp["theta"], (tp.N_PHI, 4, 2))
                x += sp.get("lever", 0.0) * th[..., 0]
                # 振幅耦合依赖波长：observe 的 da 为消色差，这里取各谱道 t² ∝ λ⁻² 的精确值不可行，
                # 故以 4.10 µm（最严谱道）的耦合损失作保守近似
                t = np.pi * 4.0 * np.hypot(th[..., 0], th[..., 1]) / wl0
                cc_ = np.interp(t ** 2, s_tab, c_tab)
                da += cc_ / cc_.mean(axis=1, keepdims=True) - 1.0
            err[r], _, edge[r] = loc.fit(tp.observe(bud, x, da, Gp, rng))
        e = err[~edge]
        rows.append(dict(case=lab, n=int((~edge).sum()), n_edge=int(edge.sum()),
                         rms_mas=float(np.sqrt((e ** 2).sum(axis=1).mean()))))
        print(rows[-1], flush=True)
    with open(OUT / "modal_localization_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    main()
