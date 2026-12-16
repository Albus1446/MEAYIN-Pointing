"""modal_validation.py —— 模式叠加（解析二阶矩）对精确正演的验证与适用范围

"精确正演"：逐步、逐实现构造每臂复因子 e_k(t) = A_k(t)·exp[2πi δ_k(t)/λ]，其中
  * 视线偏置/抖动 → 精确几何 piston δ_k = x_k α₀(t) + y_k β₀(t)（不展开）；
  * 波束抖动 → 精确模态重叠积分 c(t)（pointing_error.BeamPointingModel 的 W，不用 1−κt²）；
  * 杠杆臂 → 精确相位 2π ℓ θ_x / λ；静态 piston / 振幅模式按给定图样；
再用恒星盘二次型 e†He/4（对任意 e 精确）得到 S(t)、C(t)，统计出与引擎同口径的
r_leak、⟨Var C⟩_t/Var_ph、r_bias、通光损失。

扫描：每类源在 x/x_tol ∈ [0.1, 20] 内取 9 点（x_tol 为该源在 4.10 µm 的绑定判据容限），
在 4.10 µm 与 10.09 µm 两个谱道比较"引擎/精确"。另做 5 组跨源组合（相干相加、相消、交叉项）。

产出（output/modal_budget/）：modal_validation.png、modal_validation.csv、modal_validation_combos.csv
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
from nulling_ext.pointing_error import BeamPointingModel  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = cc.REPO / "output" / "modal_budget"
OUT.mkdir(parents=True, exist_ok=True)
UAS = mb.MAS * 1e-3
N_REAL = 200
SEED = 20261014


class Exact:
    """精确正演：由物理规格生成 e_k(t) 并计算恒星盘响应。"""

    def __init__(self, b, rt):
        self.b, self.rt = b, rt
        self.xk, self.yk = cp.collector_xy(cc.L, cc.Q)
        bpm = BeamPointingModel(ngrid=96)
        self._s = np.linspace(0.0, 36.0, 6001)
        self._c = np.array([float(np.real(np.sum(bpm.W * np.cos(np.sqrt(x) * bpm._rho_x)))) for x in self._s])
        self.psi = np.linspace(0, 2 * np.pi, cc.N_PHI, endpoint=False)

    def coupling(self, t):
        return np.interp(t ** 2, self._s, self._c)

    def arms(self, spec, wl, rng, n_real):
        nt = cc.N_PHI
        d = np.zeros((n_real, nt, 4)); A = np.ones((n_real, nt, 4))
        a0 = spec.get("alpha0", 0.0); b0 = spec.get("beta0", 0.0)
        if spec.get("delta", 0.0):
            ph = self.psi + spec.get("pa", 0.5)
            a0 = a0 + spec["delta"] * np.cos(ph); b0 = b0 + spec["delta"] * np.sin(ph)
        a0 = np.broadcast_to(a0, (nt,)); b0 = np.broadcast_to(b0, (nt,))
        d += (np.outer(a0, self.xk) + np.outer(b0, self.yk))[None]
        if spec.get("los_jit", 0.0):
            ja = rng.normal(0, spec["los_jit"], (n_real, nt, 1)); jb = rng.normal(0, spec["los_jit"], (n_real, nt, 1))
            d += ja * self.xk + jb * self.yk
        if spec.get("theta", 0.0):
            th = rng.normal(0, spec["theta"], (n_real, nt, 4, 2))
            t = np.pi * cc.D_AP * np.hypot(th[..., 0], th[..., 1]) / wl
            A = A * self.coupling(t)
            d += spec.get("lever", 0.0) * th[..., 0]
        if "pist_modes" in spec:
            d += np.asarray(spec["pist_modes"], float) @ cp.MODES
        if "amp_modes" in spec:
            A = A * (1 + np.asarray(spec["amp_modes"], float) @ cp.MODES)
        if spec.get("pist_iid", 0.0):
            d += rng.normal(0, spec["pist_iid"], d.shape)
        return d, A

    def metrics(self, spec, i, n_real=N_REAL, seed=SEED):
        wl = self.rt.wl[i]
        rng = np.random.default_rng(seed)
        d, A = self.arms(spec, wl, rng, n_real)
        H3, H4 = self.b["H3"][i], self.b["H4"][i]
        An = A / A.mean(axis=-1, keepdims=True)                      # 剔除振幅共模（泄漏口径）
        s3, s4, _ = cp.disk_response(An * np.exp(2j * np.pi * d / wl), H3, H4)
        _, _, C = cp.disk_response(A * np.exp(2j * np.pi * d / wl), H3, H4)
        S = s3 + s4
        mC = C.mean(axis=0)
        resid = mC - mC.mean()
        return dict(r_leak=(S.mean() - self.rt.S0[i]) / (2 * self.rt.n_zodi[i]),
                    r_varm=C.var(axis=0, ddof=1).mean() / self.rt.var_photon[i] if n_real > 1 else 0.0,
                    r_bias=np.sqrt((resid ** 2).mean() / self.rt.var_photon[i]),
                    thru=1 - (A.mean(axis=-1) ** 2).mean())


def engine_sources(spec):
    s = []
    if spec.get("alpha0", 0.0) or spec.get("beta0", 0.0):
        s.append(mb.LOSOffset(alpha0=spec.get("alpha0", 0.0), beta0=spec.get("beta0", 0.0)))
    if spec.get("delta", 0.0):
        s.append(mb.LOSOffset(delta=spec["delta"], pa=spec.get("pa", 0.5), frame="sky"))
    if spec.get("los_jit", 0.0):
        s.append(mb.LOSJitter(spec["los_jit"]))
    if spec.get("theta", 0.0):
        s.append(mb.BeamJitter(sigma=spec["theta"], D=cc.D_AP, lever=np.tile([spec.get("lever", 0.0), 0.0], (4, 1)),
                               n_draw=20000))
    if "pist_modes" in spec or "amp_modes" in spec:
        s.append(mb.StaticModes(piston_m=np.asarray(spec.get("pist_modes", np.zeros(4)), float),
                                amp=np.asarray(spec.get("amp_modes", np.zeros(4)), float)))
    if spec.get("pist_iid", 0.0):
        s.append(mb.PistonIID(spec["pist_iid"]))
    return s


def engine_metrics(B, spec, i):
    return source_metrics(B, engine_sources(spec), i)


def source_metrics(B, sources, i):
    r = B.evaluate(sources)
    return dict(r_leak=r["r_leak"][i], r_varm=r["vC"][i].mean() / B.rt.var_photon[i],
                r_bias=r["r_bias"][i], thru=r["thru_loss"][i])


SCANS = [  # (标签, 规格生成器(x), 4.10 µm 绑定判据容限 x_tol, 比较的指标)
    ("视线偏置 α₀（阵列系）", lambda x: dict(alpha0=x), 23.87 * UAS, "r_leak"),
    ("视线偏置 Δ（天球固定）", lambda x: dict(delta=x, pa=0.5), 1.157 * UAS, "r_bias"),
    ("视线抖动 σ", lambda x: dict(los_jit=x), 0.818 * UAS, "r_varm"),
    ("波束抖动 σ_θ（ℓ = 0）·泄漏", lambda x: dict(theta=x), 6.41 * mb.MAS, "r_leak"),
    ("波束抖动 σ_θ（ℓ = 0）·通光", lambda x: dict(theta=x), 10.69 * mb.MAS, "thru"),
    ("波束抖动 σ_θ（ℓ = 1 cm）·斩波", lambda x: dict(theta=x, lever=0.01), 4.81 * mb.MAS, "r_varm"),
]
COMBOS = [
    ("静态 α piston + 阵列系 α₀（同号相干）",
     dict(pist_modes=[0, 0.42e-9, 0, 0], alpha0=12 * UAS), "r_leak"),
    ("静态 α piston + 阵列系 α₀（反号相消）",
     dict(pist_modes=[0, -0.42e-9, 0, 0], alpha0=12 * UAS), "r_leak"),
    ("天球固定 Δ + 静态振幅 twist（交叉项 1ω）",
     dict(delta=10 * UAS, pa=0.5, amp_modes=[0, 0, 0, 1e-3]), "r_bias"),
    ("波束抖动 ℓ = 1 cm + piston i.i.d.",
     dict(theta=3 * mb.MAS, lever=0.01, pist_iid=0.6e-9), "r_varm"),
    ("视线抖动 + 波束抖动 + 静态振幅 twist",
     dict(los_jit=0.5 * UAS, theta=4 * mb.MAS, amp_modes=[0, 0, 0, 1e-3]), "r_varm"),
]


def main():
    cc.setup_style()
    b = cc.load_budget("G2V")
    rt = mb.ResponseTable.from_budget(b, L=cc.L, q=cc.Q, n_t=cc.N_PHI)
    B = mb.Budget(rt)
    ex = Exact(b, rt)
    iw = [0, int(np.argmin(np.abs(rt.wl - 10.09e-6)))]
    fr = np.logspace(-1, np.log10(20), 9)
    rows = []
    for lab, mk, xt, key in SCANS:
        for i in iw:
            for f in fr:
                spec = mk(f * xt)
                nr = 1 if key in ("r_bias",) or ("delta" in spec or "alpha0" in spec) else N_REAL
                e = engine_metrics(B, spec, i); x = ex.metrics(spec, i, n_real=nr)
                rows.append(dict(scan=lab, wl_um=rt.wl[i] * 1e6, x_over_tol=f, metric=key,
                                 engine=e[key], exact=x[key], ratio=e[key] / x[key] if x[key] else np.nan))
    with open(OUT / "modal_validation.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    crow = []
    for lab, spec, key in COMBOS:
        i = 0
        nr = 1 if key == "r_bias" or not any(k in spec for k in ("theta", "los_jit", "pist_iid")) else N_REAL
        # Split by physical source so the lever arm stays with the beam jitter
        # and the position angle stays with the sky-fixed offset.
        sources = engine_sources(spec)
        e = source_metrics(B, sources, i); x = ex.metrics(spec, i, n_real=nr)
        parts = [source_metrics(B, [source], i)[key] for source in sources]
        crow.append(dict(combo=lab, metric=key, engine=e[key], exact=x[key], ratio=e[key] / x[key],
                         naive_sum_of_parts=float(np.sum(parts))))
    with open(OUT / "modal_validation_combos.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(crow[0])); w.writeheader(); w.writerows(crow)
    plot(rows, crow, fr, rt, iw, OUT / "modal_validation.png")
    return rows, crow


def plot(rows, crow, fr, rt, iw, fname):
    import pandas as pd
    df = pd.DataFrame(rows)
    cols = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#56B4E9", "#E69F00"]
    fig, axs = plt.subplots(1, 4, figsize=(14.5, 4.4), gridspec_kw=dict(width_ratios=[1, 1, 0.62, 0.95], wspace=0.30))
    axs[2].axis("off"); axs = [axs[0], axs[1], axs[3]]
    for k, i in enumerate(iw):
        ax = axs[k]
        sub = df[np.isclose(df.wl_um, rt.wl[i] * 1e6)]
        for c, (lab, *_r) in zip(cols, SCANS):
            s = sub[sub.scan == lab]
            ax.semilogx(s.x_over_tol, (s.ratio - 1) * 100, "o-", color=c, ms=3.5, lw=1.3, label=lab)
        ax.axhspan(-10, 10, color="#eeeeee", zorder=0)
        ax.axhline(0, color="#999", lw=0.8); ax.axvline(1, color="#bbb", lw=0.8, ls="--")
        ax.set_ylim(-60, 60)
        ax.set_xlabel("误差幅度 / 4.10 µm 容限"); ax.set_ylabel("引擎相对精确正演的偏差 (%)")
        ax.set_title(f"λ = {rt.wl[i] * 1e6:.2f} µm：灰带 = ±10 %", loc="left", fontsize=8)
        ax.text(-0.13, 1.04, "ab"[k], transform=ax.transAxes, fontweight="bold", fontsize=11)
    axs[0].legend(frameon=False, fontsize=6.3, loc="lower left")
    ax = axs[2]
    y = np.arange(len(crow))
    ax.barh(y - 0.18, [r["exact"] for r in crow], 0.34, color="#bbbbbb", label="精确正演")
    ax.barh(y + 0.18, [r["engine"] for r in crow], 0.34, color="#0072B2", label="模式叠加引擎")
    ax.scatter([r["naive_sum_of_parts"] for r in crow], y + 0.18, marker="|", s=160, color="#D55E00", zorder=3,
               label="各源单独结果之和（无相干/交叉）")
    ax.set_yticks(y); ax.set_yticklabels([r["combo"] for r in crow], fontsize=7); ax.invert_yaxis()
    ax.set_xscale("log"); ax.set_xlim(0.03, 20)
    ax.set_xlabel("判据比值（4.10 µm，对数）")
    ax.legend(frameon=False, fontsize=6.3, loc="upper center", bbox_to_anchor=(0.35, -0.16), ncol=1)
    ax.set_title("组合误差：系数相干叠加 + 交叉项", loc="right", fontsize=8)
    ax.text(-0.9, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=11)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
