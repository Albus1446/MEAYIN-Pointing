"""pointing_modal_tolerance.py —— 指向误差的模式叠加容限计算器（工程接口）

输入：TOML 配置（默认 config/pointing_budget_example.toml）：目标、判据上限、跟踪器、各误差源规格、分配权重。
计算全部基于 nulling_ext.modal_budget 的响应表（每谱道 8 维模式状态的一、二阶系数），
不做逐实现正演；一次完整评估为毫秒量级。

三种用法
  1. 正演（forward）：给定各源规格 → 逐谱道、逐判据的比值；单源贡献、联合结果（含交叉项）、
     每个源在其他源不变时可放大的倍数（余量）。
  2. 反解（allocate）：给定权重 → 每个源在各判据下的分配容限，取最严者；再联合复核，
     若交叉项使联合超标则整体等比收缩。
  3. 对照（legacy）：用同一引擎复现旧流水线（pointing_tolerance.py、coupling_source_mapping、
     coupling_source_cov、coupling_temporal、coupling_response）的单源容限与等份分配，并计时。

产出（output/modal_budget/）
  pointing_modal_tolerance.csv     正演：逐谱道 × 判据 × 源（含"联合"与"各源之和"）
  pointing_modal_margin.csv        正演：每源最严判据、最严谱道、可放大倍数
  pointing_modal_allocation.csv    反解：每源每判据的分配值与最终分配
  pointing_modal_vs_legacy.csv     对照：旧值、引擎值、相对差、耗时
  pointing_modal_budget.png        (a) r_var 逐谱道堆叠 (b) r_leak 逐谱道堆叠 (c) 视线抖动 × 波束抖动 容限域
"""
from __future__ import annotations

import csv
import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for p in (HERE.parent, HERE, HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))

import coupling_common as cc  # noqa: E402
from nulling_ext import modal_budget as mb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

OUT = cc.REPO / "output" / "modal_budget"
OUT.mkdir(parents=True, exist_ok=True)
UAS = mb.MAS * 1e-3
CRITS = ("r_leak", "r_var", "r_bias", "r_mf", "r_thru")
CRIT_LABEL = {"r_leak": "泄漏", "r_var": "斩波方差", "r_bias": "系统残差", "r_mf": "假信号", "r_thru": "通光"}
SHARE_RULE = {"r_leak": 1.0, "r_var": 1.0, "r_thru": 1.0, "r_mf": 1.0, "r_bias": 0.5}   # 份额 w → w^rule
SRC_LABEL = {"los_offset_sky": "视线偏置（天球系）", "los_offset_array": "视线偏置（阵列系）",
             "los_jitter": "视线抖动", "beam_jitter": "波束抖动", "piston_iid": "piston 残差",
             "amplitude_iid": "振幅失配"}
KNOB = {"los_offset_sky": ("delta_uas", "µas"), "los_offset_array": ("alpha0_uas", "µas"),
        "los_jitter": ("sigma_uas", "µas"), "beam_jitter": ("sigma_mas", "mas"),
        "piston_iid": ("sigma_nm", "nm"), "amplitude_iid": ("sigma_pct", "%")}


# ---------------------------------------------------------------------------
# 配置 → 引擎源
# ---------------------------------------------------------------------------
def make_source(name, p, tracker=None, rej=2.8e-5, n_draw=8000):
    if name == "los_offset_sky":
        return mb.LOSOffset(delta=p["delta_uas"] * UAS, pa=np.deg2rad(p.get("pa_deg", 0.0)), frame="sky",
                            tracker=tracker, rej=rej)
    if name == "los_offset_array":
        return mb.LOSOffset(alpha0=p.get("alpha0_uas", 0.0) * UAS, beta0=p.get("beta0_uas", 0.0) * UAS,
                            tracker=tracker, rej=rej)
    if name == "los_jitter":
        return mb.LOSJitter(p["sigma_uas"] * UAS)
    if name == "beam_jitter":
        th0 = np.asarray(p.get("static_mas", np.zeros((4, 2))), float) * mb.MAS
        return mb.BeamJitter(sigma=p["sigma_mas"] * mb.MAS, D=cc.D_AP, theta0=th0,
                             lever=np.tile([p.get("lever_cm", 0.0) * 1e-2, 0.0], (4, 1)), n_draw=n_draw)
    if name == "piston_iid":
        return mb.PistonIID(p["sigma_nm"] * 1e-9)
    if name == "amplitude_iid":
        return mb.AmplitudeIID(p["sigma_pct"] * 1e-2)
    raise KeyError(name)


def scaled(p, name, s):
    """把源的规格整体乘 s（偏置类所有分量、抖动类 σ 同比缩放；杠杆臂、位置角不变）。"""
    q = dict(p)
    for k in ("delta_uas", "alpha0_uas", "beta0_uas", "sigma_uas", "sigma_mas", "sigma_nm", "sigma_pct"):
        if k in q:
            q[k] = q[k] * s
    if "static_mas" in q:
        q["static_mas"] = (np.asarray(q["static_mas"], float) * s).tolist()
    return q


class Calculator:
    def __init__(self, cfg):
        self.cfg = cfg
        t = cfg.get("target", {})
        self.b = cc.load_budget(t.get("star", "G2V"))
        self.rt = mb.ResponseTable.from_budget(self.b, L=cc.L, q=cc.Q, n_t=cc.N_PHI)
        self.B = mb.Budget(self.rt)
        self.planet = mb.planet_chop_template(self.b, self.rt, sep_mas=t.get("sep_mas", 100.0),
                                              pa_deg=t.get("pa_deg", 45.0))
        tr = cfg.get("tracker", {})
        m = tr.get("mode", "none")
        self.tracker = None if m in (None, "none") else m
        self.rej = tr.get("rej", 2.8e-5)
        self.limits = {c: float(v) for c, v in cfg.get("criteria", {}).items() if c in CRITS and v}
        self.specs = {k: v for k, v in cfg.get("sources", {}).items()}
        self.wl_um = self.rt.wl * 1e6

    def src(self, name, p):
        return make_source(name, p, self.tracker, self.rej)

    def evaluate(self, srcs):
        r = self.B.evaluate(srcs, planet=self.planet)
        return {c: np.asarray(r[c], float) for c in CRITS}

    def worst(self, r):
        """各判据的 max_λ(r/limit)，以及绑定判据。"""
        u = {c: float(np.max(r[c]) / self.limits[c]) for c in self.limits}
        c = max(u, key=u.get)
        return u, c

    # ------------------------------------------------------------------ 正演
    def forward(self):
        names = list(self.specs)
        S = {n: self.src(n, self.specs[n]) for n in names}
        single = {n: self.evaluate([S[n]]) for n in names}
        joint = self.evaluate(list(S.values()))
        ssum = {c: sum(single[n][c] for n in names) for c in CRITS}
        rows = []
        for i, w in enumerate(self.wl_um):
            for c in self.limits:
                row = dict(wl_um=round(float(w), 4), criterion=c, limit=self.limits[c],
                           joint=float(joint[c][i]), sum_of_single=float(ssum[c][i]))
                row.update({n: float(single[n][c][i]) for n in names})
                rows.append(row)
        margin = []
        for n in names:
            others = [S[m] for m in names if m != n]
            best = (np.inf, None, None)
            u_oth, c_oth = self.worst(self.evaluate(others)) if others else ({"r_leak": 0.0}, "r_leak")
            if u_oth[c_oth] >= 1.0:          # 其余源已用满某判据：该源没有可分配余量
                best = (0.0, f"{c_oth}（其余源已超标）", None)
            for c in (self.limits if best[0] > 0 else ()):
                x, curve = self.B.solve_scale(lambda s: self.src(n, scaled(self.specs[n], n, s)), c,
                                              target=self.limits[c], lo=1e-3, hi=1e3, others=others,
                                              planet=self.planet, it=40)
                if x < best[0]:
                    best = (x, c, float(self.wl_um[int(np.argmax(curve))]))
            u, _ = self.worst(single[n])
            cb = max(u, key=u.get)
            knob, unit = KNOB[n]
            margin.append(dict(source=n, label=SRC_LABEL[n], spec=f"{self.specs[n][knob]:g} {unit}",
                               alone_worst_ratio=u[cb], alone_binding=cb,
                               scale_allowed=best[0], binding_in_joint=best[1], binding_wl_um=best[2],
                               max_spec=f"{self.specs[n][knob] * best[0]:.4g} {unit}" if np.isfinite(best[0])
                               else "不受限"))
        uj, cj = self.worst(joint)
        return dict(rows=rows, margin=margin, single=single, joint=joint, joint_worst=uj, joint_binding=cj)

    # ------------------------------------------------------------------ 反解
    def allocate(self, weights=None, crits=None, base=None):
        w = dict(weights if weights is not None else self.cfg.get("allocation", {}))
        tot = sum(w.values())
        w = {k: v / tot for k, v in w.items()}
        if base is not None:              # 预留份额：权重不归一（base 为总份额，例如 4 个 0.2）
            w = {k: v * base for k, v in w.items()}
        crits = crits or list(self.limits)
        rows, final = [], {}
        for n, wn in w.items():
            spec = dict(self.specs.get(n, {}))
            knob, unit = KNOB[n]
            spec.setdefault(knob, 1.0)
            for k in ("delta_uas", "sigma_uas", "sigma_mas", "sigma_nm", "sigma_pct"):
                if k == knob:
                    spec[k] = 1.0
            if n == "los_offset_array":
                a0, b0 = spec.get("alpha0_uas", 1.0), spec.get("beta0_uas", 0.0)
                nrm = np.hypot(a0, b0) or 1.0
                spec["alpha0_uas"], spec["beta0_uas"] = a0 / nrm, b0 / nrm
            per = {}
            for c in crits:
                tgt = self.limits[c] * wn ** SHARE_RULE[c]
                x, _ = self.B.solve_scale(lambda s: self.src(n, scaled(spec, n, s)), c, target=tgt,
                                          lo=1e-5, hi=1e5, planet=self.planet)
                per[c] = x
            cb = min(per, key=per.get)
            final[n] = scaled(spec, n, per[cb])
            rows.append(dict(source=n, label=SRC_LABEL[n], weight=wn, unit=unit,
                             **{f"tol_{c}": per[c] for c in crits}, allocated=per[cb], binding=cb))
        # 联合复核（含交叉项）；超标则整体等比收缩
        srcs = lambda f: [self.src(n, scaled(final[n], n, f)) for n in final]  # noqa: E731
        uj, cj = self.worst({c: v for c, v in self.evaluate(srcs(1.0)).items()})
        shrink = 1.0
        if uj[cj] > 1.0:
            lo, hi = 0.5, 1.0
            for _ in range(40):
                m = 0.5 * (lo + hi)
                u, c = self.worst(self.evaluate(srcs(m)))
                lo, hi = (m, hi) if u[c] <= 1.0 else (lo, m)
            shrink = lo
        for r in rows:
            r["joint_check_max_ratio"] = uj[cj]
            r["joint_binding"] = cj
            r["shrink"] = shrink
            r["final"] = r["allocated"] * shrink
        return rows

    # ------------------------------------------------------------------ 容限域
    def region(self, lever_cm=1.0, n=36):
        """视线抖动 σ（µas）× 波束抖动 σ_θ（mas，ℓ 给定）平面上的 max_λ r_var 与 r_leak。

        两组：其他源 = 0；其他源 = 配置规格（piston、振幅、视线偏置等保持不变）。"""
        xs = np.logspace(-1.3, 0.5, n)       # µas
        ys = np.logspace(-0.3, 1.2, n)       # mas
        mL = [self.B.moments([mb.LOSJitter(x * UAS)]) for x in xs]
        mB = [self.B.moments([make_source("beam_jitter", dict(sigma_mas=y, lever_cm=lever_cm), n_draw=6000)])
              for y in ys]
        oth = [self.src(k, v) for k, v in self.specs.items() if k not in ("los_jitter", "beam_jitter")]
        mO, SO = self.B.moments(oth) if oth else (0.0, 0.0)
        out = {}
        for tag, (m0, S0) in (("alone", (0.0, 0.0)), ("with_others", (mO, SO))):
            V = np.empty((n, n)); Lk = np.empty((n, n))
            for i, (m1, S1) in enumerate(mL):
                for j, (m2, S2) in enumerate(mB):
                    r = self.rt.evaluate(m1 + m2 + m0, S1 + S2 + S0)
                    V[j, i] = r["r_var"].max(); Lk[j, i] = r["r_leak"].max()
            out[tag] = (V, Lk)
        return xs, ys, out


# ---------------------------------------------------------------------------
# 与旧流水线对照
# ---------------------------------------------------------------------------
def legacy(calc):
    j = lambda f: json.load(open(cc.REPO / "output" / f))  # noqa: E731
    pt = j("pointing/pointing_summary.json")["stars"]["G2V"]
    sm = j("coupling/source_mapping_summary.json")
    sv = j("coupling/source_covariance_summary.json")
    tp_ = j("coupling/temporal_summary.json")
    rs = j("coupling/response_summary.json")
    B, P = calc.B, calc.planet

    def tol(make, crit, lo=1e-3, hi=1e4):
        t0 = time.perf_counter()
        x, _ = B.solve_scale(make, crit, lo=lo, hi=hi, planet=P)
        return x, time.perf_counter() - t0

    bj = lambda lev: (lambda x: make_source("beam_jitter", dict(sigma_mas=x, lever_cm=lev), n_draw=8000))  # noqa
    items = [
        ("视线偏置（阵列系 α₀）· 泄漏", "µas", pt["boresight"]["tol_zodi_uas"], "pointing_tolerance.py",
         lambda x: mb.LOSOffset(alpha0=x * UAS), "r_leak"),
        ("视线偏置（阵列系 α₀）· 泄漏", "µas", sm["los_tol_uas"], "coupling_source_mapping (M1)",
         lambda x: mb.LOSOffset(alpha0=x * UAS), "r_leak"),
        ("波束抖动 ℓ = 0 · 泄漏", "mas", pt["beam"]["tol_zodi_mas"], "pointing_tolerance.py（κ = 0.0994）",
         bj(0.0), "r_leak"),
        ("波束抖动 ℓ = 0 · 泄漏", "mas", sm["jitter_tol_l0_mas"], "coupling_source_mapping (M2)", bj(0.0), "r_leak"),
        ("波束抖动 ℓ = 0 · 泄漏", "mas", rs["tol_theta_mas"], "coupling_response (R1)", bj(0.0), "r_leak"),
        ("波束抖动 ℓ = 1 cm · 泄漏", "mas", sm["jitter_tol_by_lever_mas"]["1cm"], "coupling_source_mapping (M3)",
         bj(1.0), "r_leak"),
        ("波束抖动 ℓ = 1 cm · 斩波方差", "mas", sv["chop_unity_sigma_mas"]["1cm"], "coupling_source_cov (K3)",
         bj(1.0), "r_var"),
        ("波束抖动 ℓ = 5 cm · 斩波方差", "mas", sv["chop_unity_sigma_mas"]["5cm"], "coupling_source_cov (K3)",
         bj(5.0), "r_var"),
        ("视线抖动（β 逐步）· 斩波方差", "µas", tp_["beta_tol_perstep_uas"], "coupling_temporal (T2)",
         lambda x: mb.LOSJitter(x * UAS), "r_var"),
        ("piston i.i.d. · 泄漏", "nm", rs["tol_sigma_nm"], "coupling_response (R1)",
         lambda x: mb.PistonIID(x * 1e-9), "r_leak"),
    ]
    rows = []
    for lab, unit, old, src, make, crit in items:
        x, dt = tol(make, crit)
        rows.append(dict(quantity=lab, unit=unit, legacy_source=src, legacy=old, engine=x,
                         rel_diff_pct=100 * (x / old - 1), engine_time_s=dt))
    # 等份分配（coupling_response R4：5 轴 piston/通光/LOS/波束/面形，泄漏判据，各占 1/5）
    leg = {r["axis"]: r for r in csv.DictReader(open(cc.REPO / "output" / "coupling" / "joint_tolerance.csv",
                                                     encoding="utf-8-sig"))}
    c0 = Calculator({"target": calc.cfg.get("target", {}), "criteria": {"r_leak": 1.0},
                     "sources": {"piston_iid": dict(sigma_nm=1.0), "amplitude_iid": dict(sigma_pct=1.0),
                                 "los_offset_array": dict(alpha0_uas=1.0), "beam_jitter": dict(sigma_mas=1.0)}})
    t0 = time.perf_counter()
    al = c0.allocate(weights={"piston_iid": 1, "amplitude_iid": 1, "los_offset_array": 1, "beam_jitter": 1},
                     crits=["r_leak"], base=0.8)
    dt = time.perf_counter() - t0
    key = {"piston_iid": "piston（逐臂 RMS）", "amplitude_iid": "通光失配（逐臂 RMS）",
           "los_offset_array": "视线偏置 ΔRA", "beam_jitter": "波束抖动（逐轴 RMS，ℓ=0）"}
    for r in al:
        old = float(leg[key[r["source"]]]["allocated"].split()[0])
        rows.append(dict(quantity=f"等份分配（5 轴各 1/5）· {r['label']}", unit=r["unit"],
                         legacy_source="coupling_response (R4)", legacy=old, engine=r["allocated"],
                         rel_diff_pct=100 * (r["allocated"] / old - 1), engine_time_s=dt / len(al)))
    return rows, dict(joint_check=al[0]["joint_check_max_ratio"])


def time_exact(calc):
    """同一判据的精确逐实现正演（modal_validation.Exact，200 实现 × 360 步 × 31 谱道）耗时。"""
    import modal_validation as mv
    ex = mv.Exact(calc.b, calc.rt)
    spec = dict(theta=4.81 * mb.MAS, lever=0.01)
    t0 = time.perf_counter()
    for i in range(calc.rt.wl.size):
        ex.metrics(spec, i)
    t_exact = time.perf_counter() - t0
    src = make_source("beam_jitter", dict(sigma_mas=4.81, lever_cm=1.0))
    t0 = time.perf_counter()
    for _ in range(5):
        calc.evaluate([src])
    return t_exact, (time.perf_counter() - t0) / 5


# ---------------------------------------------------------------------------
# 出图
# ---------------------------------------------------------------------------
COL = {"los_offset_sky": "#D55E00", "los_offset_array": "#E69F00", "los_jitter": "#0072B2",
       "beam_jitter": "#009E73", "piston_iid": "#999999", "amplitude_iid": "#CC79A7"}


def plot(calc, fw, reg, alloc, fname):
    fig, axs = plt.subplots(1, 3, figsize=(14.0, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05], wspace=0.30))
    w = calc.wl_um
    handles = {}
    for ax, c, tag in ((axs[0], "r_var", "a"), (axs[1], "r_leak", "b")):
        for n in calc.specs:
            v = fw["single"][n][c]
            if np.max(v) <= 1e-6:
                continue
            h, = ax.semilogy(w, v, color=COL[n], lw=1.3)
            handles[SRC_LABEL[n]] = h
        h, = ax.semilogy(w, fw["joint"][c], "k-", lw=1.8); handles["联合（引擎，含交叉项）"] = h
        h, = ax.semilogy(w, sum(fw["single"][n][c] for n in calc.specs), "k:", lw=1.2)
        handles["各源单独之和"] = h
        ax.axhline(calc.limits.get(c, 1.0), color="#B22222", ls="--", lw=1.0)
        ax.set_xlabel("波长 (µm)"); ax.set_ylabel(f"{CRIT_LABEL[c]}判据比值")
        ax.set_xlim(w[0], w[-1]); ax.set_ylim(1e-4, 2)
        ax.set_title(f"正演：{CRIT_LABEL[c]}（{c}）逐谱道，红虚线 = 上限", loc="left", fontsize=8.5)
        ax.text(-0.13, 1.04, tag, transform=ax.transAxes, fontweight="bold", fontsize=11)
    fig.legend(list(handles.values()), list(handles.keys()), frameon=False, fontsize=7.5, ncol=4,
               loc="lower center", bbox_to_anchor=(0.36, -0.06))
    ax = axs[2]
    xs, ys, out = reg
    V, Lk = out["with_others"]; V0, L0 = out["alone"]
    ax.contourf(xs, ys, np.maximum(V, Lk), levels=[0, 1], colors=["#dbe9f6"])
    c0 = ax.contour(xs, ys, V0, levels=[1.0], colors="#888888", linewidths=1.0, linestyles=":")
    c1 = ax.contour(xs, ys, V, levels=[1.0], colors="#0072B2", linewidths=1.6)
    c2 = ax.contour(xs, ys, Lk, levels=[1.0], colors="#D55E00", linewidths=1.6, linestyles="--")
    ax.clabel(c1, fmt={1.0: "斩波方差 = 1"}, fontsize=7); ax.clabel(c2, fmt={1.0: "泄漏 = 1"}, fontsize=7)
    ax.clabel(c0, fmt={1.0: "其他源 = 0"}, fontsize=6.5)
    sl = calc.specs.get("los_jitter", {}).get("sigma_uas"); sb = calc.specs.get("beam_jitter", {}).get("sigma_mas")
    if sl and sb:
        ax.plot(sl, sb, "k*", ms=10, label="配置规格")
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("视线抖动 σ（逐轴 RMS，µas）"); ax.set_ylabel("波束抖动 σ_θ（逐臂逐轴 RMS，mas，ℓ = 1 cm）")
    ax.set_title("容限域：其他源取配置值，浅蓝 = 可行", loc="left", fontsize=8.5)
    ax.text(-0.15, 1.04, "c", transform=ax.transAxes, fontweight="bold", fontsize=11)
    fig.savefig(fname, dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_csv(path, rows):
    keys = list(rows[0])
    for r in rows[1:]:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys); w.writeheader(); w.writerows(rows)


def main(cfg_path=None):
    cfg_path = Path(cfg_path or HERE.parent / "config" / "pointing_budget_example.toml")
    cfg = tomllib.load(open(cfg_path, "rb"))
    cc.setup_style()
    t0 = time.perf_counter()
    calc = Calculator(cfg)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter(); fw = calc.forward(); t_fw = time.perf_counter() - t0
    t0 = time.perf_counter(); al = calc.allocate(); t_al = time.perf_counter() - t0
    reg = calc.region(lever_cm=cfg.get("sources", {}).get("beam_jitter", {}).get("lever_cm", 1.0))
    lg, lg_extra = legacy(calc)
    t_exact, t_eng = time_exact(calc)
    write_csv(OUT / "pointing_modal_tolerance.csv", fw["rows"])
    write_csv(OUT / "pointing_modal_margin.csv", fw["margin"])
    write_csv(OUT / "pointing_modal_allocation.csv", al)
    write_csv(OUT / "pointing_modal_vs_legacy.csv", lg)
    plot(calc, fw, reg, al, OUT / "pointing_modal_budget.png")
    summary = dict(config=str(cfg_path.name), t_build_s=t_build, t_forward_s=t_fw, t_allocate_s=t_al,
                   t_exact_one_eval_s=t_exact, t_engine_one_eval_s=t_eng,
                   joint_worst=fw["joint_worst"], joint_binding=fw["joint_binding"],
                   legacy_equal_share_joint_check=lg_extra["joint_check"])
    json.dump(summary, open(OUT / "pointing_modal_summary.json", "w"), ensure_ascii=False, indent=1)
    return calc, fw, al, lg, summary


if __name__ == "__main__":
    _, fw, al, lg, s = main(sys.argv[1] if len(sys.argv) > 1 else None)
    print(json.dumps(s, ensure_ascii=False, indent=1))
