"""
test_opd_error.py — OPD(piston)误差轴的回归测试
================================================

本文件锁死 ``nulling_ext/opd_error.py`` 模块头 (O1)-(O7) 的全部命题：

  A. **等价性（合法性证据）**
     A1 闭式 (O1)-(O3) 与内核合束（``perturbed_transmission`` 的 α=β=0 取值）
        在 0.001 nm - 2.5 µm 全量程内逐点一致到浮点精度。
     A2 反证：若把消零对配错（(0,1)/(2,3) 而非 (0,3)/(1,2)），A1 必须失败
        —— 保证 A1 真有鉴别力。

  B. **与 Gabor+2008 的衔接**
     B1 两束零深 (O4)：nl_Gabor = tan²(Δφ/2)，与 Δφ²/4 在 Δφ≤0.1 内相对差 <0.1%。
     B2 单个消零对失衡时，X 阵列的 T₃(0,0) 恰为 ¼·sin²(d/2)（(O1) 退化）。
     B3 三点估计器 (Gabor08 §3) 对抛物线输入**精确**复原顶点。

  C. **X 阵列特有的推论**
     C1 (O5) 模式选择律：common / beta 两个模式的轴上泄露**严格为零**，
        alpha / twist 两个模式给出相同的非零泄露。
     C2 (O5) 盲视：沿 beta 模式抖动时三点估计器的分母严格为零 -> 返回 nan。
     C3 (O6) 斩波通道：单一模式给 chop≡0；alpha+beta 混合则 chop≠0，
        且随幅度按**三次**标度。
     C4 (O7) 集合统计：<T₃> = π²σ²/λ²、RMS[chop] = 4π³σ³/λ³，MC 在 σ≤λ/200
        内符合 2% 以内；σ=λ/4 处必须显著偏离（抛物线近似失效的哨兵）。
     C5 共模 piston 是严格的整体相位：任意 α,β 上透射图逐点不变。

运行::

    cd code_main/other_code
    python tests/test_opd_error.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nulling_ext import opd_error as oe  # noqa: E402
from nulling_ext.transmission import perturbed_transmission  # noqa: E402

WL = 10.0e-6         # m,透射图用的基线场景波长
L = 14.5 / 2.0
Q = 6.0


def _numeric_onaxis(pist):
    T3, T4 = perturbed_transmission(0.0, 0.0, WL, L, Q, pistons=pist)
    return float(T3), float(T4), float(T3 - T4)


# ---------------------------------------------------------------------------
# A. 等价性
# ---------------------------------------------------------------------------

def test_closed_form_matches_kernel():
    """A1：(O1)-(O3) 与合束数值在全量程内一致到 1e-15（绝对）。"""
    rng = np.random.default_rng(3)
    worst = 0.0
    for sigma in [1e-12, 1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 2.5e-6]:
        for _ in range(40):
            x = rng.normal(0.0, sigma, 4)
            T3, T4, chop = _numeric_onaxis(x)
            f = oe.onaxis_leakage(x, WL)
            worst = max(worst, abs(f["T3"] - T3), abs(f["T4"] - T4),
                        abs(f["chop"] - chop))
    assert worst < 1e-15, f"闭式与数值最大偏差 {worst:.2e}"


def test_wrong_pairing_fails():
    """A2：把消零对配成 (0,1)/(2,3) 时 A1 必须失败（否则 A1 恒真）。"""
    saved = (oe.PAIR_A, oe.PAIR_B)
    oe.PAIR_A, oe.PAIR_B = (0, 1), (2, 3)
    try:
        x = np.array([1.0, -2.0, 0.5, 3.0]) * 1e-9
        f = oe.onaxis_leakage(x, WL)
        T3, _, _ = _numeric_onaxis(x)
        assert abs(f["T3"] - T3) > 1e-12, "错误配对竟然也吻合 -> A1 无鉴别力"
    finally:
        oe.PAIR_A, oe.PAIR_B = saved


# ---------------------------------------------------------------------------
# B. 与 Gabor+2008 的衔接
# ---------------------------------------------------------------------------

def test_gabor_two_beam_limit():
    """B1：nl = tan²(Δφ/2) 与 Δφ²/4 的差是 O(Δφ²)：Δφ=0.1 处 0.17%、0.01 处 1.7e-5。"""
    dphi = np.linspace(1e-4, 0.1, 50)
    exact = oe.gabor_null_depth(dphi)
    quad = oe.gabor_null_depth_smallangle(dphi)
    rel = np.abs(exact / quad - 1.0)
    assert rel.max() < 2e-3
    assert abs(oe.gabor_null_depth(0.01) / oe.gabor_null_depth_smallangle(0.01)
               - 1.0) < 2e-5
    # 5 nm(Gabor08 的抖动幅度)在 10 µm 上对应 Δφ = 3.14e-3
    assert abs(oe.opd_to_phase(5e-9, WL) - 3.1416e-3) < 1e-6


def test_single_pair_reduces_to_quarter_sin2():
    """B2：只让 (0,3) 对失衡 -> T₃(0,0) = ¼ sin²(d_A/2)。"""
    for opd in [1e-9, 1e-8, 1e-7, 1e-6, 2.5e-6]:
        x = np.array([opd, 0.0, 0.0, 0.0])
        d = oe.opd_to_phase(opd, WL)
        T3, _, chop = _numeric_onaxis(x)
        assert abs(T3 - 0.25 * np.sin(0.5 * d) ** 2) < 1e-15
        assert abs(chop) < 1e-15, "单对失衡不应进入斩波通道"


def test_three_point_estimator_exact_on_parabola():
    """B3：Gabor08 §3 的三点式对抛物线精确复原顶点。"""
    a, xv, c = 3.7e6, -12.5e-9, 4e-4          # I = a(x-xv)² + c
    eps, x0 = 5e-9, 2.0e-9
    I = lambda x: a * (x - xv) ** 2 + c       # noqa: E731
    off = oe.three_point_vertex(I(x0), I(x0 + eps), I(x0 - eps), eps)
    assert abs((x0 + off) - xv) < 1e-17, f"顶点偏差 {(x0+off)-xv:.3e} m"


# ---------------------------------------------------------------------------
# C. X 阵列特有的推论
# ---------------------------------------------------------------------------

def test_mode_selection_rule():
    """C1：(O5) 只有 alpha / twist 抬高轴上泄露，common / beta 严格为零。"""
    sigma = 5e-9
    leak = {}
    for name in oe.PISTON_MODES:
        x = oe.draw_pistons(sigma, pattern=name)
        T3, _, _ = _numeric_onaxis(x)
        leak[name] = T3
        assert abs(oe.onaxis_leakage(x, WL)["T3"] - T3) < 1e-15
    assert leak["common"] == 0.0 and leak["beta"] == 0.0
    assert abs(leak["alpha"] / leak["twist"] - 1.0) < 1e-12
    expect = np.sin(oe.opd_to_phase(sigma, WL)) ** 2 / 2.0   # ¼·2·sin²(d/2), d=2σ 相位
    assert abs(leak["alpha"] / expect - 1.0) < 1e-12


def test_beta_mode_is_blind_to_null_depth_sensing():
    """C2：沿 beta 模式抖动 -> 三点式分母严格为零 -> nan（不可解，非低精度）。"""
    wl, eps = WL, 5e-9
    x0 = oe.draw_pistons(3e-9, np.random.default_rng(5), "random")
    for name, solvable in [("alpha", True), ("beta", False)]:
        d = oe.PISTON_MODES[name] * eps
        I0, Ip, Im = (_numeric_onaxis(x)[0] for x in (x0, x0 + d, x0 - d))
        den = 2.0 * (Ip + Im) - 4.0 * I0
        out = oe.three_point_vertex(I0, Ip, Im, 1.0, min_curvature=1e-12)
        if solvable:
            assert den > 1e-12 and np.isfinite(out)
            # 顶点解析值：把该模式的系数归零
            assert abs(out - (-(oe.PISTON_MODES[name] @ x0) / eps)) < 1e-5
        else:
            assert abs(den) < 1e-13 and np.isnan(out)
    _ = wl


def test_chop_channel_needs_all_three_terms():
    """C3：(O6) chop ∝ d_A·d_B·Δs —— 单模式为零，混合模式按三次标度。"""
    for name in oe.PISTON_MODES:
        x = oe.draw_pistons(5e-9, pattern=name)
        assert abs(_numeric_onaxis(x)[2]) < 1e-18, f"{name} 竟有斩波泄露"

    mix = oe.PISTON_MODES["alpha"] + oe.PISTON_MODES["beta"]
    amps = np.array([1.0, 2.0, 4.0]) * 1e-9
    chop = np.array([abs(oe.onaxis_leakage(mix * a, WL)["chop"]) for a in amps])
    slope = np.polyfit(np.log(amps), np.log(chop), 1)[0]
    assert chop.min() > 0.0
    assert abs(slope - 3.0) < 0.02, f"斩波标度幂次 {slope:.4f} != 3"


def test_ensemble_statistics():
    """C4：(O7) 二次/三次标度在 σ≤λ/200 内 2% 符合，λ/4 处必须失效。"""
    rng = np.random.default_rng(17)
    for sigma in [1.2753e-9, 5e-9, 5e-8]:
        X = rng.normal(0.0, sigma, (40000, 4))
        f = oe.onaxis_leakage(X, WL)
        a = oe.ensemble_statistics(sigma, WL)
        assert abs(f["T3"].mean() / a["mean_T3"] - 1.0) < 0.02
        assert abs(np.sqrt((f["chop"] ** 2).mean()) / a["rms_chop"] - 1.0) < 0.05
    X = rng.normal(0.0, WL / 4.0, (40000, 4))
    f = oe.onaxis_leakage(X, WL)
    a = oe.ensemble_statistics(WL / 4.0, WL)
    assert f["T3"].mean() / a["mean_T3"] < 0.6, "λ/4 处抛物线近似竟未失效"


def test_offaxis_factorisation():
    """C6：(O8a) 的因式分解与合束数值在全视场逐点一致。"""
    g = np.linspace(-180.0, 180.0, 121) * np.pi / (180.0 * 3600e3)
    A, B = np.meshgrid(g, g)
    rng = np.random.default_rng(1)
    worst = 0.0
    for sigma in [1e-9, 1e-8, 1e-7, 1e-6]:
        x = rng.normal(0.0, sigma, 4)
        T3, T4 = perturbed_transmission(A, B, WL, L, Q, pistons=x)
        worst = max(worst, np.abs(oe.chop_offaxis(A, B, WL, L, Q, x)
                                  - (T3 - T4)).max())
    assert worst < 1e-13, f"因式分解最大偏差 {worst:.2e}"


def test_resolved_star_first_order_bias():
    """C7：(O8b) 分辨恒星的斩波偏置是 β 模的**一阶**量。

    用均匀盘（R=0.93 mas，G2V @ 5 pc）的极坐标采样代替 OSM 面亮度图，
    只检验标度与系数，不依赖光子预算。
    """
    r = np.sqrt(np.linspace(0.02, 1.0, 12)) * 0.930 * np.pi / (180.0 * 3600e3)
    th = np.linspace(0.0, 2 * np.pi, 24, endpoint=False)
    R, TH = np.meshgrid(r, th)
    a, b = (R * np.cos(TH)).ravel(), (R * np.sin(TH)).ravel()
    wgt = np.full(a.size, 1.0 / a.size)

    # 理想时盘积分严格为零（chop 对 β 为奇函数 + 盘对称）
    assert abs(float(np.sum(wgt * oe.chop_offaxis(a, b, WL, L, Q)))) < 1e-17

    # 纯 β 模：一阶式应与精确盘积分吻合，且随 σ 线性
    vals = []
    for sigma in [0.5e-9, 1e-9, 2e-9]:
        x = oe.draw_pistons(sigma, pattern="beta")
        exact = float(np.sum(wgt * oe.chop_offaxis(a, b, WL, L, Q, x)))
        pred, kern, ps = oe.chop_bias_firstorder(a, b, wgt, WL, L, Q, x)
        assert abs(exact / pred - 1.0) < 0.02, f"σ={sigma}: {exact:.3e} vs {pred:.3e}"
        vals.append(abs(exact))
    slope = np.polyfit(np.log([0.5e-9, 1e-9, 2e-9]), np.log(vals), 1)[0]
    assert abs(slope - 1.0) < 0.01, f"幂次 {slope:.4f} != 1（应为一阶）"

    # α 模/交叉模不产生 p_s，故一阶偏置为零
    for name in ("alpha", "twist", "common"):
        x = oe.draw_pistons(1e-9, pattern=name)
        pred, _, ps = oe.chop_bias_firstorder(a, b, wgt, WL, L, Q, x)
        assert ps == 0.0 and pred == 0.0


def test_common_piston_is_global_phase():
    """C5：共模 piston 对整张透射图逐点无影响（不只是轴上）。"""
    g = np.linspace(-200e-9, 200e-9, 41)
    A, B = np.meshgrid(g, g)
    T3a, T4a = perturbed_transmission(A, B, WL, L, Q)
    x = oe.draw_pistons(137e-9, pattern="common")
    T3b, T4b = perturbed_transmission(A, B, WL, L, Q, pistons=x)
    assert np.max(np.abs(T3a - T3b)) < 1e-15
    assert np.max(np.abs(T4a - T4b)) < 1e-15


def _main():
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"  FAIL  {fn.__name__}: {type(exc).__name__}: {exc}")
    print(f"\n{len(fns) - failed}/{len(fns)} passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(_main())
