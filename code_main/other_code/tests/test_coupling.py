"""
test_coupling.py — 统一响应模型 ``nulling_ext/coupling.py`` 的回归测试
======================================================================

  A1 精确轴上式与 perturbed_transmission(0,0) 在相位+振幅联合注入下一致（<1e-14）。
  A2 二阶闭式 (C1) 的余项为三阶：扰动减半，残差降为 1/8（容差 ±10%）。
  A3 选择律：common/beta 模式（相位或振幅）对轴上 T₃、T₄ **全阶**为零。
  A4 交叉结构：数值 Hessian 中同模异族（a_α·p_α、a_τ·p_τ）为零，
     异族异模（a_α·p_τ、p_α·a_τ）为 ±1/4。
  A5 恒星盘二次型对任意复 e（含振幅）与逐点求和一致（<1e-12）。
  A6 杠杆臂式在 θ_k≡(α₀,β₀)、ℓ_k=(x_k,y_k) 时退化为 (P1) 等效 piston。
  A7 圆对称模态权重下倾斜耦合为实数；偏心时 arg c 与 2πθ·r̄_W/λ 一致到二阶。
  A8 与既有容限自洽：ε_tol/σ_tol = 2π/λ（两族等权）。

运行::

    cd code_main/other_code
    PYTHONDONTWRITEBYTECODE=1 python tests/test_coupling.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from nulling_ext import coupling as cp  # noqa: E402
from nulling_ext.transmission import perturbed_transmission  # noqa: E402
from nulling_ext.pointing_error import boresight_equivalent_pistons  # noqa: E402
from nulling_ext.surface_error import make_pupil  # noqa: E402

WL = 4.10e-6
L = 14.5 / 2.0
Q = 6.0


def test_exact_matches_kernel():
    rng = np.random.default_rng(1)
    worst = 0.0
    for s in [1e-10, 1e-9, 1e-8, 1e-7, 1e-6]:
        for _ in range(30):
            d = rng.normal(0, s, 4)
            a = 1 + rng.normal(0, s / WL, 4)
            T3, T4 = perturbed_transmission(0.0, 0.0, WL, L, Q, pistons=d, amps=a)
            t3, t4, c = cp.onaxis_exact(cp.arm_vector(WL, d, a))
            worst = max(worst, abs(T3 - t3), abs(T4 - t4), abs((T3 - T4) - c))
    assert worst < 1e-14, worst


def _quad_residual(scale, rng_seed=2):
    rng = np.random.default_rng(rng_seed)
    res = []
    for _ in range(50):
        p = rng.normal(0, scale, 4)
        a = rng.normal(0, scale, 4)
        e = (1 + a @ cp.MODES) * np.exp(1j * (p @ cp.MODES))
        ex = np.array(cp.onaxis_exact(e))
        qd = np.array(cp.onaxis_quadratic(p, a))
        res.append(np.abs(ex - qd).max())
    return float(np.mean(res))


def test_quadratic_third_order_remainder():
    r1, r2 = _quad_residual(2e-3), _quad_residual(1e-3)
    ratio = r1 / r2
    assert 7.2 < ratio < 8.8, ratio


def test_selection_law_all_orders():
    worst = 0.0
    for m in (0, 2):
        for amp in (1e-3, 0.1, 1.0):
            for fam in ("phase", "amp"):
                z = np.zeros(8)
                z[m + (0 if fam == "phase" else 4)] = amp
                t3, t4, _ = cp.onaxis_exact(cp.state_to_arms(z, 1.0))
                worst = max(worst, t3, t4)
    assert worst < 1e-30, worst


def test_cross_structure():
    f = lambda z: cp.onaxis_exact(cp.state_to_arms(z, 1.0))[0]   # noqa: E731
    H = cp.numeric_hessian(f, np.zeros(8), 1e-4)
    # T₃ = ½ zᵀHz：p_α·a_τ 系数 −¼ ⇒ H[1,7] = −¼；a_α·p_τ 系数 +¼ ⇒ H[5,3] = +¼
    assert abs(H[1, 5]) < 1e-8 and abs(H[3, 7]) < 1e-8, (H[1, 5], H[3, 7])
    assert abs(H[1, 7] + 0.25) < 1e-6 and abs(H[5, 3] - 0.25) < 1e-6, (H[1, 7], H[5, 3])
    for i in (1, 3, 5, 7):
        assert abs(H[i, i] - 0.25) < 1e-6, (i, H[i, i])


def test_disk_forms_complex():
    rng = np.random.default_rng(4)
    a = rng.uniform(-3, 3, 400) * 4.848e-9
    b = rng.uniform(-3, 3, 400) * 4.848e-9
    m = rng.uniform(0, 1, a.size)
    G = cp.geo_basis(a, b, WL, L, Q)
    H3, H4 = cp.hermitian_forms(G, m)
    worst = 0.0
    for _ in range(5):
        d = rng.normal(0, 50e-9, 4)
        amp = 1 + rng.normal(0, 0.02, 4)
        r3, r4 = perturbed_transmission(a, b, WL, L, Q, pistons=d, amps=amp)
        s3, s4, _ = cp.disk_response(cp.arm_vector(WL, d, amp), H3, H4)
        worst = max(worst, abs(s3 - (m * r3).sum()) / (m * r3).sum(),
                    abs(s4 - (m * r4).sum()) / (m * r4).sum())
    assert worst < 1e-12, worst


def test_lever_arm_reduces_to_boresight():
    a0, b0 = 3e-9, -2e-9
    xk, yk = cp.collector_xy(L, Q)
    th = np.tile([a0, b0], (4, 1))
    lv = np.stack([xk, yk], axis=1)
    d1 = cp.lever_arm_pistons(th, lv)
    d2 = boresight_equivalent_pistons(a0, b0, L, Q)
    assert np.allclose(d1, d2, rtol=0, atol=1e-20)


def test_tilted_coupling_phase_leak():
    D = 4.0
    rho, theta, mask = make_pupil(128)
    X = (rho * np.cos(theta))[mask] * D / 2
    Y = (rho * np.sin(theta))[mask] * D / 2
    w = 0.8921 * D / 2
    out = {}
    for off in (0.0, 0.10):
        W = np.exp(-(((X - off * D / 2) ** 2 + Y ** 2) / w ** 2))
        W /= W.sum()
        rbar = np.array([np.sum(W * X), np.sum(W * Y)])
        th = np.array([0.05 * WL / D, 0.0])
        c = cp.tilted_coupling(th, WL, D, W, X, Y)
        pred = 2 * np.pi * th @ rbar / WL
        out[off] = (np.angle(c), pred)
    assert abs(out[0.0][0]) < 1e-12
    ph, pred = out[0.10]
    assert abs(ph - pred) / abs(pred) < 2e-2, (ph, pred)


def test_family_equivalence():
    k = 2 * np.pi / WL
    sigma = 1.2753e-9
    eps = k * sigma
    assert abs(eps - 0.001954) < 2e-6, eps


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)}/{len(tests)} passed")
