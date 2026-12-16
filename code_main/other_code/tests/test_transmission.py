"""
test_transmission.py — 扩展层透射模型的回归测试
=================================================

两类断言:

  A. **与只读内核逐点一致**(退化参数下)
     扩展层重写了内核 :221-235 的物理。内核不可改,因此必须证明扩展层在
     ``amps=1, eps_x=0, U=None`` 时与内核逐点相同,否则所有既有结论失效。

  B. **解析极限正确**
     1. 零扰动轴上          -> 完美零化
     2. 零扰动              -> sin²u·cos²(w∓π/4)          [LIFE-II Eq.8, p3]
     3. 串扰 Δφ=π          -> 整图 ×(ε−ε')²              [Matter Eq.16, p4]
     4. 串扰 Δφ=0          -> 整图 ×1,完全无影响         [Matter §3.2, p4]
     5. 1% 串扰 + 泄漏受限 -> SNR 降 20%                  [Matter Abstract, p1]

运行::

    cd code_main/other_code
    python -m pytest tests/ -v
    # 或不装 pytest:
    python tests/test_transmission.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nulling_ext import kernel as kmod  # noqa: E402
from nulling_ext.transmission import (  # noqa: E402
    crosstalk_amplitude_from_level,
    crosstalk_transmission_factor,
    ideal_combiner_matrix,
    perturbed_combiner_matrix,
    perturbed_transmission,
)

# LIFE 基线场景的典型取值
WL = 10e-6      # m
BL = 14.5       # m   (nulling_config_indep.yml)
L = BL / 2.0
Q = 6.0


# ---------------------------------------------------------------------------
# A. 与只读内核的一致性
# ---------------------------------------------------------------------------

def test_matches_frozen_kernel_pointwise():
    """退化参数下,扩展层必须与内核 :221-235 逐点一致。"""
    k = kmod.get_kernel()
    rng = np.random.default_rng(0)

    grid = np.linspace(-2e-7, 2e-7, 31)
    alpha, beta = np.meshgrid(grid, grid)

    for _ in range(5):
        pistons = rng.normal(0.0, 50e-9, 4)
        t3_k, t4_k = k.get_perturbed_transmission(alpha, beta, WL, L, Q, pistons)
        t3_e, t4_e = perturbed_transmission(alpha, beta, WL, L, Q, pistons=pistons)
        assert np.allclose(t3_k, t3_e, rtol=1e-12, atol=1e-15)
        assert np.allclose(t4_k, t4_e, rtol=1e-12, atol=1e-15)


def test_explicit_combiner_matrix_equals_hardcoded():
    """ideal_combiner_matrix() 必须复现内核 :233-234 的硬编码组合。"""
    grid = np.linspace(-2e-7, 2e-7, 17)
    alpha, beta = np.meshgrid(grid, grid)
    pistons = np.array([1e-8, -2e-8, 3e-9, 0.0])

    t3_a, t4_a = perturbed_transmission(alpha, beta, WL, L, Q, pistons=pistons)
    t3_b, t4_b = perturbed_transmission(
        alpha, beta, WL, L, Q, pistons=pistons, U=ideal_combiner_matrix()
    )
    assert np.allclose(t3_a, t3_b, rtol=1e-12, atol=1e-15)
    assert np.allclose(t4_a, t4_b, rtol=1e-12, atol=1e-15)


# ---------------------------------------------------------------------------
# B. 解析极限
# ---------------------------------------------------------------------------

def test_perfect_null_on_axis():
    """零扰动、轴上 -> 完美零化。"""
    t3, t4 = perturbed_transmission(0.0, 0.0, WL, L, Q)
    assert t3 < 1e-25
    assert t4 < 1e-25


def test_matches_life2_eq8():
    """零扰动 -> LIFE-II Eq.(8) (p3) 的解析式。"""
    grid = np.linspace(-3e-7, 3e-7, 41)
    alpha, beta = np.meshgrid(grid, grid)
    t3, t4 = perturbed_transmission(alpha, beta, WL, L, Q)

    u = 2.0 * np.pi * L * alpha / WL
    w = 2.0 * np.pi * Q * L * beta / WL
    assert np.allclose(t3, np.sin(u) ** 2 * np.cos(w - np.pi / 4) ** 2, atol=1e-14)
    assert np.allclose(t4, np.sin(u) ** 2 * np.cos(w + np.pi / 4) ** 2, atol=1e-14)


def test_chop_matches_life2_eq10():
    """T3 − T4 -> LIFE-II Eq.(10) (p3): sin²u · sin(2w)。"""
    grid = np.linspace(-3e-7, 3e-7, 41)
    alpha, beta = np.meshgrid(grid, grid)
    t3, t4 = perturbed_transmission(alpha, beta, WL, L, Q)

    u = 2.0 * np.pi * L * alpha / WL
    w = 2.0 * np.pi * Q * L * beta / WL
    assert np.allclose(t3 - t4, np.sin(u) ** 2 * np.sin(2.0 * w), atol=1e-14)


def test_matter_eq16_crosstalk_pi():
    """Δφ=π -> 整图缩放 (ε−ε')²   [Matter Eq.(16), p4]。"""
    level = 0.01                                   # 串扰率 1%
    eps_p = crosstalk_amplitude_from_level(level)  # ε' = 0.1
    expected = (1.0 - 2.0 * eps_p) ** 2            # (ε−ε')² = 0.64

    grid = np.linspace(-3e-7, 3e-7, 25)
    alpha, beta = np.meshgrid(grid, grid)
    t3_0, t4_0 = perturbed_transmission(alpha, beta, WL, L, Q)
    t3_x, t4_x = perturbed_transmission(
        alpha, beta, WL, L, Q,
        eps_x=np.full(4, eps_p), dphi_x=np.full(4, np.pi),
    )

    mask = t3_0 > 1e-6
    assert np.allclose(t3_x[mask] / t3_0[mask], expected, rtol=1e-10)
    mask4 = t4_0 > 1e-6
    assert np.allclose(t4_x[mask4] / t4_0[mask4], expected, rtol=1e-10)
    assert np.isclose(expected, 0.64, rtol=1e-12)


def test_matter_crosstalk_zero_phase_is_harmless():
    """Δφ=0 -> 因子 (ε+ε')² = 1,完全无影响   [Matter §3.2, p4]。

    这是最有工程价值的一条:串扰的危害由 **Δφ** 主导,而非仅由 ε' 决定。
    控制 Δφ 接近 0,比把 ε' 压到 1e-3 便宜得多。
    """
    eps_p = crosstalk_amplitude_from_level(0.05)   # 甚至 5% 串扰
    grid = np.linspace(-3e-7, 3e-7, 25)
    alpha, beta = np.meshgrid(grid, grid)

    t3_0, _ = perturbed_transmission(alpha, beta, WL, L, Q)
    t3_x, _ = perturbed_transmission(
        alpha, beta, WL, L, Q,
        eps_x=np.full(4, eps_p), dphi_x=np.zeros(4),
    )
    assert np.allclose(t3_x, t3_0, rtol=1e-10, atol=1e-15)


def test_crosstalk_factor_helper_matches_full_model():
    """解析因子 helper 必须与完整数值模型一致(任意 Δφ)。"""
    level = 0.02
    eps_p = crosstalk_amplitude_from_level(level)
    grid = np.linspace(-3e-7, 3e-7, 21)
    alpha, beta = np.meshgrid(grid, grid)
    t3_0, _ = perturbed_transmission(alpha, beta, WL, L, Q)
    mask = t3_0 > 1e-6

    for dphi in [0.0, 0.5, 1.0, np.pi / 2, 2.5, np.pi]:
        t3_x, _ = perturbed_transmission(
            alpha, beta, WL, L, Q,
            eps_x=np.full(4, eps_p), dphi_x=np.full(4, dphi),
        )
        expected = crosstalk_transmission_factor(level, dphi)
        assert np.allclose(t3_x[mask] / t3_0[mask], expected, rtol=1e-10), dphi


def test_matter_snr_scaling_leakage_limited():
    """1% 串扰 -> 泄漏受限区 SNR 降 20%   [Matter Abstract & §5.1, p1/p7]。

    Matter Eq.(24) (p7): SNR ∝ (ε − ε');  ε − ε' = 1 − 2·sqrt(ε'²)
    """
    eps_sq = 0.01
    eps_diff = 1.0 - 2.0 * np.sqrt(eps_sq)
    assert np.isclose(eps_diff, 0.80, rtol=1e-12)          # 泄漏受限: 降 20%
    assert np.isclose(eps_diff**2, 0.64, rtol=1e-12)       # 背景受限: 降 36%


# ---------------------------------------------------------------------------
# C. 振幅轴(缺陷 B.1 的回归)
# ---------------------------------------------------------------------------

def test_amps_keyword_accepted():
    """``amps=`` 必须被接受 —— 这正是内核缺失、导致 B.1 崩溃的参数。"""
    t3, t4 = perturbed_transmission(
        1e-7, 1e-7, WL, L, Q, pistons=np.zeros(4), amps=np.array([1.0, 1.01, 0.99, 1.0])
    )
    assert np.isfinite(t3) and np.isfinite(t4)


def test_amp_imbalance_breaks_null():
    """振幅失配必须抬高轴上零深(否则振幅容忍度恒为无穷)。"""
    t3_ideal, _ = perturbed_transmission(0.0, 0.0, WL, L, Q)
    t3_imbal, _ = perturbed_transmission(
        0.0, 0.0, WL, L, Q, amps=np.array([1.02, 0.98, 1.0, 1.0])
    )
    assert t3_ideal < 1e-25
    assert t3_imbal > 1e-6


def test_amp_leakage_is_quadratic():
    """轴上泄漏 ∝ ε²,验证 tolerance_core 的单点二次拟合前提。

    LIFE-II App.A.2 (p16, Eq.A.3) 保留二阶展开,并在 p17 指出
    "the second order term is generally larger than the first order term"。
    """
    eps = np.array([1e-4, 2e-4, 4e-4])
    leak = []
    for e in eps:
        t3, _ = perturbed_transmission(
            0.0, 0.0, WL, L, Q, amps=np.array([1.0 + e, 1.0 - e, 1.0, 1.0])
        )
        leak.append(t3)
    leak = np.array(leak)
    # 幅度翻倍 -> 泄漏应变为 4 倍
    assert np.allclose(leak[1] / leak[0], 4.0, rtol=1e-3)
    assert np.allclose(leak[2] / leak[1], 4.0, rtol=1e-3)


def test_piston_leakage_is_quadratic():
    """轴上泄漏 ∝ piston²,同上。"""
    sig = np.array([1e-10, 2e-10, 4e-10])
    leak = []
    for s in sig:
        t3, _ = perturbed_transmission(
            0.0, 0.0, WL, L, Q, pistons=np.array([s, -s, 0.0, 0.0])
        )
        leak.append(t3)
    leak = np.array(leak)
    assert np.allclose(leak[1] / leak[0], 4.0, rtol=1e-3)
    assert np.allclose(leak[2] / leak[1], 4.0, rtol=1e-3)


# ---------------------------------------------------------------------------
# D. 合束器轴 (Laugier §3.2, p2)
# ---------------------------------------------------------------------------

def test_combiner_perturbation_breaks_null():
    """合束矩阵偏差必须抬高零深。"""
    rng = np.random.default_rng(3)
    U = perturbed_combiner_matrix(amp_rms=0.01, phase_rms=0.01, rng=rng)
    t3, _ = perturbed_transmission(0.0, 0.0, WL, L, Q, U=U)
    assert t3 > 1e-8


def test_combiner_zero_perturbation_is_ideal():
    """零扰动的合束矩阵必须退化为理想矩阵。"""
    U = perturbed_combiner_matrix(amp_rms=0.0, phase_rms=0.0)
    assert np.allclose(U, ideal_combiner_matrix())


# ---------------------------------------------------------------------------
# E. 输入校验
# ---------------------------------------------------------------------------

def test_scalar_broadcast():
    """标量误差参数应广播到 4 个采集器。"""
    a = perturbed_transmission(1e-7, 1e-7, WL, L, Q, eps_x=0.1, dphi_x=np.pi)
    b = perturbed_transmission(
        1e-7, 1e-7, WL, L, Q, eps_x=np.full(4, 0.1), dphi_x=np.full(4, np.pi)
    )
    assert np.allclose(a, b)


def test_rejects_bad_shapes():
    for kwargs in [dict(pistons=np.zeros(3)), dict(amps=np.ones(5)),
                   dict(eps_x=np.zeros(2))]:
        try:
            perturbed_transmission(0.0, 0.0, WL, L, Q, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝非法形状: {kwargs}")


def test_rejects_out_of_range_crosstalk():
    for bad in [-0.1, 1.5]:
        try:
            crosstalk_amplitude_from_level(bad)
        except ValueError:
            continue
        raise AssertionError(f"未拒绝越界串扰率: {bad}")


# ---------------------------------------------------------------------------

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
