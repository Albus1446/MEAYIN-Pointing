"""
test_pointing.py — 指向误差轴的回归测试
=========================================

本文件锁死的核心命题:**指向误差可以纳入论文 Eq.(ck) 的逐臂复标量框架**,
因此 ``tolerance_norm.tex:379``(§3.4 适用边界)中"指向抖动不满足该条件"的
断言应予修订。证据分两类:

  A. **等价性(合法性证据)**
     A1 视线偏置的等效 piston (P1) 与「平移源方向」逐点一致 —— 这是把指向
        误差写成 c_k 的**充分依据**,不是近似。
     A2 反证:若等效 piston 的图样写错(例如漏掉 y 分量或符号反),A1 必须失败
        —— 保证 A1 真有鉴别力,而不是恒真。

  B. **解析极限**
     B1 各向异性:沿成像基线(β)的偏置一阶不抬高轴上泄露;沿消零基线(α)的
        抬高量等于 (P2)。
     B2 图样因子 (P3) = 2:视线偏置比同 RMS 随机 piston 危险一倍。
     B3 视线偏置零共模 ⇒ 纯差模(加噪声型)。
     B4 自转中的固定天球偏置 ⇒ 泄露严格只含 DC 与 2ω [Bracewell 1978]。
     B5 波束抖动的模态耦合:θ→0 时 c→1;小角式 (P5) 与精确重叠积分吻合;
        c 为**实**数 ⇒ 不产生等效 piston。
     B6 共模/差模分解 (P6):纯共模抖动 var(δc)=0 而 |c̄|²<1(扣信号型);
        纯差模抖动反之(加噪声型)。
     B7 差模 σ_A ∝ σ_θ² ⇒ 泄露 ∝ σ_θ⁴(四次标度,与面形轴同构)。
     B8 由振幅轴容限反解的闭式与 MC 一致。

运行::

    cd code_main/other_code
    python tests/test_pointing.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nulling_ext.pointing_error import (  # noqa: E402
    MAS_TO_RAD,
    RAD_TO_MAS,
    BeamPointingModel,
    boresight_equivalent_pistons,
    boresight_leakage_smallangle,
    boresight_pattern_factor,
    boresight_tolerance_from_piston_tol,
    harmonic_content,
    rotating_boresight_pistons,
)
from nulling_ext.transmission import perturbed_transmission  # noqa: E402

WL = 4.1e-6          # m,论文的最严波长
BL = 14.5            # m,nulling_config_indep.yml
L = BL / 2.0
Q = 6.0
D = 4.0              # m,单孔径


# ---------------------------------------------------------------------------
# A. 等价性
# ---------------------------------------------------------------------------

def test_boresight_pistons_equal_source_shift():
    """A1:注入 (P1) 的 piston == 把源方向整体平移。逐点 rtol 1e-12。"""
    grid = np.linspace(-5e-9, 5e-9, 21)
    A, B = np.meshgrid(grid, grid)
    for a0, b0 in [(1e-9, 0.0), (0.0, 2e-9), (7e-10, -1.3e-9), (-2e-9, 3e-9)]:
        t3s, t4s = perturbed_transmission(A + a0, B + b0, WL, L, Q)
        pist = boresight_equivalent_pistons(a0, b0, L, Q)
        t3p, t4p = perturbed_transmission(A, B, WL, L, Q, pistons=pist)
        for got, ref, lab in [(t3p, t3s, "T3"), (t4p, t4s, "T4")]:
            dev = np.abs(got - ref).max() / max(ref.max(), 1e-300)
            if dev > 1e-12:
                raise AssertionError(
                    f"(a0,b0)=({a0:.2e},{b0:.2e}) 的 {lab} 偏差 {dev:.2e} > 1e-12")


def test_wrong_piston_pattern_breaks_equivalence():
    """A2 反证:图样写错(漏 y 分量 / 符号反)必须让 A1 失败。"""
    grid = np.linspace(-5e-9, 5e-9, 21)
    A, B = np.meshgrid(grid, grid)
    a0, b0 = 7e-10, -1.3e-9
    ref, _ = perturbed_transmission(A + a0, B + b0, WL, L, Q)
    x = np.array([L, L, -L, -L])
    y = np.array([Q * L, -Q * L, -Q * L, Q * L])
    for lab, bad in [("漏 y 分量", x * a0),
                     ("y 符号反", x * a0 - y * b0),
                     ("x/y 互换", y * a0 + x * b0)]:
        got, _ = perturbed_transmission(A, B, WL, L, Q, pistons=bad)
        dev = np.abs(got - ref).max() / ref.max()
        if dev < 1e-6:
            raise AssertionError(f"错误图样「{lab}」未被检出(偏差仅 {dev:.2e})")


# ---------------------------------------------------------------------------
# B. 解析极限
# ---------------------------------------------------------------------------

def test_beta_offset_does_not_raise_onaxis_leakage():
    """B1:消零是一条零线 —— 沿成像基线(β)的偏置一阶不抬高轴上泄露。"""
    for b0 in [1e-10, 1e-9, 1e-8]:
        t3, t4 = perturbed_transmission(
            0.0, 0.0, WL, L, Q, pistons=boresight_equivalent_pistons(0.0, b0, L, Q))
        if float(t3) > 1e-25 or float(t4) > 1e-25:
            raise AssertionError(f"β={b0:.1e} rad 给出非零轴上泄露 T3={float(t3):.3e}")


def test_alpha_offset_matches_analytic():
    """B1:沿消零基线的偏置抬高量 == (P2) 的 (2πLα₀/λ)²/2。"""
    for a0 in [1e-11, 1e-10, 5e-10]:
        t3, _ = perturbed_transmission(
            0.0, 0.0, WL, L, Q, pistons=boresight_equivalent_pistons(a0, 0.0, L, Q))
        ana = boresight_leakage_smallangle(a0, L, WL)
        if not np.isclose(float(t3), ana, rtol=1e-6):
            raise AssertionError(f"α={a0:.1e}: 数值 {float(t3):.6e} vs 解析 {ana:.6e}")


def test_boresight_pattern_factor_is_two():
    """B2 (P3):视线偏置图样的泄露 = 同 RMS 随机 piston 的 2 倍。"""
    a0 = 1e-10
    sig = L * a0                      # 图样各臂 |δ|=Lα₀,故 RMS 亦为 Lα₀
    t3, _ = perturbed_transmission(
        0.0, 0.0, WL, L, Q, pistons=boresight_equivalent_pistons(a0, 0.0, L, Q))
    rng = np.random.default_rng(3)
    rnd = np.mean([float(perturbed_transmission(
        0.0, 0.0, WL, L, Q, pistons=rng.normal(0.0, sig, 4))[0]) for _ in range(40000)])
    ratio = float(t3) / rnd
    if not np.isclose(ratio, boresight_pattern_factor(), rtol=0.03):
        raise AssertionError(f"图样因子实测 {ratio:.4f},应为 2(±3%)")


def test_boresight_is_pure_differential():
    """B3:Σδ_k = 0 ⇒ 零共模 ⇒ 视线偏置只走加噪声型判据。"""
    for a0, b0 in [(1e-9, 0.0), (0.0, 1e-9), (3e-10, -7e-10)]:
        pist = boresight_equivalent_pistons(a0, b0, L, Q)
        if abs(pist.sum()) > 1e-24:
            raise AssertionError(f"共模分量非零: Σδ = {pist.sum():.3e}")
        # 注意:不能用 np.allclose(pist, 0.0) —— 其默认 atol=1e-8 远大于 piston
        # 本身的量级(~1e-8 m),会把正常的差模误判为零。
        if np.abs(pist).max() == 0.0:
            raise AssertionError("差模分量不应为零")


def _boresight_series(offset_mas, phi, pa=0.3, chopped=False):
    pist = rotating_boresight_pistons(offset_mas * MAS_TO_RAD, pa, phi, L, Q)
    t3, t4 = zip(*[perturbed_transmission(0.0, 0.0, WL, L, Q, pistons=p) for p in pist])
    t3 = np.array([float(v) for v in t3])
    t4 = np.array([float(v) for v in t4])
    return t3 - t4 if chopped else t3


def test_rotating_boresight_single_output_is_2omega():
    """B4a [Bracewell 1978]:单暗输出的指向泄露由 2ω 主导。

    解析:泄露 ∝ sin²(p cos φ') 给出严格的 DC+2ω;而 T₃ 还含
    cos²(w∓π/4) 的 β 向调制(w = q·p·sin φ'),交叉项引入**奇次**残余,
    其功率份额应 ∝ Δ²(即 Δ→0 时消失)。本用例同时锁死主项与残余的标度。
    """
    phi = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    odd = []
    deltas = [0.02, 0.05, 0.1, 0.2]
    for d in deltas:
        h = harmonic_content(_boresight_series(d, phi), n_harm=8)
        if h["frac"][2] < 0.95:
            raise AssertionError(f"Δ={d} mas: 2ω 份额仅 {h['frac'][2]:.5f},应 >0.95")
        if h["frac"][4] > 1e-8:
            raise AssertionError(f"Δ={d} mas: 4ω 份额 {h['frac'][4]:.2e} 不应显著")
        odd.append(h["frac"][1::2].sum())
    slope = float(np.polyfit(np.log(deltas), np.log(odd), 1)[0])
    if not np.isclose(slope, 2.0, atol=0.1):
        raise AssertionError(f"奇次残余的 Δ 幂次为 {slope:.3f},应为 2")


def test_rotating_boresight_chopped_is_odd_only():
    """B4b [Bracewell 1978]:**斩波**通道的指向泄露只占 1ω 与 3ω。

    T₃−T₄ = sin²u·sin 2w 对 β 为奇函数,故固定天球偏置在斩波通道中只产生
    奇次谐波,且偶次**恒等于零**。这是 Bracewell "选取高次谐波可放松指向
    精度" 的可执行版本:把 1ω/3ω 剔除即可移除该系统差。
    """
    phi = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    for d in [0.05, 0.2]:
        h = harmonic_content(_boresight_series(d, phi, chopped=True), n_harm=8)
        low_odd = h["frac"][1] + h["frac"][3]
        if low_odd < 0.999:
            raise AssertionError(f"Δ={d} mas: 1ω+3ω 份额仅 {low_odd:.5f},应 >0.999")
        for k in [2, 4, 6, 8]:
            if h["frac"][k] > 1e-10:
                raise AssertionError(f"Δ={d} mas: 偶次 {k}ω 份额 {h['frac'][k]:.2e} 应为零")


def test_beam_coupling_limits_and_reality():
    """B5:θ→0 时 c→1;c 为实数(不产生等效 piston);小角式与精确值吻合。"""
    m = BeamPointingModel(ngrid=128)
    c0 = m.coupling(0.0, WL, D)
    if not np.isclose(float(np.real(c0)), 1.0, atol=1e-12):
        raise AssertionError(f"θ=0 的耦合应为 1,实测 {c0!r}")
    for f in [0.02, 0.05, 0.10]:
        th = f * WL / D
        c = m.coupling(th, WL, D)
        if abs(np.imag(c)) > 1e-12:
            raise AssertionError(f"耦合系数出现虚部 {np.imag(c):.2e} —— 应为纯实数")
        if not np.isclose(float(np.real(c)), m.coupling_smallangle(th, WL, D), rtol=2e-4):
            raise AssertionError(f"θ={f}λ/D: 精确 {float(np.real(c)):.6f} vs 小角 "
                                 f"{m.coupling_smallangle(th, WL, D):.6f}")


def test_coupling_fast_matches_exact_integral():
    """coupling_fast 的查表插值必须与精确重叠积分一致(MC 扫描全靠它)。"""
    m = BeamPointingModel(ngrid=96)
    thetas = np.linspace(0.0, 0.5, 37) * WL / D
    exact = np.array([float(np.real(m.coupling(t, WL, D))) for t in thetas])
    fast = m.coupling_fast(thetas, WL, D)
    dev = np.abs(fast - exact).max()
    if dev > 1e-6:
        raise AssertionError(f"查表与精确积分最大偏差 {dev:.2e} > 1e-6")


def test_beam_common_and_differential_split():
    """B6 (P6):纯共模抖动 var(δc)=0、|c̄|²<1;纯差模抖动反之。"""
    m = BeamPointingModel(ngrid=96)
    rng = np.random.default_rng(7)
    sig = 0.05 * WL / D
    c_com = m.draw(sig, WL, D, rng, mode="common")
    if c_com.std() > 1e-12:
        raise AssertionError(f"共模抖动的差模分量应为零,实测 std={c_com.std():.2e}")
    if not c_com.mean() < 1.0:
        raise AssertionError("共模抖动应压低 |c̄|(扣信号型)")
    c_dif = np.array([m.draw(sig, WL, D, rng, mode="differential").std()
                      for _ in range(64)])
    if c_dif.mean() <= 0.0:
        raise AssertionError("差模抖动的差模分量应为正(加噪声型)")


def test_beam_diff_amplitude_is_quadratic_in_sigma():
    """B7:σ_A ∝ σ_θ² ⇒ 泄露 ∝ σ_θ⁴。用闭式与 MC 各测一次斜率。"""
    m = BeamPointingModel(ngrid=96)
    sigs = np.array([0.02, 0.04, 0.08, 0.16]) * WL / D
    closed = m.diff_amplitude_rms(sigs, WL, D)
    p_closed = np.polyfit(np.log(sigs), np.log(closed), 1)[0]
    if not np.isclose(p_closed, 2.0, atol=1e-6):
        raise AssertionError(f"闭式 σ_A 的幂次为 {p_closed:.4f},应为 2")
    rng = np.random.default_rng(11)
    mc = [np.sqrt(np.mean([m.draw(s, WL, D, rng).var() for _ in range(300)]))
          for s in sigs]
    p_mc = np.polyfit(np.log(sigs), np.log(mc), 1)[0]
    if not np.isclose(p_mc, 2.0, atol=0.12):
        raise AssertionError(f"MC σ_A 的幂次为 {p_mc:.4f},应为 2(±0.12)")


def test_beam_tolerance_roundtrip():
    """B8:tolerance_from_amp_tol 与 diff_amplitude_rms 互为逆运算。"""
    m = BeamPointingModel(ngrid=96)
    for amp_tol in [2e-3, 1e-2]:
        sig = m.tolerance_from_amp_tol(amp_tol, WL, D)
        back = m.diff_amplitude_rms(sig, WL, D)
        if not np.isclose(back, amp_tol, rtol=1e-10):
            raise AssertionError(f"往返不闭合: {amp_tol:.3e} -> {sig:.3e} -> {back:.3e}")


def test_boresight_tolerance_from_piston_tol():
    """B2 的推论:α₀,tol = σ_δ,tol/(√2·L);代入论文 1.28 nm 应得亚 mas 量级。"""
    tol_rad = boresight_tolerance_from_piston_tol(1.28e-9, L)
    tol_mas = tol_rad * RAD_TO_MAS
    if not np.isclose(tol_rad, 1.28e-9 / (np.sqrt(2.0) * L), rtol=1e-12):
        raise AssertionError("闭式换算与定义不符")
    if not 0.005 < tol_mas < 0.5:
        raise AssertionError(f"量级异常: {tol_mas:.4f} mas")


def test_harmonic_content_normalisation():
    """harmonic_content:纯 3ω 正弦的交流功率应全部落在第 3 次。"""
    phi = np.linspace(0.0, 2 * np.pi, 720, endpoint=False)
    y = 5.0 + 2.0 * np.sin(3 * phi + 0.4)
    h = harmonic_content(y, n_harm=6)
    if not np.isclose(h["amp"][0], 5.0, rtol=1e-12):
        raise AssertionError(f"DC 应为 5,实测 {h['amp'][0]:.6f}")
    if not np.isclose(h["amp"][3], 2.0, rtol=1e-12):
        raise AssertionError(f"3ω 幅度应为 2,实测 {h['amp'][3]:.6f}")
    if not np.isclose(h["frac"][3], 1.0, rtol=1e-12):
        raise AssertionError(f"3ω 份额应为 1,实测 {h['frac'][3]:.6f}")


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
