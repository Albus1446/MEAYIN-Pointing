"""test_modal_budget.py —— 模式叠加引擎的回归与精确性检验。

运行：cd code_main/other_code && python -m pytest -q tests/test_modal_budget.py
（或直接 python tests/test_modal_budget.py）

检验内容
  T1 响应表结构：g_C 只有 p_β；H_S 在模式基下对角；H_C 只有 (p_α,a_tw)、(p_tw,a_α)、(p_β,a_com)
  T2 与既有结果回归：piston 1.1865 nm、振幅 0.1816 %、视线偏置 23.87 µas（zodi 判据，4.10 µm），
     波束抖动 6.40 mas（源映射用精确耦合积分，引擎用 1−κt²，容差 2 %）
  T3 二阶矩闭式 vs 精确恒星盘响应（随机 piston + 振幅的 MC）：E[ΔS]、Var[C] 相对误差 < 3 %
  T4 确定性叠加（天球固定视线偏置 + 静态振幅 twist）：逐步斩波均值 vs 精确响应，相对误差 < 1 %
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
for p in (HERE.parent, HERE.parent / "analysis", HERE.parent / "gradio_visualization"):
    sys.path.insert(0, str(p))

import coupling_common as cc  # noqa: E402
from nulling_ext import coupling as cp  # noqa: E402
from nulling_ext import modal_budget as mb  # noqa: E402

_B = cc.load_budget("G2V")
_RT = mb.ResponseTable.from_budget(_B, L=cc.L, q=cc.Q, n_t=cc.N_PHI)


def test_table_structure():
    i = 0
    g, Hs, Hc = _RT.gC[i], _RT.HS[i], _RT.HC[i]
    scale = _RT.S0[i] / 2
    assert abs(g[2] / scale - 1.9377) < 1e-3
    assert np.abs(np.delete(g, 2)).max() < 1e-6 * abs(g[2])
    off = Hs - np.diag(np.diag(Hs))
    assert np.abs(off).max() < 1e-6 * np.abs(Hs).max()
    keep = {(1, 7), (7, 1), (3, 5), (5, 3), (2, 4), (4, 2)}
    for j in range(8):
        for k in range(8):
            if (j, k) not in keep:
                assert abs(Hc[j, k]) < 1e-6 * np.abs(Hc).max(), (j, k, Hc[j, k])


def test_regression_tolerances():
    B = mb.Budget(_RT)
    tp, _ = B.solve_scale(lambda x: mb.PistonIID(x * 1e-9), "r_leak", lo=1e-3, hi=1e3)
    ta, _ = B.solve_scale(lambda x: mb.AmplitudeIID(x * 1e-2), "r_leak", lo=1e-4, hi=1e2)
    tl, _ = B.solve_scale(lambda x: mb.LOSOffset(alpha0=x * mb.MAS * 1e-3), "r_leak", lo=1e-2, hi=1e4)
    tj, _ = B.solve_scale(lambda x: mb.BeamJitter(sigma=x * mb.MAS), "r_leak", lo=0.1, hi=100)
    assert abs(tp / 1.1865 - 1) < 2e-3, tp
    assert abs(ta / 0.1816 - 1) < 2e-3, ta
    assert abs(tl / 23.870 - 1) < 2e-3, tl
    assert abs(tj / 6.401 - 1) < 0.02, tj


def _exact_disk(e, i):
    s3, s4, c = cp.disk_response(e, _B["H3"][i], _B["H4"][i])
    return s3 + s4, c


def test_second_moment_vs_exact_mc():
    i, wl = 0, _RT.wl[0]
    sp, sa = 1.0e-9, 1.5e-3
    rng = np.random.default_rng(3)
    n = 40000
    d = rng.normal(0, sp, (n, 4)); a = 1 + rng.normal(0, sa, (n, 4))
    a = a / a.mean(axis=1, keepdims=True) * (1 + 0 * a)          # 剔除振幅共模（与引擎口径一致）
    S, C = _exact_disk(a * np.exp(2j * np.pi * d / wl), i)
    S0, _ = _exact_disk(np.ones(4, complex), i)
    B = mb.Budget(_RT, [mb.PistonIID(sp), mb.AmplitudeIID(np.array([0, sa, sa, sa]))])
    r = B.evaluate()
    assert abs(r["dS"][i, 0] / (S.mean() - S0) - 1) < 0.03, (r["dS"][i, 0], S.mean() - S0)
    assert abs(r["vC"][i, 0] / C.var() - 1) < 0.03, (r["vC"][i, 0], C.var())


def test_deterministic_superposition_vs_exact():
    i, wl = 0, _RT.wl[0]
    delta, pa, a_tw = 5e-3 * mb.MAS, 0.4, 1e-3                       # 5 µas 天球固定 + 0.1 % twist
    src = [mb.LOSOffset(delta=delta, pa=pa, frame="sky"), mb.StaticModes(amp=np.array([0, 0, 0, a_tw]))]
    r = mb.Budget(_RT, src).evaluate()
    psi = np.linspace(0, 2 * np.pi, cc.N_PHI, endpoint=False) + pa
    xk, yk = cp.collector_xy(cc.L, cc.Q)
    dk = np.outer(delta * np.cos(psi), xk) + np.outer(delta * np.sin(psi), yk)
    amps = 1 + a_tw * cp.MODES[3]
    _, C = _exact_disk(amps * np.exp(2j * np.pi * dk / wl), i)
    err = np.abs(r["mC"][i] - C).max() / np.abs(C).max()
    assert err < 0.01, err


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print(f"{name}: ok")
