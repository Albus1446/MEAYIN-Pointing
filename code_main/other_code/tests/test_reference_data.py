"""Check the archived validation sample, tolerances and localization results."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "output" / "modal_budget"
sys.path.insert(0, str(ROOT / "code_main" / "other_code" / "analysis"))

from pointing_modal_proof import valid_mask


def test_validation_ensemble():
    frame = pd.read_csv(DATA / "pointing_modal_proof.csv")
    assert len(frame) == 600
    wavelengths = frame.groupby("scen")["wl_um"].nunique()
    assert len(wavelengths) == 300 and (wavelengths == 2).all()
    records = frame.to_dict("records")
    for key, count, p95 in (("leak", 398, 1.27), ("var", 421, 2.36), ("bias", 400, 2.83)):
        sample = frame.loc[valid_mask(records, key)]
        assert len(sample) == count
        error = 100 * abs(sample[f"{key}_engine"] / sample[f"{key}_exact"] - 1)
        np.testing.assert_allclose(np.percentile(error, 95), p95, atol=0.005)


def test_los_tolerances():
    sweep = pd.read_csv(DATA / "pointing_modal_tolerance_by_wl.csv")
    assert len(sweep) == 31
    axes = ["los_jit_leak", "los_jit_var", "los_sky_leak", "los_sky_bias"]
    limits = sweep[axes].min().to_numpy()
    np.testing.assert_allclose(limits, [23.87, 0.818, 33.76, 1.157], rtol=5e-4)
    np.testing.assert_allclose(limits[2:], np.sqrt(2) * limits[:2], rtol=1e-5)
    baseline = pd.read_csv(DATA / "baseline_sweep" / "pointing_tol_vs_baseline.csv")
    assert baseline.b_m.nunique() == 8
    reference = baseline[baseline.b_m == 14.5].set_index("key")
    np.testing.assert_allclose(reference.loc[axes, "tol"], limits, rtol=1e-5)


def test_planet_localization():
    data = pd.read_csv(DATA / "modal_localization_check.csv").iloc[:3]
    assert (data.n == 200).all() and (data.n_edge == 0).all()
    np.testing.assert_allclose(data.rms_mas, [0.657, 1.039, 0.678], atol=5e-4)
