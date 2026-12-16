"""Recompute the reference experiment in an isolated directory and check the results."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
ANALYSIS = Path("code_main/other_code/analysis")
DRIVER = Path("paper/jatis_submission/figscripts/make_en.py")
TABLES = Path("output/modal_budget")
BUDGET = Path("output/coupling/budget_G2V.npz")
SCRIPTS = (
    "modal_validation.py",
    "pointing_modal_proof.py",
    "pointing_modal_chain.py",
    "pointing_baseline_sweep.py",
    "modal_localization_check.py",
)
FIGURES = (
    "configuration", "beta_mode", "piston_modes", "pointing_modes",
    "pointing_validation", "modal_chain", "modal_chain_a", "baseline_sweep",
    "mode_response_maps",
)


def simulate() -> Path:
    """Copy only the sources. The simulator must generate all input caches itself."""
    parent = ROOT / "reproduced"
    parent.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix="run-", dir=parent))
    print(f"Run directory: {dest}", flush=True)
    for part in (Path("code_main"), DRIVER.parent):
        for src in (ROOT / part).rglob("*"):
            if src.is_file() and src.suffix in {".py", ".toml", ".yml"}:
                target = dest / src.relative_to(ROOT)
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(src, target)

    env = os.environ.copy()
    for key in ("PYTHONPATH", "NULLING_SRC"):
        env.pop(key, None)
    env.update(MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1")

    def run(*args):
        print("Running", *args, flush=True)
        subprocess.run([sys.executable, "-B", "-u", *args], cwd=dest, env=env, check=True)

    for script in SCRIPTS:
        run(ANALYSIS / script)
    run(DRIVER, "--all", "figures")
    for name in FIGURES:
        path = dest / "figures" / f"fig_{name}.png"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty plot: {path}")
    run("-m", "pytest", "-q", "code_main/other_code/tests")
    return dest


def verify(dest: Path) -> None:
    """Compare numerical fields with the archived arrays and tables in source order."""
    if (dest / "output").resolve() == (ROOT / "output").resolve():
        raise ValueError("Select a separate run directory, not the reference archive.")
    with np.load(ROOT / BUDGET, allow_pickle=False) as ref, np.load(dest / BUDGET, allow_pickle=False) as new:
        if set(ref.files) != set(new.files):
            raise ValueError("Budget array names differ")
        for key in ref.files:
            np.testing.assert_allclose(new[key], ref[key], rtol=1e-9, atol=1e-14, err_msg=key)
    for name in ("modal_validation.csv", "modal_validation_combos.csv", "pointing_modal_proof.csv",
                 "pointing_modal_tolerance_by_wl.csv", "baseline_sweep/pointing_tol_vs_baseline.csv",
                 "modal_localization_check.csv"):
        new = pd.read_csv(dest / TABLES / name)
        ref = pd.read_csv(ROOT / TABLES / name)
        pd.testing.assert_frame_equal(new, ref, check_exact=False, rtol=1e-5, atol=1e-8, obj=name)


def report(dest: Path) -> str:
    sys.path.insert(0, str(ROOT / ANALYSIS))
    from pointing_modal_proof import valid_mask

    def read(name):
        return pd.read_csv(dest / TABLES / name)

    limits = read("pointing_modal_tolerance_by_wl.csv").min()
    sweep = read("baseline_sweep/pointing_tol_vs_baseline.csv").pivot(index="b_m", columns="key", values="tol")
    cases = read("modal_validation_combos.csv")
    pairs = read("pointing_modal_proof.csv")
    loc = read("modal_localization_check.csv")
    rows = [
        "# Reproduced numerical results",
        "",
        "Run `python reproduce.py` to recalculate these values from the optical model. "
        "The reference observation uses a G2V star at 5 pc, a 14.5 m nulling baseline and a 10 h rotation.",
        "",
        "## Angular tolerances",
        "",
        "| Disturbance | Criterion | Limit |",
        "| --- | --- | ---: |",
    ]
    for label, criterion, key, unit in [
        ("LOS jitter", "Leakage", "los_jit_leak", "µas"),
        ("LOS jitter", "Chop variance", "los_jit_var", "µas"),
        ("Sky-fixed offset", "Leakage", "los_sky_leak", "µas"),
        ("Sky-fixed offset", "RMS bias", "los_sky_bias", "µas"),
        ("Sky-fixed offset", "Planet template", "los_sky_mf", "µas"),
        ("Beam jitter, no lever arm", "Leakage", "bj_0_leak", "mas"),
        ("Beam jitter, 1 cm lever arm", "Leakage", "bj_1cm_leak", "mas"),
        ("Beam jitter, 1 cm lever arm", "Chop variance", "bj_1cm_var", "mas"),
        ("Beam jitter, 5 cm lever arm", "Leakage", "bj_5cm_leak", "mas"),
        ("Beam jitter, 5 cm lever arm", "Chop variance", "bj_5cm_var", "mas"),
        ("Beam jitter, all lever lengths", "1% throughput loss", "bj_thru", "mas"),
    ]:
        rows.append(f"| {label} | {criterion} | {limits[key]:.5g} {unit} |")
    slopes = [np.polyfit(np.log(sweep.index), np.log(sweep[k]), 1)[0] for k in ("los_jit_leak", "los_jit_var")]
    rows.extend([
        "",
        f"The leakage criterion permits {limits.los_jit_leak / limits.los_jit_var:.1f} times as much per-axis LOS jitter "
        "as the chop-variance criterion. The fitted power-law exponents for the eight baselines from 8 to 36 m "
        f"are {slopes[0]:.2f} and {slopes[1]:.2f}, respectively.",
        "",
        "## Combined disturbances at 4.10 µm",
        "",
        "| Case | Individual-source sum | Joint modal model | Direct propagation |",
        "| --- | ---: | ---: | ---: |",
    ])
    for idx, label in [(0, "Same sign, leakage"), (1, "Opposite signs, leakage"), (3, "Beam jitter and piston, variance")]:
        r = cases.iloc[idx]
        rows.append(f"| {label} | {r.naive_sum_of_parts:.5g} | {r.engine:.5g} | {r.exact:.5g} |")
    rows.extend([
        "",
        "## Direct propagation across 300 configurations and two wavelengths",
        "",
        "Errors are absolute relative differences from direct propagation after applying the selection criteria.",
        "",
        "| Quantity | Retained pairs | 95th percentile | Maximum |",
        "| --- | ---: | ---: | ---: |",
    ])
    records = pairs.to_dict("records")
    for key, label in (("leak", "Leakage"), ("var", "Chop variance"), ("bias", "Coherent residual")):
        selected = pairs.loc[valid_mask(records, key)]
        error = 100 * abs(selected[f"{key}_engine"] / selected[f"{key}_exact"] - 1)
        rows.append(f"| {label} | {len(selected)} / {len(pairs)} | {error.quantile(.95):.2f}% | {error.max():.2f}% |")
    rows.extend([
        "",
        "## Broadband planet localization",
        "",
        "| Pointing | Realizations | Position RMS |",
        "| --- | ---: | ---: |",
    ])
    for idx, label in enumerate(("Ideal", "Leakage limit", "Chop-variance limit")):
        r = loc.iloc[idx]
        rows.append(f"| {label} | {r.n} | {r.rms_mas:.3f} mas |")
    return "\n".join(rows) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", metavar="RUN", type=Path,
                        help="Check an existing run directory and print its report without rerunning the simulations.")
    args = parser.parse_args()
    directory = args.check.resolve() if args.check else simulate()
    verify(directory)
    result = report(directory)
    print(result, end="")
    if not args.check:
        (directory / "RESULTS.md").write_text(result, encoding="utf-8")
        print(f"Verified results and figures in {directory}")
