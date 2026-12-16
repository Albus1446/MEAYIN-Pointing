# MEAYIN Pointing

Simulation code and numerical results for *Modal analysis of pointing errors in X-array nulling interferometers*.

The analysis compares a joint phase and amplitude model with direct propagation through a four-collector X-array. It evaluates stellar leakage, chop variance, coherent residuals, throughput loss and planet localization. The reference calculation gives two different per-axis line-of-sight (LOS) jitter limits. The leakage criterion permits 23.87 µas and the chop-variance criterion permits 0.818 µas.

[View the reproduced numerical results](RESULTS.md) · [Inspect the simulations](code_main/other_code/analysis)

## Setup

Use Python 3.12. Run the following from the repository root on macOS or Linux.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Recompute the results from scratch

```sh
python reproduce.py
```

Each run starts in a new directory under `reproduced/` containing only the source and configuration files. The runner rebuilds the stellar response and noise budget, runs the direct-propagation and localization experiments, sweeps the wavelength and baseline, draws the figures and runs the tests on the newly computed data. Allow several minutes for a full run. Diagnostic plots may issue font warnings on systems without Chinese fonts.

The run directory contains `output/`, `figures/` and a generated `RESULTS.md`. A failed simulation, test or numerical comparison stops the command. The six CSV files are compared with the archived values using a relative tolerance of 1e-5 and an absolute tolerance of 1e-8. The NPZ budget arrays use 1e-9 and 1e-14, respectively. These are numerical regression tolerances. Figure appearance and file metadata are platform dependent.

To recheck a previous run, pass its directory to `python reproduce.py --check RUN_DIRECTORY`.

## Redraw from the archived data

```sh
python -m pytest -q code_main/other_code/tests
python paper/jatis_submission/figscripts/make_en.py --all figures
```

The last command writes the eight English figures and a separate copy of panel 6(a) to `figures/`. It reads the archived validation ensemble and baseline sweep, recomputes the wavelength-dependent tolerances and generates the optical maps. It runs without a display or a separate LIFEsim installation. Fonts can change the appearance of the figures across platforms.

To regenerate only the modal heat map and the direct-propagation comparison, run

```sh
python code_main/other_code/analysis/pointing_modal_proof.py --figures-only figures
```

## Reference observation

The reference star is a G2V star at 5 pc. Four 4 m collectors form a rectangle with a 14.5 m nulling baseline and an 87 m imaging baseline. One 10 h rotation contains 360 integrations in 31 spectral channels from 4.10 to 18.22 µm.

The [observation parameters](code_main/other_code/analysis/coupling_common.py) and [target model](code_main/other_code/gradio_visualization/tolerance_core.py) define the reference calculation. The planet lies at 100 mas. The template projection uses a position angle of 45° and the localization experiment uses 0°. The YAML file in `code_main/nulling_main_indep` is a separate demonstration of the optical kernel. The TOML file in `code_main/other_code/config` gives an example with tracking enabled.

## Code and numerical results

| Result | Model or input |
| --- | --- |
| Array geometry and optical response, Figs. 1–3 and 8 | [Configuration](paper/jatis_submission/figscripts/fig_configuration.py), [stellar response](code_main/other_code/analysis/paper_figs.py), [mode maps](code_main/other_code/analysis/paper_fig_modes.py) |
| Modal projection, Fig. 4 and Table 1 | [Disturbance definitions](code_main/other_code/analysis/pointing_modal_proof.py), [joint modal model](code_main/other_code/nulling_ext/modal_budget.py) |
| Direct propagation, Fig. 5 and Table 2 | [600 configuration–wavelength pairs](output/modal_budget/pointing_modal_proof.csv), [combined disturbances](output/modal_budget/modal_validation_combos.csv), [amplitude scans](output/modal_budget/modal_validation.csv) |
| Pointing limits, Fig. 6 and Table 3 | [Wavelength sweep](output/modal_budget/pointing_modal_tolerance_by_wl.csv) |
| Baseline dependence, Fig. 7 | [Eight baselines](output/modal_budget/baseline_sweep/pointing_tol_vs_baseline.csv) |
| Localization, Table 4 | [First three cases of the simulation](output/modal_budget/modal_localization_check.csv) |

The [reference budget](output/coupling/budget_G2V.npz) contains wavelength bins in metres, photon counts per integration, read variance and the complex stellar response matrices for dark outputs 3 and 4. The code rebuilds the budget when the cache is absent.

In Fig. 4 each row is divided by its largest entry across all eight phase and amplitude modes. The row labels have the following meanings.

| Label | Input | Statistic |
| --- | --- | --- |
| LOS-x, LOS-y | Array-fixed offset of 1 µas along the short or long baseline | Magnitude |
| LOS-sky | Sky-fixed offset of 1 µas | Peak magnitude over a rotation |
| LOS-jit | Isotropic jitter of 1 µas per axis | Standard deviation |
| Tilt-0 | Static beam tilt of 1 mas in arm 0 | Magnitude |
| BJ-mean, BJ-sd | Beam jitter of 1 mas per axis without a lever arm | Magnitude of the mean, standard deviation |
| BJ-1L, BJ-4L | Same jitter with a 1 cm lever arm on arm 0 or on all four arms | Standard deviation |

The validation CSV uses `engine` for the modal prediction and `exact` for direct propagation. The two wavelengths for each of 300 configurations are 4.10 and 10.09 µm. The analysis retains 398 leakage, 421 variance and 400 bias comparisons after applying the selection criteria in `valid_mask`. In the wavelength sweep, LOS limits are in µas, beam-jitter limits are in mas and `inf` indicates that the scan found no finite bound.

## Run individual simulations

The commands below regenerate numerical outputs and may overwrite the corresponding archived CSV files. Run them in a fresh clone to keep your reference results unchanged. The direct-propagation and localization calculations take longer than the figure-only workflow. Some diagnostic plots use Chinese labels.

```sh
python code_main/other_code/analysis/modal_validation.py
python code_main/other_code/analysis/pointing_modal_proof.py
python code_main/other_code/analysis/pointing_modal_chain.py
python code_main/other_code/analysis/pointing_baseline_sweep.py
python code_main/other_code/analysis/modal_localization_check.py
python paper/jatis_submission/figscripts/make_en.py --all figures
```

The simulation scripts set their random seeds in the source. Numerical results can vary slightly with the numerical libraries and platform. The reference checks in [test_reference_data.py](code_main/other_code/tests/test_reference_data.py) document the expected precision.
