# Reproduced numerical results

Run `python reproduce.py` to recalculate these values from the optical model. The reference observation uses a G2V star at 5 pc, a 14.5 m nulling baseline and a 10 h rotation.

## Angular tolerances

| Disturbance | Criterion | Limit |
| --- | --- | ---: |
| LOS jitter | Leakage | 23.87 µas |
| LOS jitter | Chop variance | 0.81813 µas |
| Sky-fixed offset | Leakage | 33.758 µas |
| Sky-fixed offset | RMS bias | 1.157 µas |
| Sky-fixed offset | Planet template | 3.5054 µas |
| Beam jitter, no lever arm | Leakage | 6.4121 mas |
| Beam jitter, 1 cm lever arm | Leakage | 6.3008 mas |
| Beam jitter, 1 cm lever arm | Chop variance | 4.8129 mas |
| Beam jitter, 5 cm lever arm | Leakage | 4.3286 mas |
| Beam jitter, 5 cm lever arm | Chop variance | 1.4349 mas |
| Beam jitter, all lever lengths | 1% throughput loss | 10.688 mas |

The leakage criterion permits 29.2 times as much per-axis LOS jitter as the chop-variance criterion. The fitted power-law exponents for the eight baselines from 8 to 36 m are -0.70 and -1.88, respectively.

## Combined disturbances at 4.10 µm

| Case | Individual-source sum | Joint modal model | Direct propagation |
| --- | ---: | ---: | ---: |
| Same sign, leakage | 0.31537 | 0.56703 | 0.56703 |
| Opposite signs, leakage | 0.31537 | 0.063718 | 0.063718 |
| Beam jitter and piston, variance | 3.2303 | 3.7548 | 3.7409 |

## Direct propagation across 300 configurations and two wavelengths

Errors are absolute relative differences from direct propagation after applying the selection criteria.

| Quantity | Retained pairs | 95th percentile | Maximum |
| --- | ---: | ---: | ---: |
| Leakage | 398 / 600 | 1.27% | 2.60% |
| Chop variance | 421 / 600 | 2.36% | 5.64% |
| Coherent residual | 400 / 600 | 2.83% | 6.02% |

## Broadband planet localization

| Pointing | Realizations | Position RMS |
| --- | ---: | ---: |
| Ideal | 200 | 0.657 mas |
| Leakage limit | 200 | 1.039 mas |
| Chop-variance limit | 200 | 0.678 mas |
