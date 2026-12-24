# Rapid branch switching amplifies preparation dependence in two-state collapse
H. Hamam, 2026. MIT license for code.

[Zenodo archive for v1.0.1](https://doi.org/10.5281/zenodo.25609567) · [GitHub release](https://github.com/hamamh66/qubit-branch-switching/releases/tag/v1.0.1)

Python programs that reproduce every table and figure of the article. All results are computed or simulated; no experimental data are used.

## Run
    pip install -r requirements.txt
    python study.py      # tables in results/ (about 10 minutes on two cores)
    python check.py      # independent check of the mean number of branch changes
    python figures.py    # figures in ../Figures (set FIGURES to change the folder)

`Preparation_Dependence_Branch_Switching.ipynb` contains the same programs and runs them in order, locally or in Colab.

## Files
| File | Content |
|---|---|
| `model.py` | closed forms, zero-delay backward solver, two-radius diameter, limit diffusion, general switching rates, event-driven sampler with delay |
| `study.py` | parameter scans |
| `check.py` | separate simulation of the total number of branch changes |
| `figures.py` | figures and graphical abstract |

## Tables in `results/`
| File | Content |
|---|---|
| `fixed_optimum.csv` | optimal pair for a branch that is never refreshed |
| `fixed_time.csv` | one fixed pair at one time, sampled and deterministic |
| `peaks.csv` | largest diameter, its time, radius and balanced coherence for each refresh rate |
| `diameter_map.csv` | diameter against time and refresh rate |
| `late_time.csv` | decay exponent and relative diameter at long times |
| `collapse.csv` | sampled curves against rescaled time, with and without delay |
| `noise_exponent.csv` | diffusions with g = [p(1-p)]^nu |
| `state_clock.csv` | switching with matched state-dependent rates, two resolutions |
| `validation.csv` | mean number of branch changes against the exact value |

Times are dimensionless (tau = 2 kappa t). Columns named `se` are one standard error.

## Release 1.0.1
H. Hamam • 24 December 2026 • MIT
https://github.com/hamamh66/qubit-branch-switching


The complete ZIP includes the results directory. For a GitHub checkout run python restore_tables.py first. It copies missing CSV files from qubit-branch-switching-1.0.1.zip without overwriting local results. Use version 1.0.1 for citation. The reserved DOI in the earlier 1.0.0 archive was not registered. The new checks run with:

    python area.py
    python plot_area.py
    python verify.py

area.py needs only NumPy. It simulates actual switches by integrated hazard, independently of the reference propagator. It writes results/area.csv (rates, number per population, radius, exact and estimated ratios, delta-method error, standardized residual and inferred rate) and results/short_time.csv (fixed-branch curvature check). plot_area.py creates area.pdf. verify.py uses NumPy and SciPy to replay the peak-time values in results/peaks.csv and compare the diffusion profile with an independent series. Its results/replay.csv records the residuals. The replay checks values at the archived times, not global optimality. The notebook can run the new independent area study without executing the full parameter scan. The full event study uses Numba for speed. Running the scripts replaces identically named outputs.
