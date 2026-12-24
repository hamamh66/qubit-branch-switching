# Rapid branch switching amplifies preparation dependence in two-state collapse
H. Hamam, 2026. MIT license.

[Zenodo archive for version 1.1.0](https://doi.org/10.5281/zenodo.25611609) · H. Hamam (2026)


Python programs that reproduce every table and figure of the article. All results are computed or simulated; no experimental data are used.

## Run
For a GitHub or Zenodo checkout run `python restore_tables.py` first. It extracts missing CSV files from `qubit-branch-switching-1.1.0.zip` without overwriting local results. The standalone ZIP already includes results. Use Preparation_Dependence_Branch_Switching.ipynb for the extended study. Older versioned files in the repository are historical.

    pip install -r requirements.txt
    python study.py           # parameter scans (about 10 minutes on two cores)
    python area.py            # integrated ratio at zero delay, independent sampler
    python delay_profile.py   # integrated ratio against radius, with delay (about 20 minutes)
    python check.py           # independent check of the mean number of branch changes
    python verify.py          # recomputes the peak values from time zero
    python figures.py         # figures in ../Figures (set FIGURES to change the folder)
    python plot_profile.py    # integrated-coherence figure

`Preparation_Dependence_Branch_Switching.ipynb` contains the same programs and runs them in order, locally or in Colab. The CSV files in `results/` are the values used in the article; running a program replaces its own tables.

## Tables in `results/`
| File | Content |
|---|---|
| `fixed_optimum.csv` | optimal pair for a branch that is never refreshed |
| `fixed_time.csv` | one fixed pair at one time, sampled and deterministic |
| `peaks.csv` | largest diameter, its time, radius and balanced coherence for each refresh rate |
| `replay.csv` | peak values recomputed from time zero |
| `diameter_map.csv` | diameter against time and refresh rate |
| `late_time.csv` | decay exponent and relative diameter at long times |
| `collapse.csv` | sampled curves against rescaled time, with and without delay |
| `noise_exponent.csv` | diffusions with g = [p(1-p)]^nu |
| `state_clock.csv` | switching with matched state-dependent rates, two resolutions |
| `area.csv` | integrated ratio at r = 0.36 and inferred rate |
| `delay_profile.csv` | integrated ratio at six radii, with and without delay |
| `short_time.csv` | short-time curvature of a frozen branch |
| `validation.csv` | mean number of branch changes against the exact value |

Times are dimensionless (tau = 2 kappa t). Columns named `se` are one standard error.

## Extended delay analysis (v1.1.0)

Run `python summarize_delay.py` from this directory to check the endpoint tilts, first-order uncertainty bounds and apparent rates directly from the archived table. No simulation is needed for this step. Six radii share a reference within each setting. The zero-delay residual sum is descriptive and is not calibrated as an independent chi-square statistic.

Repository: https://github.com/hamamh66/qubit-branch-switching/releases/tag/v1.1.0
