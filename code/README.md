# Replication code

Code for *Star Tracker Attitude Determination at High Angular Rates and Low Photon Flux*
(M. Mobius and M. Peck, AIAA SciTech Forum 2027).

This folder reproduces every number, table, and figure in the paper from scratch.
The simulation is synthetic, so no external data is needed.

## Requirements

- Python 3.10 or newer (results were produced with Python 3.14.6 on Windows 11)
- The packages in `requirements.txt`: `numpy`, `scipy`, `matplotlib`, and `opencv-python-headless`

```bash
python -m pip install -r requirements.txt
```

## Folder layout

The scripts write to two sibling folders of `code/`, which are created automatically:

```
<paper folder>/
├── code/                  this folder
├── results/               raw CSVs, text summaries, and LaTeX tables
└── manuscript/figures/    figure PDFs
```

## Reproducing everything

```bash
cd code
python sim_run_all.py
```

This runs every experiment in sequence and takes about 7 minutes on a laptop CPU
(AMD Ryzen AI 7 PRO 350). Scripts can also be run one at a time, in the order below.

| Script | What it does | Outputs |
|---|---|---|
| `sim_core.py` | Shared library: camera model, streak rendering, pixel dropout, both estimators, error metrics. Not run directly. | — |
| `sim_streak_visualization.py` | Example sensor images | `fig_streak_panel.pdf` |
| `sim_arc_check.py` | Straight-line approximation error, centroid streak shortening, centroid accuracy at full brightness | `results/arc_check.txt` |
| `sim_convergence_diagnostic.py` | Single-trial convergence trace | `results/convergence_summary.txt` |
| `sim_brightness_sweep.py` | Main Monte Carlo experiment: 6 brightness levels × 50 trials | `results/brightness_sweep_raw.csv`, `brightness_summary.txt`, `paper_table.tex`, `paper_table_extra.tex` |
| `sim_angular_velocity_sweep.py` | Angular-rate sweep at B = 0.10: 6 rates × 30 trials | `results/omega_sweep_raw.csv`, `omega_summary.txt` |
| `sim_prior_sweep.py` | Prior-accuracy sweep at B = 0.10: 3 error levels × 50 trials | `results/prior_sweep_raw.csv`, `prior_sweep_summary.txt`, `paper_table_prior.tex` |
| `make_final_figures.py` | Publication figures, re-plotted from the CSVs above | `manuscript/figures/*_final.pdf` |

The sweep scripts also write draft versions of the plots (e.g. `fig_rot_mse_vs_brightness.pdf`).
The paper uses only the `*_final.pdf` versions.

## Where each paper item comes from

| Paper item | Source |
|---|---|
| Table 1 | `results/paper_table.tex` (also `brightness_summary.txt`) |
| Table 2 | `results/paper_table_extra.tex` |
| Table 3 | `results/paper_table_prior.tex` (also `prior_sweep_summary.txt`) |
| Fig. 1 | `fig_streak_panel_final.pdf` |
| Fig. 2 and its example-trial numbers | `fig_convergence_combined_final.pdf`, `results/convergence_summary.txt` |
| Figs. 3–4 | `fig_rot_mse_vs_brightness_final.pdf`, `fig_omg_mse_vs_brightness_final.pdf` |
| Fig. 5 and Sec. VII.C numbers | `fig_mse_vs_omega_final.pdf`, `results/omega_summary.txt` |
| Arc deviation (0.14 / 0.95 px), 35% streak shortening, centroid check at 0.20 rad/s | `results/arc_check.txt` |
| Failure counts, "worse than prior" counts, outliers, convergence flags | `results/brightness_sweep_raw.csv` and `brightness_summary.txt` |

## Determinism

All randomness uses fixed seeds (catalog and trials 2005, pixel dropout 42, prior errors 2026),
so accuracy results reproduce exactly with the package versions in `requirements.txt`.
Computation times are wall-clock measurements and vary between machines and runs
(up to about a factor of 2 on the same laptop); the ratio between the two methods is stable.
