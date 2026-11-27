ip install -r requirements.txt
python demand_forecasting_analysis.py --data dataset_clean.csv --out results
```
In Jupyter/Colab the script can also be run cell by cell (`# %%` markers). Runtime is about 10 minutes on one CPU core.
Threads are fixed to 1 and all random seeds to 42 (`SEED`) so results are deterministic for a given software version.
The versions used are written to `results/environment.txt` (pin them in `requirements.txt` for exact reproduction).

## What the script does
| Step | Content |
|---|---|
| 2 | Data validation (missing, duplicates, calendar gaps, outliers are reported, never removed) |
| 3 | Figures 1-2 |
| 4 | Leakage-safe features for direct forecasting at h = 1, 7, 14, 30 days (all sales features use data up to the origin t; calendar of the target day is known in advance) |
| 5-6 | Models (Naive, Seasonal Naive-7/-364, Holt-Winters, Ridge, Random Forest, HistGradientBoosting) and the walk-forward engine (expanding window, refit every 30 days, training rows restricted to target date <= block start - h) |
| 7 | Hyper-parameter tuning on the 2016 validation year only (one fit on data up to 2015, no walk-forward) |
| 8-9 | Main 2017 test experiment, Diebold-Mariano tests, Figures 3-4 |
| 10 | Permutation importance (one model per horizon fitted on data before 2017; single-feature shuffles summed within groups), Figure 5 |
| 11 | Robustness: test year 2016 vs 2017 (default untuned settings), feature-set ablation, Random Forest sensitivity |
| 12 | `summary.json`, `environment.txt` |
| 13 | **Paper vs reproduced** check of every number quoted in the paper -> `paper_vs_reproduced.csv` |

## Settings worth knowing
- Tuned (selected on 2016): Ridge alpha = 100; Random Forest depth 8, min leaf 5; boosting depth 2, learning rate 0.03.
  These lie at the edge of the small grids (see the paper, limitation viii).
- Default (untuned) settings used in the robustness runs of Table III: Ridge alpha = 10; Random Forest 300 trees,
  depth 8, min leaf 3; boosting 300 iterations, depth 3, learning rate 0.05, min leaf 10.
- `HAS_XGB = False` on purpose: the boosting model is scikit-learn's `HistGradientBoostingRegressor`, as in the paper.
- Effective training sample: the year-ago features need about a year of history, so rows with incomplete features are
  dropped (the script prints the first usable forecast origin per horizon).

## Outputs (in `--out`)
`table_main_all_horizons.csv`, `predictions_h{1,7,14,30}.csv`, `dm_tests.csv`, `validation_tuning_log.csv`,
`permutation_importance*.csv`, `robustness_*.csv`, `summary.json`, `environment.txt`, `paper_vs_reproduced.csv`, `fig1`-`fig5` (PNG).
