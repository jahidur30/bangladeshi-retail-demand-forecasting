# =====================================================================================================
# Daily demand forecasting for a Bangladeshi retailer (single product) - FULL REPRODUCTION SCRIPT
# Paper: "Daily Demand Forecasting for a Bangladeshi Retailer: A Leakage-Safe Walk-Forward Comparison of
#         Statistical and Machine Learning Models"
# Data : dataset_clean.csv  (columns: date, sales; 1,826 rows, 2013-01-01 .. 2017-12-31)
#
# RUN  : python demand_forecasting_analysis.py --data dataset_clean.csv --out results
#        (in Jupyter/Colab just run the cells; the file has "# %%" cell markers)
# TIME : about 10 minutes on one CPU core.
# LAST STEP (Step 13) prints a "paper vs reproduced" table and saves it to  <out>/paper_vs_reproduced.csv
# The software versions used are written to <out>/environment.txt (Step 12).
# =====================================================================================================
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # single thread -> deterministic, same as tested run
    os.environ.setdefault(_v, "1")
import time; _T0 = time.time()

# %% Step 1. Imports & settings
import argparse, json, warnings, platform
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy, sklearn
from scipy import stats
from scipy.optimize import minimize
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.inspection import permutation_importance
warnings.filterwarnings("ignore")
HAS_XGB = False   # DELIBERATELY OFF: the paper uses scikit-learn HistGradientBoosting. If XGBoost were used
                  # the boosting numbers would NOT match the paper.
if HAS_XGB:
    from xgboost import XGBRegressor

SEED = 42
HORIZONS = [1, 7, 14, 30]           # days ahead
TRAIN_END, VAL_YEAR, TEST_YEAR = "2015-12-31", 2016, 2017
REFIT_EVERY = 30                    # days (walk-forward refit interval)
plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "legend.fontsize": 6,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "font.family": "serif"})

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset_clean.csv"); ap.add_argument("--out", default="results")
args, _ = ap.parse_known_args()
os.makedirs(args.out, exist_ok=True)
OUT = args.out

# %% Step 2. Load, validate (missing, duplicates, gaps, types)
raw = pd.read_csv(args.data)
raw = raw[[c for c in raw.columns if c in ("date", "sales")]]
raw["date"] = pd.to_datetime(raw["date"])
y = raw.sort_values("date").set_index("date")["sales"].astype(float)
full = pd.date_range(y.index.min(), y.index.max(), freq="D")
q1, q3 = y.quantile([.25, .75]); iqr = q3 - q1
out_idx = y.index[(y < q1 - 1.5 * iqr) | (y > q3 + 1.5 * iqr)]
report = dict(n=len(y), start=str(y.index.min().date()), end=str(y.index.max().date()),
              missing_values=int(y.isna().sum()), duplicate_dates=int(y.index.duplicated().sum()),
              calendar_gaps=int(len(full.difference(y.index))), zeros=int((y == 0).sum()),
              negatives=int((y < 0).sum()), mean=round(y.mean(), 2), std=round(y.std(), 2), min=y.min(), max=y.max(),
              skew=round(stats.skew(y), 3), iqr_outliers=int(len(out_idx)),
              acf={k: round(y.autocorr(k), 3) for k in (1, 7, 14, 28, 364)},
              dow_mean={int(k): round(v, 2) for k, v in y.groupby(y.index.dayofweek).mean().items()},
              month_mean={int(k): round(v, 2) for k, v in y.groupby(y.index.month).mean().items()},
              year_mean={int(k): round(v, 2) for k, v in y.groupby(y.index.year).mean().items()},
              trend_slope_per_day=round(float(np.polyfit(np.arange(len(y)), y.values, 1)[0]), 5))
assert report["missing_values"] == 0 and report["duplicate_dates"] == 0 and report["calendar_gaps"] == 0
print(json.dumps(report, indent=1, default=str))
# Outliers are REPORTED, never removed (they are plausible demand spikes).

# %% Step 3. EDA figures
val_start, test_start = pd.Timestamp(f"{VAL_YEAR}-01-01"), pd.Timestamp(f"{TEST_YEAR}-01-01")
fig, ax = plt.subplots(figsize=(3.45, 1.9))
ax.plot(y.index, y.values, lw=.35, color="#9bb", label="Daily sales")
ax.plot(y.index, y.rolling(30, center=True).mean(), lw=1.1, color="#c33", label="30-day moving average")
ax.axvspan(y.index.min(), val_start, color="#4a7", alpha=.07); ax.axvspan(val_start, test_start, color="#fa0", alpha=.12)
ax.axvspan(test_start, y.index.max(), color="#47c", alpha=.10)
for x, t in [(pd.Timestamp("2014-07-01"), "Train"), (pd.Timestamp("2016-07-01"), "Val."), (pd.Timestamp("2017-07-01"), "Test")]:
    ax.text(x, 46, t, ha="center", fontsize=6)
ax.set_xlabel("Date"); ax.set_ylabel("Units sold per day"); ax.set_ylim(0, 52); ax.legend(loc="lower right", ncol=2)
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_trend.png", dpi=300); plt.close()

fig, ax = plt.subplots(1, 3, figsize=(3.45, 1.5))
dn = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
d = y.groupby(y.index.dayofweek).mean(); ax[0].bar(range(7), d.values, color="#47c"); ax[0].set_xticks(range(7)); ax[0].set_xticklabels([x[0] for x in dn])
ax[0].set_title("(a) Day of week"); ax[0].set_ylabel("Mean units/day")
m = y.groupby(y.index.month).mean(); ax[1].bar(m.index, m.values, color="#c63"); ax[1].set_xticks([1, 4, 7, 10]); ax[1].set_title("(b) Month")
ax[2].bar(range(1, 31), [y.autocorr(k) for k in range(1, 31)], color="#555"); ax[2].set_title("(c) ACF"); ax[2].set_xlabel("Lag (days)")
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_seasonality.png", dpi=300); plt.close()

# %% Step 4. Leakage-safe feature engineering (direct multi-horizon)
def build_features(y, h):
    """Row indexed by FORECAST ORIGIN t; target = y[t+h]. Only information up to t (plus the known calendar of t+h)."""
    X = pd.DataFrame(index=y.index)
    for L in range(7):                                     # last 7 days
        X[f"lag_{L}"] = y.shift(L)
    X["roll_mean_7"], X["roll_mean_28"] = y.rolling(7).mean(), y.rolling(28).mean()
    X["roll_std_7"], X["roll_std_28"] = y.rolling(7).std(), y.rolling(28).std()
    k = int(np.ceil(h / 7))
    X["same_weekday_last_week"] = y.shift(7 * k - h)       # y[t+h-7k]  (<= t)
    X["same_day_last_year"] = y.shift(364 - h)             # y[t+h-364]  (<= t since h<=364)
    # 7-day mean over days (t+h-364) .. (t+h-358): the 7-day window is centred on t+h-361, so its latest day is t+h-358 <= t
    # (valid for h <= 358). Described in the paper as "the 7-day mean over days 364 to 358 before the target".
    X["same_day_last_year_7d_mean"] = y.rolling(7, center=True).mean().shift(364 - h - 3)
    tgt = y.index + pd.Timedelta(days=h)
    for d in range(7): X[f"dow_{d}"] = (tgt.dayofweek == d).astype(int)       # calendar of target day: known in advance
    X["month_sin"], X["month_cos"] = np.sin(2 * np.pi * tgt.month / 12), np.cos(2 * np.pi * tgt.month / 12)
    X["doy_sin"], X["doy_cos"] = np.sin(2 * np.pi * tgt.dayofyear / 365.25), np.cos(2 * np.pi * tgt.dayofyear / 365.25)
    X["trend_idx"] = (tgt - y.index.min()).days
    X["target"] = y.shift(-h)
    X["target_date"] = tgt
    return X

FEATS_CAL = [f"dow_{d}" for d in range(7)] + ["month_sin", "month_cos", "doy_sin", "doy_cos", "trend_idx"]
FEATS_ALL = [c for c in build_features(y, 1).columns if c not in ("target", "target_date")]
FEATS_NOLAG = FEATS_CAL                                   # calendar-only ablation
FEATS_NOYOY = [c for c in FEATS_ALL if "last_year" not in c]
DATA = {h: build_features(y, h).dropna() for h in HORIZONS}
print("Rows per horizon:", {h: len(v) for h, v in DATA.items()})
# dropna() removes the first ~year of origins (year-ago features need history): this is the "effective training start"
# quoted in the paper (Section IV-A). Check the dates printed here against that sentence.
print("First usable forecast origin per horizon:", {h: str(v.index.min().date()) for h, v in DATA.items()})

# %% Step 5. Models
def make_rf(**kw):
    p = dict(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=SEED, n_jobs=1); p.update(kw)
    return RandomForestRegressor(**p)
GB_NAME = "XGBoost" if HAS_XGB else "GradientBoosting (HistGB)"
def make_gb(**kw):
    if HAS_XGB:
        p = dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                 random_state=SEED, n_jobs=1, verbosity=0); p.update(kw); return XGBRegressor(**p)
    p = dict(max_iter=300, max_depth=3, learning_rate=0.05, min_samples_leaf=10, random_state=SEED); p.update(kw)
    return HistGradientBoostingRegressor(**p)
def make_ridge(**kw): return make_pipeline(StandardScaler(), Ridge(alpha=kw.get("alpha", 10.0)))
# DEFAULT (untuned) settings used in the robustness runs: Ridge alpha=10; RF min_samples_leaf=3 (depth 8, 300 trees);
# boosting depth 3, learning rate 0.05, min_samples_leaf 10, 300 iterations.

# Holt-Winters additive (level + weekly seasonality), parameters by least squares on 1-step errors
def hw_filter(v, a, g, m=7):
    n = len(v); lvl = np.zeros(n); sea = np.zeros(n + m); l0 = v[:m].mean(); lvl_prev = l0
    sea[:m] = v[:m] - l0; err = []
    for t in range(m, n):
        f = lvl_prev + sea[t - m]; err.append(v[t] - f)
        lvl_prev = a * (v[t] - sea[t - m]) + (1 - a) * lvl_prev
        sea[t] = g * (v[t] - lvl_prev) + (1 - g) * sea[t - m]; lvl[t] = lvl_prev
    lvl[:m] = l0
    return lvl, sea[:n], np.array(err)
def hw_fit(v):
    r = minimize(lambda p: np.sum(hw_filter(v, p[0], p[1])[2] ** 2), [0.1, 0.1], bounds=[(0.01, 0.99)] * 2, method="L-BFGS-B")
    return r.x
def hw_predict_all(yv, params, h, m=7):
    lvl, sea, _ = hw_filter(yv, params[0], params[1], m)
    k = int(np.ceil(h / m)); idx = np.arange(len(yv))
    # forecast for y[t+h]: level_t + seasonal index of that weekday (latest estimate, sea[t+h-m*k])
    pred = np.full(len(yv), np.nan)
    ok = idx + h - m * k >= 0
    pred[ok] = lvl[ok] + sea[idx[ok] + h - m * k]
    return pd.Series(pred, index=y.index)

# metrics
def metrics(a, p):
    a, p = np.asarray(a, float), np.asarray(p, float); e = a - p
    return dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), MAPE=np.mean(np.abs(e / a)) * 100,
                SMAPE=np.mean(2 * np.abs(e) / (np.abs(a) + np.abs(p))) * 100, n=len(a))

def dm_test(a, p1, p2, h):
    """Diebold-Mariano (absolute-error loss). Variance: rectangular (unweighted) autocovariance sum up to lag h-1,
    with the Harvey-Leybourne-Newbold small-sample correction and a Student-t reference distribution."""
    d = np.abs(a - p1) - np.abs(a - p2); n = len(d); dbar = d.mean()
    lag = max(h - 1, 0); g0 = np.var(d, ddof=0); s = g0
    for k in range(1, lag + 1): s += 2 * np.mean((d[k:] - dbar) * (d[:-k] - dbar))
    stat = dbar / np.sqrt(max(s, 1e-12) / n) * np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return stat, 2 * (1 - stats.t.cdf(abs(stat), n - 1))

# %% Step 6. Walk-forward engine (chronological, expanding window, refit every REFIT_EVERY days)
def target_mask(df, start, end):
    return (df["target_date"] >= start) & (df["target_date"] <= end)

HW_CACHE = {}
def walk_forward(h, year, builders, feats_by_model, tuned=None):
    """Predict every day of `year` (target dates). A model used for a block of REFIT_EVERY target-days is trained ONLY on
    rows whose target date <= (block start - h): i.e. everything it learns from was observed before every origin in the block."""
    df = DATA[h]; start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    test = df[target_mask(df, start, end)].copy()
    res = pd.DataFrame({"actual": test["target"].values}, index=pd.DatetimeIndex(test["target_date"].values))
    # baselines
    res["Naive"] = test["lag_0"].values
    res["SeasonalNaive-7"] = test["same_weekday_last_week"].values
    res["SeasonalNaive-364"] = test["same_day_last_year"].values
    preds = {m: [] for m in list(builders)}; hw_pred = []
    blocks = ((res.index - start).days // REFIT_EVERY).values
    for b in np.unique(blocks):
        rows = test[blocks == b]; bstart = rows["target_date"].min()
        cutoff = bstart - pd.Timedelta(days=h)
        tr = df[df["target_date"] <= cutoff]
        for name, mk in builders.items():
            kw = (tuned or {}).get(name, {})
            mdl = mk(**kw).fit(tr[feats_by_model[name]], tr["target"])
            preds[name].extend(mdl.predict(rows[feats_by_model[name]]))
        yv = y[:cutoff].values                            # data observed by cutoff (<= every origin in block)
        if cutoff not in HW_CACHE: HW_CACHE[cutoff] = hw_fit(yv)   # parameters depend only on data up to cutoff (cached)
        full_hw = hw_predict_all(y.values, HW_CACHE[cutoff], h)    # filter uses actual y up to each origin only (causal)
        hw_pred.extend(full_hw.loc[pd.DatetimeIndex(rows["target_date"].values) - pd.Timedelta(days=h)].values)
    for m in preds: res[m] = preds[m]
    res["Holt-Winters(7)"] = hw_pred
    return res

BUILD = {"Ridge": make_ridge, "RandomForest": make_rf, GB_NAME: make_gb}
FM = {k: FEATS_ALL for k in BUILD}
ORDER = ["Naive", "SeasonalNaive-7", "SeasonalNaive-364", "Holt-Winters(7)", "Ridge", "RandomForest", GB_NAME]

# %% Step 7. Hyper-parameter tuning on VALIDATION year only (2016); test year 2017 is never touched here
# Each candidate is fitted ONCE on rows with target date <= 2015-12-31 (minus h) and scored on 2016 (no walk-forward refit).
GRID = {"RandomForest": [dict(max_depth=d, min_samples_leaf=l) for d in (4, 8, 12) for l in (1, 5)],
        GB_NAME: [dict(max_depth=d, learning_rate=lr) for d in (2, 3, 5) for lr in (0.03, 0.1)],
        "Ridge": [dict(alpha=a) for a in (1.0, 10.0, 100.0)]}
tuned, val_log = {}, []
for name, grid in GRID.items():
    best = (1e9, None)
    for kw in grid:
        maes = []
        for h in (1, 7, 30):
            df = DATA[h]; tr = df[df["target_date"] <= pd.Timestamp(f"{VAL_YEAR}-01-01") - pd.Timedelta(days=h)]
            va = df[target_mask(df, pd.Timestamp(f"{VAL_YEAR}-01-01"), pd.Timestamp(f"{VAL_YEAR}-12-31"))]
            mdl = BUILD[name](**kw).fit(tr[FEATS_ALL], tr["target"])
            maes.append(np.mean(np.abs(va["target"] - mdl.predict(va[FEATS_ALL]))))
        mm = float(np.mean(maes)); val_log.append(dict(model=name, **kw, val_MAE=round(mm, 4)))
        if mm < best[0]: best = (mm, kw)
    tuned[name] = best[1]
pd.DataFrame(val_log).to_csv(f"{OUT}/validation_tuning_log.csv", index=False)
print("Selected hyper-parameters (validation 2016):", tuned)
# NOTE: the selected Ridge alpha (100), boosting depth (2) and learning rate (0.03) lie at the EDGE of their grids
# (see paper, Limitation viii). Extend GRID (e.g. alpha up to 1000, depth 1, lr 0.01) to check for better settings.

# %% Step 8. MAIN EXPERIMENT: 2017 test, walk-forward, all horizons
main = {h: walk_forward(h, TEST_YEAR, BUILD, FM, tuned) for h in HORIZONS}
rows = []
for h, r in main.items():
    r.to_csv(f"{OUT}/predictions_h{h}.csv")
    for m in ORDER:
        rows.append(dict(horizon=h, model=m, **metrics(r["actual"], r[m])))
tab = pd.DataFrame(rows); tab.to_csv(f"{OUT}/table_main_all_horizons.csv", index=False)
for h in HORIZONS:                                             # Theil's U vs naive
    r = main[h]; nv = np.sqrt(np.mean((r["actual"] - r["Naive"]) ** 2))
    tab.loc[tab.horizon == h, "TheilU_vs_Naive"] = [np.sqrt(np.mean((r["actual"] - r[m]) ** 2)) / nv for m in ORDER]
tab.round(3).to_csv(f"{OUT}/table_main_all_horizons.csv", index=False)
print(tab[tab.horizon == 1].round(3).to_string(index=False)); print(tab[tab.horizon == 7].round(3).to_string(index=False))
print(tab[tab.horizon == 30].round(3).to_string(index=False))

# Diebold-Mariano: best ML model vs best baseline, per horizon (both chosen by test MAE - stated in the paper)
dm_rows = []
for h in HORIZONS:
    r = main[h]; sc = tab[tab.horizon == h].set_index("model")["MAE"]
    best_ml = min(["Ridge", "RandomForest", GB_NAME], key=lambda m: sc[m]); best_b = min(["Naive", "SeasonalNaive-7", "SeasonalNaive-364", "Holt-Winters(7)"], key=lambda m: sc[m])
    st, p = dm_test(r["actual"].values, r[best_ml].values, r[best_b].values, h)
    dm_rows.append(dict(horizon=h, best_ml=best_ml, best_baseline=best_b, DM_stat=round(st, 3), p_value=round(p, 4)))
pd.DataFrame(dm_rows).to_csv(f"{OUT}/dm_tests.csv", index=False); print(pd.DataFrame(dm_rows))

# %% Step 9. Figures 3 & 4
r1 = main[1]; last = r1.loc[f"{TEST_YEAR}-10-01":]
fig, ax = plt.subplots(figsize=(3.45, 1.9))
ax.plot(last.index, last["actual"], "k-o", ms=1.8, lw=.8, label="Actual")
ax.plot(last.index, last["SeasonalNaive-7"], "--", lw=.8, color="#999", label="Seasonal naive (7)")
ax.plot(last.index, last["Ridge"], lw=.9, color="#2a9d4a", label="Ridge")
ax.plot(last.index, last["RandomForest"], lw=.9, color="#c33", label="Random Forest")
ax.plot(last.index, last[GB_NAME], lw=.9, color="#37c", label=GB_NAME)
ax.set_xlabel("Date (Oct-Dec 2017, test period)"); ax.set_ylabel("Units sold per day"); ax.legend(ncol=2, loc="upper right")
ax.set_ylim(0, 54)
import matplotlib.dates as mdates
ax.xaxis.set_major_locator(mdates.MonthLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d")); plt.tight_layout(); plt.savefig(f"{OUT}/fig3_actual_vs_pred.png", dpi=300); plt.close()

piv = tab.pivot(index="model", columns="horizon", values="MAE").loc[ORDER]
fig, ax = plt.subplots(figsize=(3.45, 1.9)); w = .2
for i, h in enumerate(HORIZONS): ax.bar(np.arange(len(ORDER)) + (i - 1.5) * w, piv[h].values, w, label=f"h={h} d")
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(["Naive", "SN-7", "SN-364", "HW", "Ridge", "RF", "GB"])
ax.set_ylabel("Test MAE (units/day)"); ax.legend(ncol=4, loc="upper left"); ax.set_ylim(0, piv.values.max() * 1.25)
plt.tight_layout(); plt.savefig(f"{OUT}/fig4_model_comparison.png", dpi=300); plt.close()

# %% Step 10. Interpretation: permutation importance (ONE model per horizon, fit on all data before 2017, scored on 2017 targets)
# Importance = increase in test MAE when ONE feature column is shuffled (30 repeats); group values are the SUM of the
# single-feature importances in the group (not a joint shuffle of the whole group).
imp_all = {}
for h in (1, 7):
    df = DATA[h]; tr = df[df["target_date"] <= pd.Timestamp(f"{TEST_YEAR}-01-01") - pd.Timedelta(days=h)]
    te = df[target_mask(df, pd.Timestamp(f"{TEST_YEAR}-01-01"), pd.Timestamp(f"{TEST_YEAR}-12-31"))]
    for name in ("RandomForest", GB_NAME):
        mdl = BUILD[name](**tuned[name]).fit(tr[FEATS_ALL], tr["target"])
        pi = permutation_importance(mdl, te[FEATS_ALL], te["target"], n_repeats=30, random_state=SEED, scoring="neg_mean_absolute_error")
        imp_all[(h, name)] = pd.Series(pi.importances_mean, index=FEATS_ALL)
imp = pd.DataFrame(imp_all); imp.to_csv(f"{OUT}/permutation_importance.csv")
# grouped importance for readability
groups = {"Recent lags (lag_0..6)": [f"lag_{i}" for i in range(7)], "Rolling mean/std": ["roll_mean_7", "roll_mean_28", "roll_std_7", "roll_std_28"],
          "Same weekday last week": ["same_weekday_last_week"], "Same day last year": ["same_day_last_year", "same_day_last_year_7d_mean"],
          "Day-of-week (target)": [f"dow_{d}" for d in range(7)], "Month/day-of-year (target)": ["month_sin", "month_cos", "doy_sin", "doy_cos"], "Trend index": ["trend_idx"]}
gi = pd.DataFrame({k: {g: imp[k].loc[c].sum() for g, c in groups.items()} for k in imp.columns}); gi.to_csv(f"{OUT}/permutation_importance_grouped.csv")
fig, ax = plt.subplots(1, 2, figsize=(3.45, 2.0), sharey=True)
for a_, h in zip(ax, (1, 7)):
    g = gi[(h, "RandomForest")].sort_values(); a_.barh(g.index, g.values, color="#c33"); a_.set_title(f"RF, h={h} d"); a_.set_xlabel("MAE increase")
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_feature_importance.png", dpi=300); plt.close()
print(gi.round(3).to_string())

# %% Step 11. ROBUSTNESS
# (a) horizons: already in table_main_all_horizons.csv
# (b) different test periods (expanding window; DEFAULT, untuned hyper-parameters so that no fold uses information from its own test year)
rob_b = []
for year in (2016, 2017):
    for h in (1, 7):
        r = walk_forward(h, year, BUILD, FM, tuned=None)
        for m in ORDER: rob_b.append(dict(test_year=year, horizon=h, model=m, **metrics(r["actual"], r[m])))
rob_b = pd.DataFrame(rob_b); rob_b.round(3).to_csv(f"{OUT}/robustness_test_period.csv", index=False)
# (c) feature-set comparison (h=1,7; test 2017)
rob_c = []
for label, fs in {"all features": FEATS_ALL, "no year-ago features": FEATS_NOYOY, "calendar only (no lags)": FEATS_NOLAG}.items():
    for h in (1, 7):
        r = walk_forward(h, TEST_YEAR, {"RandomForest": make_rf, GB_NAME: make_gb}, {"RandomForest": fs, GB_NAME: fs}, tuned)
        for m in ("RandomForest", GB_NAME): rob_c.append(dict(feature_set=label, horizon=h, model=m, **metrics(r["actual"], r[m])))
rob_c = pd.DataFrame(rob_c); rob_c.round(3).to_csv(f"{OUT}/robustness_feature_sets.csv", index=False)
# (d) RF hyper-parameter sensitivity on test 2017 (reported, NOT used for selection). min_samples_leaf is fixed at 3 here
#     (the tuned value, 5, is not in this grid; the tuned model gives MAE 4.00 in Table II).
rob_d = []
for md in (4, 8, 12):
    for ne in (100, 300):
        r = walk_forward(1, TEST_YEAR, {"RandomForest": make_rf}, {"RandomForest": FEATS_ALL}, {"RandomForest": dict(max_depth=md, n_estimators=ne, min_samples_leaf=3)})
        rob_d.append(dict(max_depth=md, n_estimators=ne, **metrics(r["actual"], r["RandomForest"])))
rob_d = pd.DataFrame(rob_d); rob_d.round(3).to_csv(f"{OUT}/robustness_rf_hyperparams.csv", index=False)
print(rob_b[(rob_b.horizon == 1)].round(3).to_string(index=False)); print(rob_c.round(3).to_string(index=False)); print(rob_d.round(3).to_string(index=False))

# %% Step 12. Save summary + software versions
json.dump(dict(data_report=report, tuned={k: v for k, v in tuned.items()}, gb_model=GB_NAME), open(f"{OUT}/summary.json", "w"), indent=1, default=str)
with open(f"{OUT}/environment.txt", "w") as f:
    f.write(f"python {platform.python_version()}\nnumpy {np.__version__}\npandas {pd.__version__}\nscipy {scipy.__version__}\n"
            f"scikit-learn {sklearn.__version__}\nmatplotlib {matplotlib.__version__}\nplatform {platform.platform()}\n")
print("Done. Outputs in", OUT)


# %% Step 13. PAPER vs REPRODUCED check (every number in Tables I-IV, DM tests, Theil U, RF sensitivity, headline percentages)
# status: MATCH = equal to the paper after rounding (tolerance 0.0055 covers the paper rounding the 3-decimal tables); CLOSE = within 0.035 MAE/RMSE (0.35 for MAPE/SMAPE); DIFF = larger
chk = []
def _c(item, got, paper, ex, cl):
    d = abs(float(got) - paper); chk.append(dict(item=item, paper=paper, reproduced=round(float(got), 3), abs_diff=round(d, 3),
                                                  status="MATCH" if d <= ex else ("CLOSE" if d <= cl else "DIFF")))
MAE_ = lambda *a: _c(*a, 0.0055, 0.035)
PCT_ = lambda *a: _c(*a, 0.055, 0.35)
NAMES = {"Naive": "Naive", "SeasonalNaive-7": "Seasonal Naive-7", "SeasonalNaive-364": "Seasonal Naive-364", "Holt-Winters(7)": "Holt-Winters",
         "Ridge": "Ridge", "RandomForest": "Random Forest", GB_NAME: "Gradient boosting"}
# Table II : MAE, RMSE, MAPE, SMAPE (h=1), MAE h=7, 14, 30
T2 = {"Naive": (6.29, 7.72, 33.0, 30.1, 5.26, 5.15, 6.76), "SeasonalNaive-7": (5.26, 6.62, 26.1, 24.8, 5.26, 5.15, 5.62),
      "SeasonalNaive-364": (5.10, 6.47, 26.2, 24.8, 5.10, 5.10, 5.10), "Holt-Winters(7)": (4.05, 4.98, 21.0, 19.3, 4.14, 4.18, 4.56),
      "Ridge": (3.89, 4.82, 20.4, 18.5, 3.88, 3.88, 3.90), "RandomForest": (4.00, 4.96, 20.9, 19.1, 4.04, 3.97, 4.08),
      GB_NAME: (3.97, 4.92, 20.8, 19.0, 4.01, 3.95, 4.00)}
for m, v in T2.items():
    r1 = tab[(tab.horizon == 1) & (tab.model == m)].iloc[0]
    MAE_(f"TableII {NAMES[m]} MAE h1", r1.MAE, v[0]); MAE_(f"TableII {NAMES[m]} RMSE h1", r1.RMSE, v[1])
    PCT_(f"TableII {NAMES[m]} MAPE h1", r1.MAPE, v[2]); PCT_(f"TableII {NAMES[m]} SMAPE h1", r1.SMAPE, v[3])
    for h, pv in zip((7, 14, 30), v[4:]):
        MAE_(f"TableII {NAMES[m]} MAE h{h}", tab[(tab.horizon == h) & (tab.model == m)].MAE.iloc[0], pv)
# Table III : (2016 h1, 2017 h1, 2016 h7, 2017 h7)   [corrected: RF 2017 h7 = 4.04]
T3 = {"Naive": (5.55, 6.29, 5.26, 5.26), "SeasonalNaive-364": (5.01, 5.10, 5.01, 5.10), "Holt-Winters(7)": (3.77, 4.05, 3.96, 4.14),
      "Ridge": (3.63, 3.87, 3.73, 3.86), "RandomForest": (3.80, 4.01, 3.91, 4.04), GB_NAME: (3.85, 3.99, 4.02, 4.13)}
for m, v in T3.items():
    for (yr, h), pv in zip([(2016, 1), (2017, 1), (2016, 7), (2017, 7)], v):
        MAE_(f"TableIII {NAMES[m]} {yr} h{h}", rob_b[(rob_b.test_year == yr) & (rob_b.horizon == h) & (rob_b.model == m)].MAE.iloc[0], pv)
# Table IV : (h1, h7)   [corrected: RF no-year-ago h7 = 4.00; RF calendar-only = 3.86 / 3.85]
T4 = {("all features", "RandomForest"): (4.00, 4.04), ("all features", GB_NAME): (3.97, 4.01),
      ("no year-ago features", "RandomForest"): (3.93, 4.00), ("no year-ago features", GB_NAME): (3.95, 3.97),
      ("calendar only (no lags)", "RandomForest"): (3.86, 3.85), ("calendar only (no lags)", GB_NAME): (3.87, 3.85)}
for (fs, m), v in T4.items():
    for h, pv in zip((1, 7), v):
        MAE_(f"TableIV {fs} | {NAMES[m]} h{h}", rob_c[(rob_c.feature_set == fs) & (rob_c.horizon == h) & (rob_c.model == m)].MAE.iloc[0], pv)
# Diebold-Mariano p-values (best ML vs Holt-Winters)
for h, pv in zip((1, 7, 14, 30), (0.028, 0.016, 0.067, 0.022)):
    _c(f"DM p-value h{h}", [d for d in dm_rows if d["horizon"] == h][0]["p_value"], pv, 0.0006, 0.003)
# Theil's U (Ridge, h=1), Ridge 7-day RMSE (Sec. VI), RF sensitivity range (Sec. V-D), Table I
_c("Theil U Ridge h1", tab[(tab.horizon == 1) & (tab.model == "Ridge")].TheilU_vs_Naive.iloc[0], 0.63, 0.0055, 0.02)
_c("Ridge RMSE h7 (Sec. VI)", tab[(tab.horizon == 7) & (tab.model == "Ridge")].RMSE.iloc[0], 4.81, 0.0051, 0.035)
_c("RF sensitivity MAE min", rob_d.MAE.min(), 4.01, 0.0051, 0.035); _c("RF sensitivity MAE max", rob_d.MAE.max(), 4.11, 0.0051, 0.035)
for k, v in {"mean": 19.97, "std": 6.74, "iqr_outliers": 20, "n": 1826}.items(): _c(f"TableI {k}", report[k], v, 0.0051, 0.035)
_c("TableI skew", report["skew"], 0.40, 0.0051, 0.035)
for k, v in {1: 0.45, 7: 0.57, 364: 0.56}.items(): _c(f"TableI ACF lag {k}", report["acf"][k], v, 0.0051, 0.035)
for k, v in zip((2013, 2014, 2015, 2016, 2017), (16.5, 18.9, 20.6, 21.7, 22.2)): _c(f"TableI yearly mean {k}", report["year_mean"][k], v, 0.051, 0.2)

# ---- headline percentages quoted in the abstract / results / conclusion
_mae = lambda h, m: tab[(tab.horizon == h) & (tab.model == m)].MAE.iloc[0]
_gain = lambda h, m, base: 100 * (_mae(h, base) - _mae(h, m)) / _mae(h, base)
HW = "Holt-Winters(7)"
for m, pv in (("Ridge", 3.9), (GB_NAME, 2.0), ("RandomForest", 1.1)): PCT_(f"Gain vs Holt-Winters h1 % ({NAMES[m]})", _gain(1, m, HW), pv)
for h, pv in ((7, 6.2), (14, 7.2), (30, 14.5)): PCT_(f"Gain vs Holt-Winters h{h} % (Ridge)", _gain(h, "Ridge", HW), pv)
g30 = [_gain(30, m, HW) for m in ("Ridge", "RandomForest", GB_NAME)]
_c("Gain vs Holt-Winters h30 %, min over ML (paper: 10-15%)", min(g30), 10.0, 0.55, 1.0); _c("Gain vs Holt-Winters h30 %, max over ML (paper: 10-15%)", max(g30), 15.0, 0.55, 1.0)
gn = [_gain(1, m, "Naive") for m in ("Ridge", "RandomForest", GB_NAME)]
_c("Gain vs Naive h1 %, min over ML (paper: 36%)", min(gn), 36.0, 0.5, 1.0); _c("Gain vs Naive h1 %, max over ML (paper: 38%)", max(gn), 38.0, 0.5, 1.0)
# Poisson illustration, weekday profile, safety-stock example
_m17 = report["year_mean"][TEST_YEAR]
_c("Poisson MAE at 2017 mean (paper: about 3.8)", 0.798 * np.sqrt(_m17), 3.8, 0.06, 0.2); _c("Poisson RMSE at 2017 mean (paper: about 4.7)", np.sqrt(_m17), 4.7, 0.02, 0.1)
_c("Sunday vs Monday uplift % (paper: about 53)", 100 * (report["dow_mean"][6] / report["dow_mean"][0] - 1), 53.0, 3.0, 6.0)
_c("Safety stock example (paper: about 21)", 1.645 * tab[(tab.horizon == 7) & (tab.model == "Ridge")].RMSE.iloc[0] * np.sqrt(7), 21.0, 0.5, 1.0)

chk = pd.DataFrame(chk); chk.to_csv(f"{OUT}/paper_vs_reproduced.csv", index=False)
print("\n================ PAPER vs REPRODUCED ================")
print(chk.status.value_counts().to_string())
bad = chk[chk.status != "MATCH"]
if len(bad): print("\nCells that are not an exact (rounded) match:"); print(bad.to_string(index=False))
print(f"\nTotal checks: {len(chk)}   |   total run time: {(time.time() - _T0) / 60:.1f} min   |   outputs in: {OUT}")
