"""Fit and compare the Linear Regression models described in the report.

Every model is trained on the same training period (12 Jan - 23 Apr 2016) and
scored on the same test period (23 Apr - 27 May 2016). Model choices were made
earlier with time-series cross-validation in notebooks 02 and 03; the test
period is only used here to report the final numbers side by side.

Usage (from the repository root, with the packages in analysis/requirements.txt):
    python analysis/compare_models.py                 # writes to analysis/output/
    python analysis/compare_models.py --out DIR       # writes to DIR/generated and DIR/figures

Writes:
    generated/model_results.csv      one row per model
    generated/model_table.tex        the comparison table of the report
    generated/coef_*.csv             coefficients used in the text
    generated/facts.json             other numbers quoted in the report
    figures/*.png                    figures used in the report
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

_parser = argparse.ArgumentParser(description="Fit and compare the report's linear regression models.")
_parser.add_argument("--data", type=Path, default=REPO / "data" / "energydata_complete.csv")
_parser.add_argument("--out", type=Path, default=HERE / "output",
                     help="folder that receives generated/ and figures/")
ARGS = _parser.parse_args()

from src import features as F  # noqa: E402
from src import ts_features as TS  # noqa: E402
from src.plot_style import AQUA, BLUE, GRID, INK_2, ORANGE, apply_style  # noqa: E402

warnings.filterwarnings("ignore")
apply_style()
FIG = ARGS.out / "figures"
GEN = ARGS.out / "generated"
FIG.mkdir(parents=True, exist_ok=True)
GEN.mkdir(parents=True, exist_ok=True)
TSCV = TimeSeriesSplit(n_splits=5)
P = 9  # lag order chosen from the PACF in notebook 03


# --------------------------------------------------------------------------- #
# One table with every candidate column, aligned on the timestamp
# --------------------------------------------------------------------------- #
raw = F.load_raw(ARGS.data)
ts = TS.build_forecast_frame(raw, p=P)
fe = F.build_feature_frame(raw)
extra = fe[["date"] + [c for c in fe.columns if c not in ts.columns]]
frame = ts.merge(extra, on="date", how="inner")

# raw-scale lags and weekday dummies for the plain OLS baseline (teammate notebook 03_baseline)
y_wh = raw.set_index("date")[F.TARGET].astype(float)
for k in (1, 2, 3, 6):
    frame[f"wh_lag{k}"] = frame["date"].map(y_wh.shift(k))
for d in range(1, 7):
    frame[f"dow_{d}"] = (frame["date"].dt.day_of_week == d).astype(int)
frame = frame.dropna().reset_index(drop=True)

train = frame[frame["date"] < TS.TEST_START].reset_index(drop=True)
test = frame[frame["date"] >= TS.TEST_START].reset_index(drop=True)
G = TS.column_groups(P)
FINAL = G["lags"] + G["lag_day"] + G["rolling_1h"] + G["calendar"]
CONDITIONS = [f"{c}_prev" for c in ("T_in_mean", "RH_in_mean", "T_out", "RH_out", "Windspeed")]

MODELS = {
    "M1": dict(name="Raw sensors", family="static",
               cols=F.RAW_SENSORS, target="log", est="ols"),
    "M2": dict(name="Engineered sensors + calendar", family="static",
               cols=F.FEATURE_SETS["F3_reduced+time+activity"], target="log", est="ols"),
    "M3": dict(name="Autoregressive, lags 1 to 9", family="forecast",
               cols=G["lags"], target="log", est="ols"),
    "M4": dict(name="Lags + rolling + calendar (final)", family="forecast",
               cols=FINAL, target="log", est="ols"),
    "M5": dict(name="M4 + indoor/outdoor conditions (app)", family="forecast",
               cols=FINAL + CONDITIONS, target="log", est="ols"),
    "M6": dict(name="Raw-scale OLS, 4 lags + hour/weekday dummies", family="forecast",
               cols=[f"wh_lag{k}" for k in (1, 2, 3, 6)] + F.HOUR_ONEHOT + [f"dow_{d}" for d in range(1, 7)],
               target="raw", est="ols"),
    "M7": dict(name="Lasso over all 76 forecasting candidates", family="forecast",
               cols=G["lags"] + G["lag_day"] + G["rolling_all"] + G["calendar"] + G["exog_prev"],
               target="log", est="lasso"),
}


def estimator(kind: str):
    if kind == "ols":
        return make_pipeline(StandardScaler(), LinearRegression())
    if kind == "lasso":
        return make_pipeline(StandardScaler(), LassoCV(cv=TimeSeriesSplit(n_splits=5), max_iter=50_000, random_state=0))
    raise ValueError(kind)


def fit_predict(spec, a: pd.DataFrame, b: pd.DataFrame):
    Xa, Xb = a[spec["cols"]].to_numpy(float), b[spec["cols"]].to_numpy(float)
    m = estimator(spec["est"])
    if spec["target"] == "log":
        m.fit(Xa, np.log(a[F.TARGET].to_numpy(float)))
        return m, np.exp(m.predict(Xa)), np.exp(m.predict(Xb))
    m.fit(Xa, a[F.TARGET].to_numpy(float))
    return m, m.predict(Xa), m.predict(Xb)


def score(y, p) -> dict[str, float]:
    return {"R2": r2_score(y, p), "RMSE": mean_squared_error(y, p) ** 0.5, "MAE": mean_absolute_error(y, p)}


rows, fitted, test_pred = [], {}, {}
y_tr, y_te = train[F.TARGET].to_numpy(float), test[F.TARGET].to_numpy(float)
for key, spec in MODELS.items():
    cv = []
    for tr, va in TSCV.split(train):
        _, _, p = fit_predict(spec, train.iloc[tr], train.iloc[va])
        cv.append(score(train[F.TARGET].iloc[va], p))
    cv = pd.DataFrame(cv)
    m, p_tr, p_te = fit_predict(spec, train, test)
    fitted[key], test_pred[key] = m, p_te
    n_used = int((m[-1].coef_ != 0).sum())
    rows.append({"key": key, "name": spec["name"], "family": spec["family"], "target": spec["target"],
                 "n_features": len(spec["cols"]), "n_used": n_used,
                 "cv_R2": cv.R2.mean(), "cv_R2_std": cv.R2.std(), "cv_MAE": cv.MAE.mean(),
                 "train_R2": r2_score(y_tr, p_tr),
                 **{f"test_{k}": v for k, v in score(y_te, p_te).items()},
                 "neg_pred": int((p_te < 0).sum())})
    print(f"{key} done: test R2 {rows[-1]['test_R2']:.3f}")

# reference points, not linear models
refs = {
    "Persistence, $\\hat y_{t}=y_{t-1}$": np.exp(test["lag1"].to_numpy()),
    "Same time yesterday": np.exp(test["lag_day"].to_numpy()),
}
rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, max_features=0.4, n_jobs=-1, random_state=42)
rf.fit(train[FINAL].to_numpy(float), np.log(y_tr))
refs["Random forest on M4 features"] = np.exp(rf.predict(test[FINAL].to_numpy(float)))
for name, p in refs.items():
    rows.append({"key": "ref", "name": name, "family": "reference", **{f"test_{k}": v for k, v in score(y_te, p).items()}})

res = pd.DataFrame(rows)
res.to_csv(GEN / "model_results.csv", index=False)
print(res.round(3).to_string())


# --------------------------------------------------------------------------- #
# LaTeX rows for the comparison table
# --------------------------------------------------------------------------- #
def fmt(v, d):
    return "--" if pd.isna(v) else f"{v:.{d}f}".replace("-", "$-$")


best = {c: (res.loc[res.key != "ref", c].max() if c.endswith("R2") else res.loc[res.key != "ref", c].min())
        for c in ("cv_R2", "cv_MAE", "test_R2", "test_RMSE", "test_MAE")}
lines = []
for _, r in res.iterrows():
    if r.key == "ref":
        continue
    cells = [r.key, r["name"], f"{int(r.n_features)}" + (f" ({int(r.n_used)})" if r.n_used != r.n_features else "")]
    for c, d in (("cv_R2", 3), ("cv_MAE", 1), ("test_R2", 3), ("test_RMSE", 1), ("test_MAE", 1)):
        s = fmt(r[c], d)
        cells.append(f"\\textbf{{{s}}}" if s == fmt(best[c], d) else s)
    lines.append(" & ".join(cells) + r" \\")
lines.append(r"\midrule")
for _, r in res[res.key == "ref"].iterrows():
    lines.append(" & ".join(["--", r["name"], "--", "--", "--",
                             fmt(r.test_R2, 3), fmt(r.test_RMSE, 1), fmt(r.test_MAE, 1)]) + r" \\")
# The whole tabular goes in the file: \input inside a tabular breaks \bottomrule.
head = [r"\begin{tabularx}{\textwidth}{l X r r r r r r}", r"\toprule",
        r"& & & \multicolumn{2}{c}{CV, training period} & \multicolumn{3}{c}{Test period} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-8}",
        r"& Model & Inputs & $R^2$ & MAE & $R^2$ & RMSE & MAE \\", r"\midrule"]
tail = [r"\bottomrule", r"\end{tabularx}"]
(GEN / "model_table.tex").write_text("\n".join(head + lines + tail) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Coefficients
# --------------------------------------------------------------------------- #
def coef_table(key: str) -> pd.DataFrame:
    m, cols = fitted[key], MODELS[key]["cols"]
    std = m[-1].coef_
    out = pd.DataFrame({"feature": cols, "std_coef": std, "raw_coef": std / m[0].scale_})
    out["pct_per_std"] = 100 * (np.exp(out.std_coef) - 1) if MODELS[key]["target"] == "log" else np.nan
    return out.reindex(out.std_coef.abs().sort_values(ascending=False).index)


for key in MODELS:
    coef_table(key).to_csv(GEN / f"coef_{key}.csv", index=False)
lasso = fitted["M7"][-1]
kept = [c for c, v in zip(MODELS["M7"]["cols"], lasso.coef_) if v != 0]
(GEN / "lasso_selected.json").write_text(json.dumps({"alpha": float(lasso.alpha_), "kept": kept}, indent=2))

# M1: raw sensors - collinearity makes neighbouring rooms take opposite signs
c1 = coef_table("M1").sort_values("std_coef")
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.barh(c1.feature, c1.std_coef, color=[BLUE if v > 0 else ORANGE for v in c1.std_coef])
ax.axvline(0, color=INK_2, linewidth=0.8)
ax.set(title="M1 (raw sensors): standardised coefficients", xlabel="change in log(Appliances) per 1 std of the input")
fig.tight_layout()
fig.savefig(FIG / "m1_coefficients.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# M4: final model
c4 = coef_table("M4").sort_values("std_coef")
fig, ax = plt.subplots(figsize=(7.5, 6))
ax.barh(c4.feature, c4.std_coef, color=[BLUE if v > 0 else ORANGE for v in c4.std_coef])
ax.axvline(0, color=INK_2, linewidth=0.8)
ax.set(title="M4 (final model): standardised coefficients", xlabel="change in log(Appliances) per 1 std of the input")
fig.tight_layout()
fig.savefig(FIG / "m4_coefficients.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# --------------------------------------------------------------------------- #
# Comparison chart
# --------------------------------------------------------------------------- #
lin = res[res.key != "ref"].iloc[::-1]
ref = res[res.key == "ref"].iloc[::-1]
labels = list(ref.name.str.replace(r"\$.*\$", "y(t) = y(t-1)", regex=True)) + [f"{k}  {n.replace('--', '-')}" for k, n in zip(lin.key, lin.name)]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
ypos = np.arange(len(labels))
colors = [GRID] * len(ref) + [AQUA if f == "static" else BLUE for f in lin.family]
for ax, col, title in ((axes[0], "test_R2", "Test R² (higher is better)"), (axes[1], "test_MAE", "Test MAE, Wh (lower is better)")):
    vals = list(ref[col]) + list(lin[col])
    ax.barh(ypos, vals, color=colors, edgecolor=[INK_2 if c == GRID else c for c in colors], linewidth=0.6)
    for yv, v in zip(ypos, vals):
        ax.text(v + (0.01 if col == "test_R2" else 0.6) if v >= 0 else 0.01, yv, f"{v:.2f}" if col == "test_R2" else f"{v:.1f}",
                va="center", fontsize=8, color=INK_2)
    ax.set_title(title)
    ax.axvline(0, color=INK_2, linewidth=0.8)
axes[0].set_yticks(ypos, labels, fontsize=8.5)
axes[0].set_xlim(min(-0.05, res.test_R2.min() - 0.05), 0.75)
fig.tight_layout()
fig.savefig(FIG / "model_comparison.png", dpi=150, bbox_inches="tight")
plt.close(fig)


# --------------------------------------------------------------------------- #
# Diagnostics of the final model on the test period
# --------------------------------------------------------------------------- #
m4 = fitted["M4"]
log_fit = m4.predict(test[FINAL].to_numpy(float))
resid = np.log(y_te) - log_fit
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
axes[0].scatter(log_fit, resid, s=3, alpha=.25, color=BLUE)
axes[0].axhline(0, color=ORANGE)
axes[0].set(title="Residual vs fitted (log scale)", xlabel="fitted log(Appliances)", ylabel="residual")
osm, osr = stats.probplot(resid, dist="norm", fit=False)
axes[1].scatter(osm, osr, s=3, alpha=.3, color=BLUE)
lim = np.array([osm.min(), osm.max()])
axes[1].plot(lim, resid.std() * lim + resid.mean(), color=ORANGE)
axes[1].set(title=f"Residual Q-Q (skew {stats.skew(resid):.2f})", xlabel="normal quantile", ylabel="residual quantile")
hour = test["date"].dt.hour
err = pd.DataFrame({"M4": np.abs(y_te - test_pred["M4"]), "persistence": np.abs(y_te - refs[list(refs)[0]])})
by_hour = err.groupby(hour.to_numpy()).mean()
axes[2].plot(by_hour.index, by_hour["persistence"], color=INK_2, linestyle="--", label="persistence")
axes[2].plot(by_hour.index, by_hour["M4"], color=BLUE, label="M4")
axes[2].set(title="Test MAE by hour of day", xlabel="hour", ylabel="MAE (Wh)", xticks=range(0, 24, 3))
axes[2].legend()
fig.tight_layout()
fig.savefig(FIG / "m4_diagnostics.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# A few test days: actual vs M4 vs M2
w = (test["date"] >= "2016-05-09") & (test["date"] < "2016-05-11")
fig, ax = plt.subplots(figsize=(13, 3.6))
ax.plot(test["date"][w], y_te[w], color=INK_2, linewidth=1.6, label="actual")
ax.plot(test["date"][w], test_pred["M4"][w], color=BLUE, linewidth=1.3, label="M4 (forecast, uses past usage)")
ax.plot(test["date"][w], test_pred["M2"][w], color=AQUA, linewidth=1.3, linestyle="--", label="M2 (sensors + calendar only)")
ax.set(title="Test period, 9-10 May 2016", ylabel="Wh per 10 min")
ax.legend(loc="upper left", ncol=3)
fig.tight_layout()
fig.savefig(FIG / "test_days.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# numbers quoted in the text
from statsmodels.stats.diagnostic import acorr_ljungbox  # noqa: E402
from statsmodels.stats.stattools import durbin_watson  # noqa: E402

facts = {
    "rows_train": len(train), "rows_test": len(test),
    "train_start": str(train.date.min()), "train_end": str(train.date.max()),
    "test_start": str(test.date.min()), "test_end": str(test.date.max()),
    "m4_intercept_log": float(m4[-1].intercept_ - (m4[-1].coef_ / m4[0].scale_) @ m4[0].mean_),
    "m4_resid_skew": float(stats.skew(resid)), "m4_durbin_watson": float(durbin_watson(resid)),
    "m4_ljungbox_p": acorr_ljungbox(resid, lags=[1, 6, 144], return_df=True)["lb_pvalue"].round(5).tolist(),
    "m4_peak_hour_mae": {str(k): round(float(v), 1) for k, v in by_hour["M4"].items()},
    "lasso": {"alpha": float(lasso.alpha_), "n_kept": len(kept)},
}

# M5 in the what-if forecast: each prediction feeds the next one, so a condition's
# one-step effect b grows towards b / (1 - rho), where rho is the total weight on
# past log usage (lags, lag_day, rolling mean and max; all move one-for-one with a level shift).
c5 = coef_table("M5").set_index("feature")["raw_coef"]
level_terms = G["lags"] + ["lag_day", "roll_mean_1h", "roll_max_1h"]
rho = float(c5[level_terms].sum())
facts["m5_rho"] = rho
facts["m5_conditions"] = {
    c: {"one_step_pct_per_unit": float(100 * (np.exp(c5[c]) - 1)),
        "long_run_pct_per_unit": float(100 * (np.exp(c5[c] / (1 - rho)) - 1))}
    for c in CONDITIONS
}
(GEN / "facts.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
print(json.dumps(facts, indent=2))
