"""Standalone training script for the Lab 01 model.

One Linear Regression that forecasts the appliances energy of the next
10-minute interval, log(Appliances)(t+1), from information known at time t:

    lags 1..9         log consumption 10..90 minutes ago      (order from the PACF)
    lag_day           log consumption 24 hours ago
    roll_*_1h         mean / std / max of the last 6 readings
    hour_sin/cos k    Fourier terms of the time of day, k = 1, 2, 3
    dow_sin/cos       cyclic day of week
    is_weekend        Saturday / Sunday flag

Only needs numpy, pandas and scikit-learn.

Usage:
    python train_model.py                                # train, evaluate, save output/model.joblib
    python train_model.py --data path/to/energydata_complete.csv --out model.joblib
"""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET = "Appliances"
N_LAGS = 9                 # last lag with |PACF| >= 0.05
STEPS_PER_DAY = 144        # 24 h of 10-minute readings
WINDOW_1H = 6              # 1 h of 10-minute readings
TEST_START = pd.Timestamp("2016-04-23 17:50:00")  # last ~25 % of the timeline

FEATURES = (
    [f"lag{k}" for k in range(1, N_LAGS + 1)]
    + ["lag_day", "roll_mean_1h", "roll_std_1h", "roll_max_1h"]
    + [f"hour_{f}{k}" for k in (1, 2, 3) for f in ("sin", "cos")]
    + ["is_weekend", "dow_sin", "dow_cos"]
)


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn a 10-minute series with columns `date`, `Appliances` into the model matrix.

    Row t contains the target log(Appliances)(t) and features that only use
    readings up to t-1, i.e. it is a one-step-ahead forecast. Rows without a
    full 24 h of history are dropped.
    """
    df = df.sort_values("date").reset_index(drop=True)
    log_y = np.log(df[TARGET].astype(float))
    past = log_y.shift(1)  # last known value when forecasting row t

    cols = {"date": df["date"], TARGET: df[TARGET], "log_target": log_y}
    for k in range(1, N_LAGS + 1):
        cols[f"lag{k}"] = log_y.shift(k)
    cols["lag_day"] = log_y.shift(STEPS_PER_DAY)
    cols["roll_mean_1h"] = past.rolling(WINDOW_1H).mean()
    cols["roll_std_1h"] = past.rolling(WINDOW_1H).std()
    cols["roll_max_1h"] = past.rolling(WINDOW_1H).max()

    # calendar of the interval being forecast (known in advance)
    t = df["date"]
    day_frac = (t.dt.hour * 60 + t.dt.minute) / (24 * 60)
    for k in (1, 2, 3):
        cols[f"hour_sin{k}"] = np.sin(2 * np.pi * k * day_frac)
        cols[f"hour_cos{k}"] = np.cos(2 * np.pi * k * day_frac)
    dow = t.dt.day_of_week
    cols["is_weekend"] = (dow >= 5).astype(int)
    cols["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    cols["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    return pd.DataFrame(cols).dropna().reset_index(drop=True)


def metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "R2": r2_score(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "MAE": mean_absolute_error(y_true, y_pred),
    }


def train(data_path: Path, out_path: Path) -> dict:
    raw = pd.read_csv(data_path, parse_dates=["date"])
    frame = build_features(raw)
    train_df = frame[frame["date"] < TEST_START]
    test_df = frame[frame["date"] >= TEST_START]
    print(f"train: {train_df.date.min()} -> {train_df.date.max()}  ({len(train_df)} rows)")
    print(f"test : {test_df.date.min()} -> {test_df.date.max()}  ({len(test_df)} rows)")

    model = make_pipeline(StandardScaler(), LinearRegression())
    model.fit(train_df[FEATURES], train_df["log_target"])

    # predictions back to Wh
    pred_train = np.exp(model.predict(train_df[FEATURES]))
    pred_test = np.exp(model.predict(test_df[FEATURES]))
    persistence = np.exp(test_df["lag1"])  # baseline: next value = current value

    results = pd.DataFrame({
        "train (linear regression)": metrics(train_df[TARGET], pred_train),
        "test  (linear regression)": metrics(test_df[TARGET], pred_test),
        "test  (persistence baseline)": metrics(test_df[TARGET], persistence),
    }).T
    print("\nMetrics in Wh:")
    print(results.round(3).to_string())

    reg = model[-1]
    coefs = pd.DataFrame({
        "coefficient (per std)": reg.coef_,
        "coefficient (raw units)": reg.coef_ / model[0].scale_,
    }, index=FEATURES)
    print(f"\nIntercept (log scale): {reg.intercept_:.4f}")
    print("Coefficients, sorted by size (log scale):")
    print(coefs.reindex(coefs["coefficient (per std)"].abs().sort_values(ascending=False).index).round(4).to_string())

    bundle = {
        "model": model,
        "features": FEATURES,
        "target": "log(Appliances) at t+1",
        "test_start": str(TEST_START),
        "metrics": results.round(4).to_dict(orient="index"),
    }
    joblib.dump(bundle, out_path)
    print(f"\nSaved model to {out_path}")
    return bundle


def forecast_next(model, history: pd.DataFrame) -> float:
    """Forecast the next 10-minute reading (Wh) from a history of readings.

    `history` needs columns `date` and `Appliances` and at least 24 h + 10 min
    of consecutive 10-minute readings (145 rows). The forecast is for the
    interval right after the last row.
    """
    history = history.sort_values("date").reset_index(drop=True)
    next_row = pd.DataFrame({"date": [history["date"].iloc[-1] + pd.Timedelta(minutes=10)],
                             TARGET: [np.nan]})
    extended = pd.concat([history[["date", TARGET]], next_row], ignore_index=True)
    # fill the unknown target with a placeholder; it is never used as a feature
    extended[TARGET] = extended[TARGET].fillna(1.0)
    x = build_features(extended).iloc[[-1]][FEATURES]
    return float(np.exp(model.predict(x))[0])


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=here.parent / "data" / "energydata_complete.csv")
    parser.add_argument("--out", type=Path, default=here / "output" / "model.joblib")
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    bundle = train(args.data, args.out)

    # demo: forecast the 10 minutes after the last reading in the file
    raw = pd.read_csv(args.data, parse_dates=["date"])
    last = raw.tail(STEPS_PER_DAY + 1)
    nxt = forecast_next(bundle["model"], last)
    print(f"\nDemo: last reading {last.date.iloc[-1]} = {last[TARGET].iloc[-1]} Wh"
          f" -> forecast for the next 10 minutes = {nxt:.1f} Wh")


if __name__ == "__main__":
    main()
