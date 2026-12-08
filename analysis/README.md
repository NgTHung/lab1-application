# Analysis

The notebooks and scripts behind the Lab 1 report: data checks, exploratory analysis, feature engineering,
time-series analysis and the comparison of the seven linear regression models. The app in the repository
root does not need anything from this folder.

All of it reads the same file as the app, `../data/energydata_complete.csv`.

## Setup

The analysis needs more packages than the app (statsmodels, arch, seaborn, Jupyter), so it has its own
environment:

```powershell
uv venv analysis\.venv --python 3.12
uv pip install --python analysis\.venv -r analysis\requirements.txt
```

## Notebooks

Each notebook was run once, top to bottom, and is stored with its outputs, so it can be read on GitHub
without running anything.

| Notebook | What it covers |
|---|---|
| `01_data_audit` | Data quality: missing values, duplicates, the 10-minute grid, value ranges, stuck sensors (in Vietnamese) |
| `01_eda` | The target, time patterns, sensors, linearity checks, collinearity, train/test shift |
| `02_energy_eda` | Usage patterns: daily and weekly profiles, high-usage periods, lags, 10-minute baselines (in Vietnamese) |
| `02_feature_engineering` | Target transform, time-of-day encoding, feature-set ablation, random against chronological validation |
| `03_baseline_linear_regression` | A raw-scale OLS on lags and hour/weekday dummies, model M6 of the report (in Vietnamese) |
| `03_time_series_analysis` | Stationarity, ACF/PACF, lag order, Granger tests, forecast features and the final model |

To run them again:

```powershell
cd analysis\notebooks
..\.venv\Scripts\python -m jupyter nbconvert --to notebook --execute --inplace *.ipynb
```

`03_time_series_analysis` takes about 20 minutes. The notebooks save their figures to `analysis/figures/`
and the feature tables to `analysis/data/processed/`. Both folders are ignored by git.

## Scripts

```powershell
analysis\.venv\Scripts\python analysis\train_model.py       # trains the final model (M4), prints the scores
analysis\.venv\Scripts\python analysis\compare_models.py    # fits M1 to M7, about 45 s
```

`train_model.py` needs only numpy, pandas and scikit-learn. It saves the model to `analysis/output/model.joblib`.

`compare_models.py` writes the comparison table, the coefficient files and the report figures to
`analysis/output/`. With `--out DIR` it writes them to `DIR/generated/` and `DIR/figures/` instead, which is
how the report folder is refreshed.

The shared feature code is in `src/`: `features.py` for the static set-up, `ts_features.py` for the forecast
set-up and `plot_style.py` for the figure style.

## Split used everywhere

Training period: 12 January to 23 April 2016 17:40. Test period: 23 April 17:50 to 27 May 2016 18:00.
Model choices use five-fold `TimeSeriesSplit` inside the training period only.
