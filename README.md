# Lab 1: Appliance Energy Forecasting

A Linear Regression model that predicts how much energy a home's appliances will use in the next 10 minutes,
and a small web app for exploring it. The app lets you replay a week of predictions, change the indoor and
outdoor conditions to see how the forecast moves, and look at what the model relies on.

**Dataset:** [Appliances Energy Prediction](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction),
UCI Machine Learning Repository #374 (Candanedo, Feldheim & Deramaix, *Energy and Buildings* 140, 2017).
19,735 readings taken every 10 minutes from 11 January to 27 May 2016. A copy is in `data/energydata_complete.csv`.

**Links:**

| | |
|---|---|
| Live demo | <https://fortune-purple-crayfish-5b024009.plotly.app/> |
| Demo video | [Google Drive](https://drive.google.com/file/d/1jkJ43Qtg1Ts_mtWt9k3GIzbGUz5Y4BUH/view) |
| Analysis notebooks | [`analysis/`](analysis/README.md) |

**Contents:**
[Quick start](#quick-start) ·
[Using the app](#using-the-app) ·
[How the predictions work](#how-the-predictions-work) ·
[Results](#results) ·
[Project layout](#project-layout) ·
[Analysis notebooks](#analysis-notebooks) ·
[Adding your own model](#adding-your-own-model) ·
[Tests](#tests) ·
[Design and credits](#design-and-credits)

## Quick start

You need Python 3.12 and [uv](https://docs.astral.sh/uv/). From the repository root:

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python app.py
```

Then open <http://127.0.0.1:8050>. If no trained model is saved yet, the app trains one on first start.

`requirements.txt` covers the app, the analysis notebooks and the tests, so one environment runs everything.

## Using the app

The app is laid out as three steps.

1. **Predict.** Play back a week. For each 10-minute slot the model makes its guess first, then the real value appears next to it.
2. **What if?** Move the sliders for temperature, humidity and wind. Two houses show the forecast before and after your change.
3. **Why two lines?** Explains the difference between the two lines, shows which inputs the model leans on, and lists all the scores.

## How the predictions work

There is one model, used in two ways. Every prediction needs the 144 readings (24 hours) that come before it,
and the app takes those from the dataset.

| | Next-10-minute prediction | What-if forecast |
|---|---|---|
| Past readings | Always the real ones | Starts from the real 24 hours before the week, then feeds each prediction back in as a past reading |
| Reacts to sliders | No | Yes |
| Good for | Accurate short-term predictions | Seeing how conditions shift the forecast, not exact usage |

On the what-if chart, *Recorded conditions* is the forecast with every slider at zero, and *Your changes* is
the same forecast with your slider values applied.

The environment values (temperature, humidity, wind) are taken from 10 minutes before each prediction. The
what-if forecast uses the week's recorded environment plus whatever the sliders add.

## Results

Scores on the test period (23 April to 27 May 2016):

| Prediction | R² | RMSE (Wh) | MAE (Wh) |
|---|---:|---:|---:|
| Next-10-minute prediction | 0.56 | 58.4 | 24.2 |
| Baseline: same as last reading | 0.47 | 64.6 | 25.8 |
| What-if forecast, average of 4 weeks | 0.08 | 80.8 | 35.7 |
| Baseline: same time last week | -0.63 | 106.8 | 49.2 |

The next-10-minute prediction beats the simple "same as last reading" baseline on all three scores. The
what-if forecast is much weaker at exact usage, because its errors build up as each prediction feeds the next,
which is why the app uses it only to show the effect of the sliders.

## Project layout

```
lab1-application/
├── app.py              starts the web app
├── train.py            trains a model and prints its scores
├── config.py           settings: active model, live slider updates, data path, test split
├── requirements.txt    one environment for the app, analysis and tests
├── data/               the UCI dataset (CSV)
├── core/               data loading, features, forecasting, metrics, training
├── models/             one file per model (linear_env.py is the one in use)
├── screen/             one file per app step, plus shared chart parts
├── assets/             CSS, JavaScript and self-hosted fonts
├── artifacts/          saved trained models (not tracked by git)
├── tests/              pytest suite, including optional browser tests
└── analysis/           notebooks and scripts behind the report
```

## Analysis notebooks

The notebooks and scripts behind the model and the Lab 1 report are in [`analysis/`](analysis/README.md):
data checks, exploratory analysis, feature engineering, time-series analysis and the comparison of seven
Linear Regression models. They use the same environment as the app. The notebooks are stored with their
outputs, so you can read them on GitHub without running anything.

## Adding your own model

1. Add a file in `models/`, for example `models/my_ridge.py`:

   ```python
   from sklearn.linear_model import Ridge

   from core import features as F
   from models.base import Model


   class MyRidge(Model):
       name = "my_ridge"                      # same as the file name
       label = "Ridge: lags + temperature"
       features = F.USAGE + F.CALENDAR + ["T_in", "T_out"]
       controls = ["T_in", "T_out"]           # sliders to show

       def make_estimator(self):
           return Ridge(alpha=1.0)


   MODEL = MyRidge
   ```

2. Set `ACTIVE_MODEL = "my_ridge"` in `config.py`.
3. Run `.venv\Scripts\python train.py`, then restart the app.

Things to keep in mind:

- Run `train.py` again whenever you change the model's settings or the data.
- The model must predict `log(Appliances)`.
- If the model has coefficients, return them from `coefficients()` and step 3 of the app will show them.
- New features go in `core/features.py`. New sliders and preset buttons go in `core/controls.py`.
- The what-if forecast calls the model 1,008 times per week, so large models can be slow. A 50-tree random
  forest took about 10 seconds per slider change. For slow models, set `LIVE_DRAG = False` in `config.py` so
  the chart updates only when you let go of a slider.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The browser tests run only when Playwright is installed (`uv pip install --python .venv playwright`). They
drive your installed Edge or Chrome.

## Design and credits

The interface follows the *Smart Home / IoT dashboard* template from
[ui-ux-pro-max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill): a dark (OLED) theme with bento-style
cards. Colors are CSS tokens at the top of `assets/style.css`, and the chart colors in `screen/parts.py` use
the same values. Each line keeps its color on every screen and also has its own line style, so the charts
still read without color.

Fonts: Fira Sans for text and Fira Code for numbers, self-hosted in `assets/fonts` under the SIL Open Font
License (`assets/fonts/LICENSE.txt`).
