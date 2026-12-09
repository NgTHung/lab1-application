# Lab 1 app: appliance energy

A three-step demo: play the predictions, change the conditions, and see how it works.

## Run

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv -r requirements.txt
.venv\Scripts\python app.py        # open http://127.0.0.1:8050
```

The app trains the model the first time if no saved model exists.

## The three steps

1. **Predict.** Play the week. The model guesses the next 10 minutes, then the real value appears.
2. **What if?** Change the temperature, humidity and wind. Two houses show the forecast before and after.
3. **Why two lines?** How the two lines differ, what the model relies on, and all the scores.

## One model, used in two ways

Each prediction needs the 144 readings (24 hours) before it. The app takes them from the dataset.

- **Next-10-minute prediction.** Always uses real past readings. Accurate. Ignores the sliders.
- **What-if forecast.** Starts from the 24 hours before the week, then each prediction becomes a past reading for the next one. Shows slider effects. Weak at predicting exact usage. "Recorded conditions" is this forecast with the sliders at zero. "Your changes" is the same forecast with the slider values.

Environment values come from 10 minutes before each prediction. The what-if forecast uses the week's recorded environment plus the slider changes.

## Change the model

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
3. Run `python train.py`, then restart the app.

Run `train.py` again whenever you change the model's settings or the data. If your model has coefficients, return them from `coefficients()` and step 3 shows them. New features go in `core/features.py`. New sliders and preset buttons go in `core/controls.py`. Each step's screen is a file in `screen/`.

The model must predict `log(Appliances)`. The app calls it 1,008 times per week, so large models can be slow. A 50-tree random forest took about 10 seconds per slider change. For slow models, set `LIVE_DRAG = False`.

## Scores on test data

| Prediction | R² | RMSE (Wh) | MAE (Wh) |
|---|---|---|---|
| Next-10-minute prediction | 0.56 | 58.4 | 24.2 |
| Baseline: same as last reading | 0.47 | 64.6 | 25.8 |
| What-if forecast, average of 4 weeks | 0.08 | 80.8 | 35.7 |
| Baseline: same time last week | -0.63 | 106.8 | 49.2 |

## Design

The interface follows the *Smart Home / IoT dashboard* template from
[ui-ux-pro-max](https://github.com/nextlevelbuilder/ui-ux-pro-max-skill): dark mode (OLED) with bento cards,
Fira Sans for text and Fira Code for numbers (self-hosted in `assets/fonts`). Colors are CSS tokens at the top of
`assets/style.css`; the chart colors are the same values in `screen/parts.py`. Each line keeps its color on every
screen and also differs by line style.

## Analysis

The notebooks and scripts behind the model and the Lab 1 report are in `analysis/`: data checks,
exploratory analysis, feature engineering, time-series analysis and the comparison of seven linear
regression models. They have their own requirements. See [`analysis/README.md`](analysis/README.md).

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The browser tests run only when Playwright is installed (`uv pip install --python .venv playwright`). They use your installed Edge or Chrome.

Font: Bricolage Grotesque, SIL Open Font License (`assets/fonts/LICENSE.txt`).
