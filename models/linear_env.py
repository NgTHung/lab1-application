"""Linear Regression on past usage, time, temperature, humidity and wind."""
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from core import features as F
from models.base import Model


class LinearEnv(Model):
    name = "linear_env"
    label = "Linear Regression on past readings, time and conditions"
    features = F.USAGE + F.CALENDAR + F.ENVIRONMENT
    controls = ["T_in", "RH_in", "T_out", "RH_out", "Windspeed"]

    def make_estimator(self):
        return make_pipeline(StandardScaler(), LinearRegression())

    def fit(self, X, y):
        super().fit(X, y)
        # Same equation without the scaling step. The forecast calls predict
        # 1,008 times per week, so this keeps dragging smooth.
        scaler, regression = self.estimator[0], self.estimator[-1]
        self.weights = regression.coef_ / scaler.scale_
        self.intercept = regression.intercept_ - self.weights @ scaler.mean_
        return self

    def predict(self, X):
        return X @ self.weights + self.intercept

    def coefficients(self):
        return {name: float(c) for name, c in zip(self.features, self.estimator[-1].coef_)}


MODEL = LinearEnv
