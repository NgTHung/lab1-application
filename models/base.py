"""What every model must provide."""
from __future__ import annotations

import numpy as np


class Model:
    name: str = ""             # must match the file name
    label: str = ""            # shown in the app
    features: list[str] = []   # columns from core/features.py, in order
    controls: list[str] = []   # sliders to show, from core/controls.py

    def make_estimator(self):
        """Return an untrained scikit-learn style model with fit and predict."""
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Model":
        self.estimator = self.make_estimator()
        self.estimator.fit(X, y)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Return log(Appliances) for each row of X."""
        return self.estimator.predict(X)

    def coefficients(self) -> dict[str, float] | None:
        """Optional. Effect on log(Appliances) of one standard deviation of each feature."""
        return None
