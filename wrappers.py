import numpy as np
from sklearn.base import clone
from scipy.optimize import minimize_scalar


class ClassifierWrapper:
    """Адаптер: единый интерфейс над любым sklearn-классификатором."""

    def __init__(self, base):
        self.base = clone(base)

    def fit(self, X, y):
        self.base.fit(X, y)
        self.classes_ = self.base.classes_
        return self

    def predict_proba(self, X):
        return self.base.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class TemperatureScaling:
    """Декоратор: добавляет калибровку температурой к обёрнутой модели."""

    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.T = 1.0

    @property
    def classes_(self):
        return self.wrapped.classes_

    @property
    def base(self):
        return self.wrapped.base

    def fit_temperature(self, X_cal, y_cal):
        logp = np.log(np.clip(self.wrapped.predict_proba(X_cal), 1e-12, 1))
        idx = np.searchsorted(self.classes_, y_cal)

        def nll(t):
            z = logp / t
            z = z - z.max(axis=1, keepdims=True)
            lp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
            return -lp[np.arange(len(idx)), idx].mean()

        self.T = minimize_scalar(nll, bounds=(0.05, 20), method="bounded").x
        return self

    def predict_proba(self, X):
        z = np.log(np.clip(self.wrapped.predict_proba(X), 1e-12, 1)) / self.T
        z = z - z.max(axis=1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]
