import numpy as np
from .base import UncertaintyEstimator


class ConformalEstimator(UncertaintyEstimator):
    """Split conformal: неопределённость = 1 - credibility."""
    name = "conformal"

    def __init__(self, model, X_cal, y_cal, alpha=0.1):
        super().__init__(model)
        self.alpha = alpha
        idx = np.searchsorted(model.classes_, y_cal)
        p = model.predict_proba(X_cal)
        self.cal_scores = np.sort(1.0 - p[np.arange(len(y_cal)), idx])

    def pvalues(self, X):
        s = 1.0 - self.model.predict_proba(X)          # (N, K)
        n = len(self.cal_scores)
        ge = n - np.searchsorted(self.cal_scores, s, side="left")
        return (ge + 1) / (n + 1)

    def prediction_sets(self, X):
        return self.pvalues(X) > self.alpha

    def _score(self, X):
        return 1.0 - self.pvalues(X).max(axis=1)
