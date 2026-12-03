import numpy as np
from .base import UncertaintyEstimator


class MarginEstimator(UncertaintyEstimator):
    name = "margin"

    def _score(self, X):
        p = np.sort(self.model.predict_proba(X), axis=1)
        return 1.0 - (p[:, -1] - p[:, -2])


class MaxProbEstimator(UncertaintyEstimator):
    name = "maxprob"

    def _score(self, X):
        return 1.0 - self.model.predict_proba(X).max(axis=1)
