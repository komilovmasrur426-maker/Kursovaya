import numpy as np
from .base import UncertaintyEstimator


class EntropyEstimator(UncertaintyEstimator):
    name = "entropy"

    def _score(self, X):
        p = np.clip(self.model.predict_proba(X), 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=1)
