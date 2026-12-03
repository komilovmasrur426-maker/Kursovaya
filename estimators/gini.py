import numpy as np
from .base import UncertaintyEstimator


class GiniEstimator(UncertaintyEstimator):
    """Пример расширения: индекс Джини вектора вероятностей."""
    name = "gini"

    def _score(self, X):
        p = self.model.predict_proba(X)
        return 1.0 - (p ** 2).sum(axis=1)
