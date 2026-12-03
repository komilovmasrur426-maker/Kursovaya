import numpy as np
from sklearn.base import clone
from .base import UncertaintyEstimator


class EnsembleEstimator(UncertaintyEstimator):
    """Бутстрэп-ансамбль; неопределённость = взаимная информация (эпистемическая)."""
    name = "ensemble_mi"

    def __init__(self, model, X_train, y_train, n_members=15, seed=0):
        super().__init__(model)
        rng = np.random.default_rng(seed)
        self.members = []
        n = len(X_train)
        for _ in range(n_members):
            idx = rng.integers(0, n, n)
            m = clone(model.base).fit(X_train[idx], y_train[idx])
            self.members.append(m)

    @staticmethod
    def _h(p):
        p = np.clip(p, 1e-12, 1.0)
        return -(p * np.log(p)).sum(axis=-1)

    def decompose(self, X):
        P = np.stack([self._aligned(m, X) for m in self.members])  # (M, N, K)
        total = self._h(P.mean(axis=0))
        aleatoric = self._h(P).mean(axis=0)
        return total, aleatoric, total - aleatoric

    def _aligned(self, m, X):
        K = len(self.model.classes_)
        out = np.zeros((len(X), K))
        out[:, np.searchsorted(self.model.classes_, m.classes_)] = m.predict_proba(X)
        return out

    def _score(self, X):
        return self.decompose(X)[2]


class EnsembleEntropyEstimator(EnsembleEstimator):
    name = "ensemble_entropy"

    def _score(self, X):
        return self.decompose(X)[0]
