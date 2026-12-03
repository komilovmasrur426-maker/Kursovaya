from abc import ABC, abstractmethod
import numpy as np


class UncertaintyEstimator(ABC):
    """Абстрактный оценщик неопределённости (шаблонный метод)."""
    name = "base"

    def __init__(self, model):
        self.model = model

    def estimate(self, X):
        scores = np.asarray(self._score(X), dtype=float)
        return self._normalize(scores)

    @abstractmethod
    def _score(self, X):
        """Возвращает «сырую» оценку: больше = менее уверенно."""

    @staticmethod
    def _normalize(s):
        lo, hi = s.min(), s.max()
        return (s - lo) / (hi - lo) if hi > lo else np.zeros_like(s)
