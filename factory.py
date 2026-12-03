from estimators import (EntropyEstimator, MarginEstimator, MaxProbEstimator,
                        EnsembleEstimator, EnsembleEntropyEstimator, ConformalEstimator)


class EstimatorFactory:
    _registry = {}

    @classmethod
    def register(cls, name, builder):
        cls._registry[name] = builder

    @classmethod
    def create(cls, name, model, **ctx):
        return cls._registry[name](model, **ctx)

    @classmethod
    def names(cls):
        return list(cls._registry)


EstimatorFactory.register("maxprob", lambda m, **c: MaxProbEstimator(m))
EstimatorFactory.register("entropy", lambda m, **c: EntropyEstimator(m))
EstimatorFactory.register("margin", lambda m, **c: MarginEstimator(m))
EstimatorFactory.register("ensemble_mi", lambda m, **c: EnsembleEstimator(m, c["X_train"], c["y_train"]))
EstimatorFactory.register("ensemble_entropy", lambda m, **c: EnsembleEntropyEstimator(m, c["X_train"], c["y_train"]))
EstimatorFactory.register("conformal", lambda m, **c: ConformalEstimator(m, c["X_cal"], c["y_cal"]))
