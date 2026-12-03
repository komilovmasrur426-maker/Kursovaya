"""Общий слой эксперимента для графического интерфейса (app.py).

demo.py остаётся без изменений: здесь тот же сценарий, но с настраиваемыми
набором данных, моделью и параметрами оценщиков.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import metrics as M
from data_sources import BUILTIN, Dataset, load_builtin
from estimators import EnsembleEstimator
from estimators.gini import GiniEstimator
from factory import EstimatorFactory
from wrappers import ClassifierWrapper, TemperatureScaling

MODELS = {
    "Наивный Байес": lambda s: GaussianNB(),
    "Логистическая регрессия": lambda s: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    "Случайный лес": lambda s: RandomForestClassifier(n_estimators=100, random_state=s),
    "Дерево решений": lambda s: DecisionTreeClassifier(max_depth=6, random_state=s),
}

# Фиксированный порядок и подписи: цвет привязан к методу, а не к его месту в списке.
LABELS = {
    "ensemble_mi": "Ансамбль – эпистемическая (MI)",
    "ensemble_entropy": "Ансамбль – общая (энтропия)",
    "entropy": "Энтропия",
    "maxprob": "MaxProb",
    "margin": "Margin",
    "conformal": "Конформный",
    "gini": "Джини (новый метод)",
}

# Пример расширяемости: новый метод подключается одной строкой, фабрика не меняется.
EstimatorFactory.register("gini", lambda m, **c: GiniEstimator(m))
# Параметры из интерфейса передаются через контекст.
EstimatorFactory.register(
    "ensemble_mi",
    lambda m, **c: EnsembleEstimator(m, c["X_train"], c["y_train"], n_members=c.get("n_members", 15), seed=c.get("seed", 0)),
)


@dataclass
class Result:
    X_test: np.ndarray
    y_idx: np.ndarray
    classes: np.ndarray
    class_names: list
    images: np.ndarray | None
    image_cmap: str
    feature_names: list | None
    proba_raw: np.ndarray
    proba_cal: np.ndarray
    use_model: str
    T: float
    scores: dict = field(default_factory=dict)
    stats: dict = field(default_factory=dict)
    decomp: dict | None = None
    conf_sets: np.ndarray | None = None
    conf_cov: float | None = None
    alpha: float = 0.1

    @property
    def proba(self):
        return self.proba_cal if self.use_model == "cal" else self.proba_raw

    @property
    def pred(self):
        return self.proba.argmax(1)

    @property
    def correct(self):
        return self.pred == self.y_idx


def calib_metrics(proba, y_idx):
    return dict(acc=float((proba.argmax(1) == y_idx).mean()), ece=M.ece(proba, y_idx),
                brier=M.brier(proba, y_idx), nll=M.nll(proba, y_idx))


def reliability(proba, y_idx, n_bins=10):
    conf = proba.max(1)
    ok = proba.argmax(1) == y_idx
    edges = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            xs.append(conf[m].mean()); ys.append(ok[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)


def run(ds: Dataset, model_name, calibrate=True, estimators=None, n_members=15, alpha=0.1, seed=42):
    estimators = estimators or ["ensemble_mi", "entropy", "maxprob"]
    X, y = ds.X, ds.y
    ids = np.arange(len(y))
    tr, rest = train_test_split(ids, test_size=0.5, stratify=y, random_state=seed)
    cal_i, te = train_test_split(rest, test_size=0.6, stratify=y[rest], random_state=seed)
    X_tr, y_tr, X_cal, y_cal, X_te, y_te = X[tr], y[tr], X[cal_i], y[cal_i], X[te], y[te]

    model = ClassifierWrapper(MODELS[model_name](seed)).fit(X_tr, y_tr)
    cal = TemperatureScaling(model).fit_temperature(X_cal, y_cal)
    final = cal if calibrate else model
    y_idx = np.searchsorted(model.classes_, y_te)

    res = Result(
        X_test=X_te, y_idx=y_idx, classes=model.classes_,
        class_names=[ds.class_names[c] for c in model.classes_],
        images=ds.images[te] if ds.images is not None else None,
        image_cmap=ds.image_cmap, feature_names=ds.feature_names,
        proba_raw=model.predict_proba(X_te), proba_cal=cal.predict_proba(X_te),
        use_model="cal" if calibrate else "raw", T=float(cal.T), alpha=alpha,
    )
    res.stats = {"raw": calib_metrics(res.proba_raw, y_idx), "cal": calib_metrics(res.proba_cal, y_idx)}

    ctx = dict(X_train=X_tr, y_train=y_tr, X_cal=X_cal, y_cal=y_cal, n_members=n_members, seed=seed)
    correct = res.correct
    for name in estimators:
        est = EstimatorFactory.create(name, final, **ctx)
        u = est.estimate(X_te)
        wrong_both = correct.any() and (~correct).any()
        res.scores[name] = dict(
            u=u,
            auroc=M.auroc_error(u, ~correct) if wrong_both else float("nan"),
            acc80=M.accuracy_at_coverage(u, correct, 0.8),
            acc90=M.accuracy_at_coverage(u, correct, 0.9),
            curve=M.rejection_curve(u, correct),
        )
        if name == "conformal":
            est.alpha = alpha
            res.conf_sets = est.prediction_sets(X_te)
            res.conf_cov = float(res.conf_sets[np.arange(len(y_idx)), y_idx].mean())
        if name == "ensemble_mi":
            res.decomp = dict(zip(("total", "alea", "epi"), est.decompose(X_te)))
    return res
