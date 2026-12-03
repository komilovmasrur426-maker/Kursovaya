import numpy as np
from sklearn.metrics import roc_auc_score


def ece(proba, y_idx, n_bins=10):
    conf = proba.max(axis=1)
    correct = proba.argmax(axis=1) == y_idx
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def brier(proba, y_idx):
    onehot = np.eye(proba.shape[1])[y_idx]
    return ((proba - onehot) ** 2).sum(axis=1).mean()


def nll(proba, y_idx):
    return -np.log(np.clip(proba[np.arange(len(y_idx)), y_idx], 1e-12, 1)).mean()


def auroc_error(unc, wrong):
    return roc_auc_score(wrong, unc)


def accuracy_at_coverage(unc, correct, coverage=0.8):
    k = int(round(coverage * len(unc)))
    keep = np.argsort(unc, kind="stable")[:k]
    return correct[keep].mean()


def rejection_curve(unc, correct, grid=np.linspace(0.3, 1.0, 15)):
    return grid, np.array([accuracy_at_coverage(unc, correct, c) for c in grid])
