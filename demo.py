import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

from wrappers import ClassifierWrapper, TemperatureScaling
from factory import EstimatorFactory
import metrics as M

X, y = load_digits(return_X_y=True)
X_tr, X_rest, y_tr, y_rest = train_test_split(X, y, test_size=0.5, stratify=y, random_state=42)
X_cal, X_te, y_cal, y_te = train_test_split(X_rest, y_rest, test_size=0.6, stratify=y_rest, random_state=42)

model = ClassifierWrapper(GaussianNB()).fit(X_tr, y_tr)
calibrated = TemperatureScaling(model).fit_temperature(X_cal, y_cal)
y_idx = np.searchsorted(model.classes_, y_te)

res = {"sizes": [len(X_tr), len(X_cal), len(X_te)], "T": float(calibrated.T), "calib": {}, "unc": {}, "curves": {}}
for tag, m in [("до калибровки", model), ("после калибровки", calibrated)]:
    p = m.predict_proba(X_te)
    res["calib"][tag] = dict(acc=float((p.argmax(1) == y_idx).mean()), ece=M.ece(p, y_idx),
                             brier=M.brier(p, y_idx), nll=M.nll(p, y_idx))

ctx = dict(X_train=X_tr, y_train=y_tr, X_cal=X_cal, y_cal=y_cal)
correct = calibrated.predict_proba(X_te).argmax(1) == y_idx
for name in EstimatorFactory.names():
    est = EstimatorFactory.create(name, calibrated, **ctx)
    u = est.estimate(X_te)
    res["unc"][name] = dict(auroc=M.auroc_error(u, ~correct),
                            acc80=M.accuracy_at_coverage(u, correct, 0.8),
                            acc90=M.accuracy_at_coverage(u, correct, 0.9))
    g, a = M.rejection_curve(u, correct)
    res["curves"][name] = a.tolist()
    res["grid"] = g.tolist()
    if name == "conformal":
        S = est.prediction_sets(X_te)
        res["conf_cov"] = float(S[np.arange(len(y_idx)), y_idx].mean())
        res["conf_size"] = float(S.sum(1).mean())
    if name == "ensemble_mi":
        t, al, ep = est.decompose(X_te)
        res["decomp"] = dict(total=float(t.mean()), alea=float(al.mean()), epi=float(ep.mean()),
                             epi_wrong=float(ep[~correct].mean()), epi_right=float(ep[correct].mean()))
res["acc_cal"] = float(correct.mean())
json.dump(res, open("results.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
