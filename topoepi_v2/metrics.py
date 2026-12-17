"""Metrics, patient-clustered bootstrap CIs and paired comparisons."""
import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score, f1_score, log_loss,
                             roc_auc_score, roc_curve)


def ece(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def youden_threshold(p, y):
    fpr, tpr, thr = roc_curve(y, p)
    j = np.argmax(tpr - fpr)
    return float(min(max(thr[j], 1e-6), 1 - 1e-6))


def point_metrics(p, y, thr=0.5, bins=10):
    p = np.clip(np.asarray(p, float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, int)
    pred = (p >= thr).astype(int)
    two = len(np.unique(y)) == 2
    tp = ((pred == 1) & (y == 1)).sum(); tn = ((pred == 0) & (y == 0)).sum()
    return {
        "AUROC": float(roc_auc_score(y, p)) if two else float("nan"),
        "AUPRC": float(average_precision_score(y, p)) if two else float("nan"),
        "Brier": float(np.mean((p - y) ** 2)),
        "ECE": ece(p, y, bins),
        "NLL": float(log_loss(y, p, labels=[0, 1])),
        "BalancedAcc": float(balanced_accuracy_score(y, pred)) if two else float("nan"),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "Sensitivity": float(tp / max((y == 1).sum(), 1)),
        "Specificity": float(tn / max((y == 0).sum(), 1)),
        "n": int(len(y)), "n_pos": int(y.sum()), "threshold": float(thr),
    }


def _patient_draws(groups, n_boot, rng):
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    for _ in range(n_boot):
        pick = rng.choice(ug, size=len(ug), replace=True)
        yield np.concatenate([pos[g] for g in pick])


def bootstrap_ci(p, y, groups, thr, n_boot=2000, seed=0, bins=10,
                 keys=("AUROC", "AUPRC", "Brier", "ECE", "BalancedAcc", "F1")):
    rng = np.random.default_rng(seed)
    vals = {k: [] for k in keys}
    for idx in _patient_draws(np.asarray(groups), n_boot, rng):
        if len(np.unique(y[idx])) < 2:
            continue
        m = point_metrics(p[idx], y[idx], thr, bins)
        for k in keys:
            vals[k].append(m[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) > 50 else [None, None]
            for k, v in vals.items()}


def paired_delta_auroc(p_a, p_b, y, groups, n_boot=2000, seed=0):
    """AUROC(a) - AUROC(b) with patient-clustered bootstrap CI and two-sided p."""
    rng = np.random.default_rng(seed)
    d0 = roc_auc_score(y, p_a) - roc_auc_score(y, p_b)
    ds = []
    for idx in _patient_draws(np.asarray(groups), n_boot, rng):
        if len(np.unique(y[idx])) < 2:
            continue
        ds.append(roc_auc_score(y[idx], p_a[idx]) - roc_auc_score(y[idx], p_b[idx]))
    ds = np.array(ds)
    if len(ds) < 50:
        return {"delta": float(d0), "ci": [None, None], "p": None, "n_boot_used": int(len(ds))}
    p = 2 * min((ds <= 0).mean(), (ds >= 0).mean())
    return {"delta": float(d0), "ci": [float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))],
            "p": float(min(1.0, p)), "n_boot_used": int(len(ds))}
