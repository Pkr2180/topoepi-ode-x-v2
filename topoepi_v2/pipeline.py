"""Jobs run in worker processes: hyperparameter search, model folds, baseline folds, final fits."""
import copy
import time

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .baselines import fit_baseline
from .train import ensemble_proba, train_ensemble, train_one, predict_proba


# --------------------------------------------------------------------------- config helpers
def set_path(cfg, dotted, value):
    d = cfg
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d[k]
    d[keys[-1]] = value


def with_overrides(cfg, overrides):
    c = copy.deepcopy(cfg)
    for k, v in (overrides or {}).items():
        set_path(c, k, copy.deepcopy(v))
    return c


def branch_key(cfg):
    b = cfg["data"]["branches"]
    return (tuple(b["epi"]), tuple(b["clin"]))


# --------------------------------------------------------------------------- splitting
def outer_splits(y, groups, n_folds, seed):
    sgk = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return [(tr, te) for tr, te in sgk.split(np.zeros(len(y)), y, groups)]


def val_split(y, groups, frac, seed):
    """Patient-grouped, stratified train/validation split of a training set."""
    k = max(2, int(round(1 / frac)))
    sgk = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    tr, va = next(sgk.split(np.zeros(len(y)), y, groups))
    return tr, va


def subset(D, idx):
    return {"Xe": D["Xe"][idx], "Xc": D["Xc"][idx], "y": D["y"][idx], "groups": D["groups"][idx]}


def fit_models(cfg, D_train, seed, seeds=None):
    tr, va = val_split(D_train["y"], D_train["groups"], cfg["cv"]["inner_val_fraction"], seed)
    return train_ensemble(cfg, subset(D_train, tr), subset(D_train, va), seeds)


# --------------------------------------------------------------------------- jobs
def job_search(args):
    """Random search scored by patient-grouped inner CV AUROC (single seed per trial)."""
    cfg, D_train, tag, seed = args
    t0 = time.time()
    sc = cfg["search"]
    rng = np.random.default_rng(seed)
    space = sc["space"]
    trials = [{}]  # trial 0 = the defaults in config.yaml
    for _ in range(int(sc["n_trials"]) - 1):
        trials.append({k: copy.deepcopy(v[rng.integers(len(v))]) for k, v in space.items()})
    inner = outer_splits(D_train["y"], D_train["groups"], int(sc["inner_folds"]), seed + 1)
    scores = []
    for t in trials:
        c = with_overrides(cfg, t)
        aucs = []
        for tr, te in inner:
            Dtr = subset(D_train, tr)
            m = fit_models(c, Dtr, seed, seeds=[c["train"]["seeds"][0]])
            p = ensemble_proba(m, D_train["Xe"][te], D_train["Xc"][te])
            aucs.append(roc_auc_score(D_train["y"][te], p) if len(np.unique(D_train["y"][te])) == 2 else np.nan)
        scores.append(float(np.nanmean(aucs)))
    best = int(np.nanargmax(scores))
    return {"tag": tag, "best": trials[best], "best_score": scores[best],
            "trials": [{"overrides": t, "inner_auroc": s} for t, s in zip(trials, scores)],
            "seconds": time.time() - t0}


def _permute_epi_auc(models, Xe, Xc, y, reps, seed):
    if Xe.shape[1] == 0 or len(np.unique(y)) < 2:
        return None
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(reps):
        perm = rng.permutation(len(y))
        out.append(roc_auc_score(y, ensemble_proba(models, Xe[perm], Xc)))
    return out


def job_model_fold(args):
    cfg, D, tr, te, tag, seed, perm_reps = args
    t0 = time.time()
    Dtr = subset(D, tr)
    models = fit_models(cfg, Dtr, seed)
    p = ensemble_proba(models, D["Xe"][te], D["Xc"][te])
    perm = _permute_epi_auc(models, D["Xe"][te], D["Xc"][te], D["y"][te], perm_reps, seed) if perm_reps else None
    return {"tag": tag, "test_idx": te, "proba": p, "perm_auc": perm,
            "best_epochs": [int(m.best_epoch) for m in models], "seconds": time.time() - t0}


def job_baseline_fold(args):
    name, D, tr, te, tag, seed, inner_folds = args
    t0 = time.time()
    X = np.hstack([D["Xe"], D["Xc"]])
    est, params = fit_baseline(name, X[tr], D["y"][tr], D["groups"][tr], seed, inner_folds)
    return {"tag": tag, "test_idx": te, "proba": est.predict_proba(X[te])[:, 1], "params": params,
            "seconds": time.time() - t0}


def job_final_model(args):
    """Fit on the whole development cohort, predict every external cohort."""
    cfg, D, externals, tag, seed, perm_reps = args
    t0 = time.time()
    models = fit_models(cfg, D, seed)
    preds, perms = {}, {}
    for name, E in externals.items():
        preds[name] = ensemble_proba(models, E["Xe"], E["Xc"])
        perms[name] = _permute_epi_auc(models, E["Xe"], E["Xc"], E["y"], perm_reps, seed) if perm_reps else None
    return {"tag": tag, "proba": preds, "perm_auc": perms, "seconds": time.time() - t0}


def job_final_baseline(args):
    name, D, externals, tag, seed, inner_folds = args
    t0 = time.time()
    X = np.hstack([D["Xe"], D["Xc"]])
    est, params = fit_baseline(name, X, D["y"], D["groups"], seed, inner_folds)
    preds = {n: est.predict_proba(np.hstack([E["Xe"], E["Xc"]]))[:, 1] for n, E in externals.items()}
    return {"tag": tag, "proba": preds, "params": params, "seconds": time.time() - t0}
