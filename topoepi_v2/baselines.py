"""Standard baselines on the identical features and folds, each tuned by patient-grouped inner CV."""
import warnings

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC

warnings.filterwarnings("ignore")


def _grid(name, seed):
    if name == "logreg":
        return LogisticRegression(max_iter=5000, class_weight="balanced"), {"C": [0.01, 0.1, 1.0, 10.0]}
    if name == "random_forest":
        return (RandomForestClassifier(n_estimators=500, class_weight="balanced", random_state=seed, n_jobs=1),
                {"max_features": ["sqrt", 0.3], "min_samples_leaf": [1, 5]})
    if name == "xgboost":
        from xgboost import XGBClassifier
        return (XGBClassifier(n_estimators=300, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                              random_state=seed, n_jobs=1, eval_metric="logloss", verbosity=0),
                {"max_depth": [2, 4], "reg_lambda": [1.0, 10.0]})
    if name == "svm_rbf":
        return (SVC(probability=True, class_weight="balanced", random_state=seed),
                {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.001]})
    if name == "mlp":
        return (MLPClassifier(hidden_layer_sizes=(64,), max_iter=2000, early_stopping=True, random_state=seed),
                {"alpha": [1e-4, 1e-2, 1.0]})
    raise ValueError(name)


def fit_baseline(name, X, y, groups, seed=0, inner_folds=3):
    est, grid = _grid(name, seed)
    n_groups = len(np.unique(groups))
    gs = GridSearchCV(est, grid, scoring="roc_auc", cv=GroupKFold(n_splits=min(inner_folds, n_groups)),
                      n_jobs=1, refit=True)
    gs.fit(X, y, groups=groups)
    return gs.best_estimator_, gs.best_params_
