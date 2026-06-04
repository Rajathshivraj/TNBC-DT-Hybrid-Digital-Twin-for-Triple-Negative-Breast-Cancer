"""
ensemble.py
===========
ML ensemble with XGBoost, RF, GBM, SVM, LR + stacking.
Stratified K-fold CV with SMOTE on training fold only.
"""

import numpy as np
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    StackingClassifier,
)
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from xgboost import XGBClassifier

try:
    from imblearn.over_sampling import SMOTE
except ImportError:
    SMOTE = None

SEED = 42


def get_models(scale_pos_weight=2.5):
    """Get base models. scale_pos_weight = n_neg/n_pos."""
    xgb_params = dict(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="auc",
        random_state=SEED,
    )
    return {
        "XGBoost": XGBClassifier(**xgb_params),
        "RandomForest": RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            class_weight="balanced",
            random_state=SEED,
            n_jobs=-1,
        ),
        "GBM": GradientBoostingClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            random_state=SEED,
        ),
        "SVM": CalibratedClassifierCV(
            SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced", random_state=SEED),
            cv=5,
            method="sigmoid",
        ),
        "LR": LogisticRegression(
            C=0.1,
            class_weight="balanced",
            solver="saga",
            max_iter=1000,
            random_state=SEED,
        ),
    }


def evaluate_model(model, X, y, n_splits=5, n_bootstrap=100, seed=42):
    """Stratified K-fold CV + bootstrap CI. SMOTE on training fold only."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    fold_aucs = []
    all_probs = np.zeros(len(y))

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        n_pos = int(y_train.sum())
        if SMOTE and n_pos >= 2:
            k = min(5, n_pos - 1)
            smote = SMOTE(random_state=seed, k_neighbors=k)
            X_res, y_res = smote.fit_resample(X_train, y_train)
        else:
            X_res, y_res = X_train, y_train

        model.fit(X_res, y_res)
        probs = model.predict_proba(X_test)[:, 1]
        all_probs[test_idx] = probs
        fold_aucs.append(roc_auc_score(y_test, probs))

    bootstrap_aucs = []
    rng = np.random.RandomState(seed)
    for _ in range(n_bootstrap):
        idx = rng.choice(len(y), len(y), replace=True)
        if len(np.unique(y[idx])) < 2:
            continue
        bootstrap_aucs.append(roc_auc_score(y[idx], all_probs[idx]))

    brier = brier_score_loss(y, all_probs)
    preds = (all_probs >= 0.5).astype(int)
    cm = confusion_matrix(y, preds)
    if cm.size == 4:
        tn, fp, fn, tp = cm.ravel()
    else:
        tn = fp = fn = tp = 0
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    precision = precision_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)

    # ECE (Expected Calibration Error) - 10 bins
    n_bins = 10
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0
    for i in range(n_bins):
        in_bin = (all_probs >= bin_boundaries[i]) & (all_probs < bin_boundaries[i + 1])
        prop = in_bin.mean()
        if prop > 0:
            acc = (y[in_bin] == preds[in_bin]).mean()
            conf = all_probs[in_bin].mean()
            ece += prop * np.abs(acc - conf)

    return {
        "mean_auc": np.mean(fold_aucs),
        "std_auc": np.std(fold_aucs),
        "ci_lower": np.percentile(bootstrap_aucs, 2.5),
        "ci_upper": np.percentile(bootstrap_aucs, 97.5),
        "brier": brier,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)},
        "ece": float(ece),
        "oof_probs": all_probs,
    }
