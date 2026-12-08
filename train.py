"""
train.py
Train one model on the training split, evaluate it once on the held-out
test split, and save the fitted pipeline for the demo.

Examples:
    python train.py                                  # tuned XGBoost (default)
    python train.py --model logreg                   # Elastic Net logistic regression
    python train.py --model xgboost --param max_depth=4 --param n_estimators=500
    python train.py --threshold 0.3                  # lower threshold -> higher recall
"""

import argparse
import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score

from heart_model import RANDOM_STATE, load_data, make_model, make_pipeline, split_data


def parse_params(pairs):
    """Turn ['max_depth=4', 'learning_rate=0.05'] into a dict with numbers."""
    params = {}
    for pair in pairs or []:
        key, _, value = pair.partition("=")
        if not value:
            raise SystemExit(f"--param must look like name=value, got '{pair}'")
        for cast in (int, float):
            try:
                value = cast(value)
                break
            except ValueError:
                pass
        params[key] = value
    return params


def bootstrap_auc(y_true, proba, n=1000, seed=RANDOM_STATE):
    """95% confidence interval for test ROC-AUC by resampling test patients.
    Shows how much the score could change with a different test set."""
    rng = np.random.default_rng(seed)
    y_true, proba = np.asarray(y_true), np.asarray(proba)
    scores = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(roc_auc_score(y_true[idx], proba[idx]))
    return np.percentile(scores, [2.5, 97.5])


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate the heart disease model.")
    parser.add_argument("--model", default="xgboost",
                        choices=["xgboost", "random_forest", "logreg"])
    parser.add_argument("--param", action="append",
                        help="override a model parameter, e.g. --param max_depth=4")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="probability above which a patient is flagged (default 0.5)")
    parser.add_argument("--data", default="heart_disease_uci.csv")
    parser.add_argument("--out", default="models/heart_model.joblib")
    args = parser.parse_args()

    if not 0 < args.threshold < 1:
        raise SystemExit("--threshold must be between 0 and 1")

    # 1. Data and the same 80/20 stratified split as the notebook
    X, y = load_data(args.data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"Train: {len(X_train)} patients | Test: {len(X_test)} patients")

    params = parse_params(args.param)
    try:
        pipeline = make_pipeline(make_model(args.model, **params))
    except TypeError as err:  # e.g. a misspelled parameter name
        raise SystemExit(f"Invalid parameter for {args.model}: {err}")
    except ImportError:
        raise SystemExit("xgboost is not installed. Install it (pip install xgboost) "
                         "or use --model random_forest / --model logreg.")

    # 2. Cross-validation on the training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_auc = cross_val_score(pipeline, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"\nModel: {args.model}  params: {params or 'notebook defaults'}")
    print(f"5-fold CV ROC-AUC: {cv_auc.mean():.3f} (+/- {cv_auc.std():.3f})")

    # 3. Fit on the full training set, evaluate once on the test set
    pipeline.fit(X_train, y_train)
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= args.threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    low, high = bootstrap_auc(y_test, proba)

    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred, zero_division=0),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    print(f"\nTest set results (threshold {args.threshold}):")
    for k, v in metrics.items():
        print(f"  {k:<10} {v:.3f}")
    print(f"  ROC-AUC 95% bootstrap interval: {low:.3f} - {high:.3f}")
    print(f"  Confusion matrix: TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  -> missed {fn} of {fn + tp} diseased patients, "
          f"falsely flagged {fp} of {fp + tn} healthy patients")

    # 4. Threshold analysis: trade-off between missed patients and false alarms
    print("\nThreshold analysis (test set):")
    rows = []
    for t in [0.2, 0.3, 0.4, 0.5, 0.6, 0.7]:
        p = (proba >= t).astype(int)
        _, fp_t, fn_t, _ = confusion_matrix(y_test, p, labels=[0, 1]).ravel()
        rows.append({"threshold": t,
                     "recall": recall_score(y_test, p),
                     "precision": precision_score(y_test, p, zero_division=0),
                     "missed patients (FN)": fn_t,
                     "false alarms (FP)": fp_t})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 5. Fairness check by sex
    print("\nResults by sex (test set):")
    rows = []
    for group in ["Male", "Female"]:
        mask = (X_test["sex"] == group).values
        yt, yp = y_test.values[mask], pred[mask]
        g_tn, g_fp, g_fn, g_tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
        rows.append({"group": group, "patients": int(mask.sum()),
                     "diseased": int(yt.sum()),
                     "recall": g_tp / (g_tp + g_fn) if g_tp + g_fn else np.nan,
                     "false positive rate": g_fp / (g_fp + g_tn) if g_fp + g_tn else np.nan})
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    # 6. Save pipeline + information needed to use it correctly later
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "model_name": args.model,
        "params": params,
        "threshold": args.threshold,
        "test_metrics": {k: round(v, 3) for k, v in metrics.items()},
        "trained_on": str(date.today()),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, args.out)
    info = {k: v for k, v in bundle.items() if k != "pipeline"}
    print(f"\nSaved model to {args.out}")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
