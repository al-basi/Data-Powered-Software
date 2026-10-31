"""Shared evaluation for assignment 3.

Every model in tasks 5, 7 and 9 is scored with the same metrics and timed the same
way, so that tasks 6, 8 and 10 compare like with like. Usage:

    model, fit_s = evaluate.timed(model.fit, X_train, y_train)
    pred_s       = evaluate.predict_time(model.predict, X_test)
    scores       = evaluate.regression_metrics(y_test, model.predict(X_test))
    evaluate.record("ridge", "task5", scores, fit_s, pred_s, n_params=X_train.shape[1] + 1)
"""
import os
import platform
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn import metrics as skm

from dps import config


RESULTS_DIR = config.PROJECT_ROOT / "results"


def regression_metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    return {"MAE":  float(skm.mean_absolute_error(y_true, y_pred)),
            "RMSE": float(np.sqrt(skm.mean_squared_error(y_true, y_pred))),
            "R2":   float(skm.r2_score(y_true, y_pred))}


def classification_metrics(y_true, y_pred, y_score=None):
    """y_score is the predicted probability of the positive class, needed for ROC AUC."""
    y_true, y_pred = np.asarray(y_true).ravel(), np.asarray(y_pred).ravel()
    out = {"accuracy":          float(skm.accuracy_score(y_true, y_pred)),
           "balanced_accuracy": float(skm.balanced_accuracy_score(y_true, y_pred)),
           "F1":                float(skm.f1_score(y_true, y_pred))}
    if y_score is not None:
        out["ROC_AUC"] = float(skm.roc_auc_score(y_true, np.asarray(y_score).ravel()))
    return out


def timed(fn, *args, **kwargs):
    """Run fn once and return (result, wall-clock seconds)."""
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    return result, time.perf_counter() - t0


def predict_time(predict_fn, X, repeats=5):
    """Median wall-clock seconds for one prediction pass over X.

    The median over several passes, because a single pass also measures whatever
    else the machine happened to be doing. One warm-up pass is not counted.
    """
    predict_fn(X)
    times = [timed(predict_fn, X)[1] for _ in range(repeats)]
    return float(np.median(times))


def hardware():
    """What the timings were measured on. Times are only comparable on the same machine."""
    info = {"platform": platform.platform(), "cpu_count": os.cpu_count(),
            "python": platform.python_version()}
    try:
        import torch
        info["torch_threads"] = torch.get_num_threads()
    except ImportError:
        pass
    return info


def record(model, task, scores, fit_s, predict_s, n_params=None, n_test=None, **extra):
    """Save one model's result as results/<task>_<model>.json and return it.

    One file per model, so re-running a notebook overwrites its own result instead
    of adding a duplicate, and nobody edits the same file as someone else.
    """
    row = {"model": model, "task": task, **scores,
           "fit_s": round(fit_s, 3), "predict_s": round(predict_s, 4),
           "n_params": n_params, "n_test": n_test,
           "machine": f"{platform.node()} ({os.cpu_count()} cores)",
           "when": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"), **extra}
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    pd.Series(row).to_json(RESULTS_DIR / f"{task}_{model}.json", indent=1)
    return row


def load_results():
    """All saved results as one table, for the comparisons in tasks 6, 8 and 10."""
    rows = [pd.read_json(p, typ="series") for p in sorted(RESULTS_DIR.glob("*.json"))]
    return pd.DataFrame(rows).set_index("model") if rows else pd.DataFrame()
