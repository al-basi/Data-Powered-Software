"""Hyperparameter search for the task 9 network.

Both studies are already saved in results/optuna_task9.db, which notebook 09 reads, so
nothing here needs to be re-run. To recreate them from scratch (about 30 min each on
one process; several processes can share one search, each with its own --worker):

    PYTHONPATH=src .venv/bin/python -m dps.tune_dnn --version 1 --trials 80
    PYTHONPATH=src .venv/bin/python -m dps.tune_dnn --version 2 --trials 80

torch is pinned in requirements.txt. On Linux, plain PyPI installs the large CUDA
build; the CPU build is enough here:
    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

Tuning only ever sees the training years 2015-2017; the 2018 test year is not
loaded. An interrupted search resumes when the same command is run again.

version 1 (first attempt): network predicts the price directly; fit 2015-16,
    validate 2017. Study dnn_regression.
version 2: network predicts the price minus the day-ahead price; two expanding
    validation folds (fit 2015 -> validate 2016, fit 2015-16 -> validate 2017);
    linear skip connection as an extra option. Study dnn_regression_v2.
"""
import argparse
import time

import numpy as np
import optuna
import pandas as pd
import torch

from dps import config
from dps.dnn import DNN


VAL_START = "2017-01-01"                                     # version 1
FOLDS     = [("2016-01-01", "2017-01-01"),                    # version 2: (val start, val end)
             ("2017-01-01", "2018-01-01")]
REFIT_ES_START = "2017-10-01"   # final refit: train up to here, early-stop on 2017 Q4
STORAGE = f"sqlite:///{config.PROJECT_ROOT / 'results' / 'optuna_task9.db'}"


def _t(s):
    return pd.Timestamp(s, tz="UTC")


def load_train(task):
    X = pd.read_parquet(config.PROCESSED_DIR / "X_train.parquet")
    y = pd.read_parquet(config.PROCESSED_DIR / "y_train.parquet")[config.TARGET]
    if task == "classification":
        y = to_classes(y, threshold(y))
    return X, y


def day_ahead_price():
    """The day-ahead price in EUR/MWh (the processed X holds it standardised)."""
    raw = pd.read_parquet(config.INTERIM_DIR / "merged_clean.parquet").set_index("time")
    return raw["price day ahead"]


def threshold(y_train):
    """Class boundary for the classification variant: the training median price.
    Only used if the group switches to classes; not used by notebook 09."""
    return float(y_train.median())


def to_classes(y, thr):
    return (y > thr).astype(int)


def tuning_split(X, y, val_start=VAL_START, val_end=None):
    is_fit = X.index < _t(val_start)
    is_val = ~is_fit if val_end is None else (~is_fit) & (X.index < _t(val_end))
    return X[is_fit], y[is_fit], X[is_val], y[is_val]


def search_space(trial, version=1):
    p = dict(
        n_layers=trial.suggest_int("n_layers", 2, 5),
        width=trial.suggest_int("width", 32, 512, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
        lr=trial.suggest_float("lr", 1e-4, 3e-2, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024]),
        batch_norm=trial.suggest_categorical("batch_norm", [False, True]),
    )
    if version == 2:
        p["linear_skip"] = trial.suggest_categorical("linear_skip", [False, True])
    return p


def cv_score(params, X, y, base=None, seed=config.RANDOM_STATE, on_epoch=None):
    """Version 2 score: mean validation RMSE (EUR/MWh) over the expanding folds.
    base=None scores the network predicting the price directly (version 1 target)."""
    rmses, epochs = [], []
    for k, (start, end) in enumerate(FOLDS):
        Xa, ya, Xb, yb = tuning_split(X, y, start, end)
        # fold k reports its epochs as steps k*1000 + epoch. Note: the pruner's 20-step warm-up
        # therefore only protects fold 0; in fold 1 a trial can be pruned from its first epoch
        # (17 of the 28 pruned trials in the saved study were). Kept as is so the code matches
        # the study that was run.
        cb = None if on_epoch is None else (lambda e, loss, k=k: on_epoch(k * 1000 + e, loss))
        kw = {} if base is None else dict(base=base.loc[ya.index], base_val=base.loc[yb.index])
        m = DNN(**params, seed=seed).fit(Xa, ya, Xb, yb, on_epoch=cb, **kw)
        rmses.append(m.val_rmse())
        epochs.append(m.best_epoch)
    return float(np.mean(rmses)), rmses, epochs, m.n_params()


def make_objective(task, version):
    X, y = load_train(task)

    if version == 1:
        Xa, ya, Xb, yb = tuning_split(X, y)

        def objective(trial):
            params = search_space(trial, 1)

            def on_epoch(epoch, val_loss):
                trial.report(val_loss, epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            t0 = time.perf_counter()
            model = DNN(**params, task=task, seed=config.RANDOM_STATE)
            model.fit(Xa, ya, Xb, yb, on_epoch=on_epoch)
            trial.set_user_attr("best_epoch", model.best_epoch)
            trial.set_user_attr("n_params", model.n_params())
            trial.set_user_attr("fit_s", round(time.perf_counter() - t0, 2))
            return model.best_val_loss

        return objective

    base = day_ahead_price()

    def objective(trial):
        params = search_space(trial, 2)

        def on_epoch(step, val_loss):
            trial.report(val_loss, step)
            if trial.should_prune():
                raise optuna.TrialPruned()

        t0 = time.perf_counter()
        score, rmses, epochs, n = cv_score(params, X, y, base, on_epoch=on_epoch)
        for k, (r, e) in enumerate(zip(rmses, epochs)):
            trial.set_user_attr(f"val_rmse_fold{k}", round(r, 4))
            trial.set_user_attr(f"best_epoch_fold{k}", e)
        trial.set_user_attr("n_params", n)
        trial.set_user_attr("fit_s", round(time.perf_counter() - t0, 2))
        return score

    return objective


def study(task, version=1, create=False, worker=0):
    """worker: index of a parallel search process. Each gets its own sampler seed,
    otherwise all workers would propose the same random start-up trials."""
    name = f"dnn_{task}" + ("_v2" if version == 2 else "")
    if not create:
        return optuna.load_study(study_name=name, storage=STORAGE)
    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE + worker, n_startup_trials=20)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15, n_warmup_steps=20)
    return optuna.create_study(study_name=name, storage=STORAGE, direction="minimize",
                               sampler=sampler, pruner=pruner, load_if_exists=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="regression", choices=["regression", "classification"])
    ap.add_argument("--version", type=int, default=2, choices=[1, 2])
    ap.add_argument("--trials", type=int, default=80, help="total trials in the study")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--worker", type=int, default=0, help="index when several processes share a search")
    args = ap.parse_args()
    if args.version == 2 and args.task != "regression":
        ap.error("version 2 (day-ahead residual) is defined for regression only")

    torch.set_num_threads(args.threads)
    (config.PROJECT_ROOT / "results").mkdir(exist_ok=True)
    s = study(args.task, args.version, create=True, worker=args.worker)
    s.optimize(make_objective(args.task, args.version),
               callbacks=[optuna.study.MaxTrialsCallback(
                   args.trials, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))])
    print("best value:", s.best_value)
    print("best params:", s.best_params)
