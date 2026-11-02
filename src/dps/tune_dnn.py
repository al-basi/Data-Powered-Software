"""Hyperparameter search for the task 9 network.

The search is saved in results/optuna_task9.db, which notebook 09 reads, so nothing
here needs to be re-run. To recreate it from scratch, start one or more processes that
share the search, each with its own --worker (about 30 min of trial time in total;
with three processes in parallel, about 12 min):

    PYTHONPATH=src .venv/bin/python -m dps.tune_dnn --trials 120 --worker 0
    PYTHONPATH=src .venv/bin/python -m dps.tune_dnn --trials 120 --worker 1
    PYTHONPATH=src .venv/bin/python -m dps.tune_dnn --trials 120 --worker 2

torch is pinned in requirements.txt. On Linux, plain PyPI installs the large CUDA
build; the CPU build is enough here:
    pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu

Tuning only ever sees the training years 2015-2017; the 2018 test year is not
loaded. An interrupted search resumes when the same command is run again.

Each configuration is scored on two expanding folds, the same as in task 4
(fit 2015 -> validate 2016, fit 2015-16 -> validate 2017). Besides the network
itself, the search chooses
- the inputs: all 86 features from notebook 03b, the 20 selected in 04a, or 6 PLS
  components (04b). PLS uses the price, so it is refitted inside every fold;
- the base: none, or a naive forecast known at 12:00 the day before, which the
  network then corrects (it predicts the price minus the base).
"""
import argparse
import time

import numpy as np
import optuna
import pandas as pd
import torch

from dps import config
from dps.dnn import DNN
from dps.reduction import PLSComponents


FOLDS = [("2016-01-01", "2017-01-01"),          # (val start, val end), fit on everything before
         ("2017-01-01", "2018-01-01")]
REFIT_ES_START = "2017-10-01"   # final refit: train up to here, early-stop on 2017 Q4
N_PLS = 6                       # number of PLS components chosen in 04b
WARMUP_EPOCHS = 20              # no pruning in the first epochs of either fold
STUDY = "dnn_v3"
STORAGE = f"sqlite:///{config.PROJECT_ROOT / 'results' / 'optuna_task9.db'}"


def _t(s):
    return pd.Timestamp(s, tz="UTC")


def load(split="train"):
    X = pd.read_parquet(config.PROCESSED_DIR / f"X_{split}.parquet")
    y = pd.read_parquet(config.PROCESSED_DIR / f"y_{split}.parquet")[config.TARGET]
    return X, y


def selected_columns():
    return list(pd.read_parquet(config.PROCESSED_DIR / "X_train_selected.parquet").columns)


def raw_price():
    """The price in EUR/MWh for every hour, from the raw file (equal to the target)."""
    raw = pd.read_csv(config.ENERGY_CSV, usecols=["time", config.TARGET])
    return pd.Series(raw[config.TARGET].to_numpy(),
                     index=pd.to_datetime(raw["time"], utc=True)).sort_index()


def naive_bases(index):
    """Naive forecasts known at 12:00 the day before, in EUR/MWh, on the given hours.
    The same hour 24 h earlier is not known yet when the bids close (notebook 01)."""
    p = raw_price()
    lag48, lag168 = p.shift(freq="48h"), p.shift(freq="168h")
    bases = {"2 days ago": lag48, "1 week ago": lag168, "mean of both": (lag48 + lag168) / 2}
    return pd.DataFrame({k: v.reindex(index) for k, v in bases.items()})


def make_inputs(kind, X_fit, y_fit, selected=None):
    """Returns a function that turns feature rows into the network's inputs. PLS is
    fitted on the fitting rows' price only, so no other rows shape the components."""
    if kind == "all":
        return lambda X: X
    if kind == "selected":
        return lambda X: X[selected]
    pls = PLSComponents(N_PLS).fit(X_fit, y_fit)
    return pls.transform


def split(X, y, val_start, val_end=None):
    is_fit = X.index < _t(val_start)
    is_val = ~is_fit if val_end is None else (~is_fit) & (X.index < _t(val_end))
    return X[is_fit], y[is_fit], X[is_val], y[is_val]


def search_space(trial):
    return dict(
        inputs=trial.suggest_categorical("inputs", ["all", "selected", "pls"]),
        base=trial.suggest_categorical("base", ["none", "1 week ago", "mean of both"]),
        n_layers=trial.suggest_int("n_layers", 2, 5),
        width=trial.suggest_int("width", 32, 512, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
        lr=trial.suggest_float("lr", 1e-4, 3e-2, log=True),
        weight_decay=trial.suggest_float("weight_decay", 1e-6, 1e-1, log=True),
        batch_size=trial.suggest_categorical("batch_size", [64, 128, 256, 512, 1024]),
        batch_norm=trial.suggest_categorical("batch_norm", [False, True]),
        linear_skip=trial.suggest_categorical("linear_skip", [False, True]),
    )


def network_params(params):
    return {k: v for k, v in params.items() if k not in ("inputs", "base")}


def fit_once(params, X_fit, y_fit, X_val, y_val, bases, selected, seed=config.RANDOM_STATE,
             on_epoch=None):
    """Fit one network, early-stopped on (X_val, y_val). Returns the model and a function
    X -> predicted price in EUR/MWh (bases must cover the rows it is called on)."""
    to_inputs = make_inputs(params["inputs"], X_fit, y_fit, selected)
    base = None if params["base"] == "none" else bases[params["base"]]
    kw = {} if base is None else dict(base=base.loc[y_fit.index], base_val=base.loc[y_val.index])
    m = DNN(**network_params(params), seed=seed).fit(to_inputs(X_fit), y_fit, to_inputs(X_val), y_val,
                                                     on_epoch=on_epoch, **kw)

    def predict(X):
        return m.predict(to_inputs(X), base=None if base is None else base.loc[X.index])

    return m, predict


def cv_score(params, X, y, bases, selected, seed=config.RANDOM_STATE, on_epoch=None):
    """Mean validation RMSE (EUR/MWh) over the folds, the per-fold RMSEs, best epochs
    and the number of weights."""
    rmses, epochs = [], []
    for k, (start, end) in enumerate(FOLDS):
        Xa, ya, Xb, yb = split(X, y, start, end)
        cb = None if on_epoch is None else (lambda e, score, k=k: on_epoch(k, e, score))
        m, _ = fit_once(params, Xa, ya, Xb, yb, bases, selected, seed, cb)
        rmses.append(m.val_rmse())
        epochs.append(m.best_epoch)
    return float(np.mean(rmses)), rmses, epochs, m.n_params()


def make_objective():
    X, y = load("train")
    bases, selected = naive_bases(X.index), selected_columns()

    def objective(trial):
        params = search_space(trial)

        def on_epoch(fold, epoch, best_rmse):
            # the best validation RMSE so far in EUR/MWh, so trials with different bases (and so
            # different target scales) are compared fairly. One step per epoch, numbered on from
            # fold to fold so the pruner compares trials at the same point; no pruning in the
            # first epochs of either fold
            step = fold * 1000 + epoch
            trial.report(best_rmse, step)
            if epoch >= WARMUP_EPOCHS and trial.should_prune():
                raise optuna.TrialPruned()

        t0 = time.perf_counter()
        score, rmses, epochs, n = cv_score(params, X, y, bases, selected, on_epoch=on_epoch)
        for k, (r, e) in enumerate(zip(rmses, epochs)):
            trial.set_user_attr(f"val_rmse_fold{k}", round(r, 4))
            trial.set_user_attr(f"best_epoch_fold{k}", e)
        trial.set_user_attr("n_params", n)
        trial.set_user_attr("fit_s", round(time.perf_counter() - t0, 2))
        return score

    return objective


def study(create=False, worker=0):
    """worker: index of a parallel search process. Each gets its own sampler seed,
    otherwise all workers would propose the same random start-up trials."""
    if not create:
        return optuna.load_study(study_name=STUDY, storage=STORAGE)
    sampler = optuna.samplers.TPESampler(seed=config.RANDOM_STATE + worker, n_startup_trials=25)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=15)
    return optuna.create_study(study_name=STUDY, storage=STORAGE, direction="minimize",
                               sampler=sampler, pruner=pruner, load_if_exists=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120, help="total trials in the study")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--worker", type=int, default=0, help="index when several processes share a search")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    (config.PROJECT_ROOT / "results").mkdir(exist_ok=True)
    s = study(create=True, worker=args.worker)
    s.optimize(make_objective(),
               callbacks=[optuna.study.MaxTrialsCallback(
                   args.trials, states=(optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED))])
    print("best value:", s.best_value)
    print("best params:", s.best_params)
