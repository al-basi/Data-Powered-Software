"""Quick checks of whether a feature helps, for tasks 3 and 4."""
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline

from dps import config

MODELS = {
    "linear":   lambda: LinearRegression(),
    "boosting": lambda: GradientBoostingRegressor(random_state=config.RANDOM_STATE),
    "knn":      lambda: KNeighborsRegressor(n_neighbors=10),
}


def correlations(frame, target, cols):
    return frame[cols].corrwith(target).round(3).to_frame("r with price")


def year_folds(index, val_years=(2016, 2017)):
    years = index.year
    return [(years < v, years == v) for v in val_years]


def _fold_errors(X, y, cols, model_name, fit, val, reducer=None):
    model = MODELS[model_name]()
    if reducer is not None:
        model = make_pipeline(reducer(), model)
    model.fit(X.loc[fit, cols], y[fit])
    return y[val] - model.predict(X.loc[val, cols])


def _errors(X, y, colsets, models, folds, n_jobs, reducers=None):
    reducers = reducers or {}
    jobs = [(m, key, fold) for m in models for key in colsets for fold in folds]
    out = Parallel(n_jobs=n_jobs)(delayed(_fold_errors)(X, y, colsets[key], m, *fold, reducers.get(key))
                                  for m, key, fold in jobs)
    errors = {}
    for (m, key, _), e in zip(jobs, out):
        errors.setdefault((m, key), []).append(e)
    return {k: pd.concat(v) for k, v in errors.items()}


def _rmse(errors):
    return float(np.sqrt((errors ** 2).mean()))


def _monthly_rmse(errors):
    return (errors ** 2).groupby([errors.index.year, errors.index.month]).mean() ** 0.5


def _check(X, groups, models):
    missing = [c for cols in groups.values() for c in cols if c not in X.columns]
    assert not missing, f"not in X: {missing}"
    unknown = [m for m in models if m not in MODELS]
    assert not unknown, f"unknown model: {unknown}, choose from {list(MODELS)}"


def _gain(e_with, e_without):
    row = {"gain": _rmse(e_without) - _rmse(e_with)}
    for year in sorted(set(e_with.index.year)):
        row[str(year)] = _rmse(e_without[e_without.index.year == year]) - _rmse(e_with[e_with.index.year == year])
    row = {k: round(v, 2) + 0.0 for k, v in row.items()}   # + 0.0 turns -0.0 into 0.0
    helped = _monthly_rmse(e_without) > _monthly_rmse(e_with)
    row["months helped"] = f"{helped.sum()}/{len(helped)}"
    return row


def _table(rows, models):
    table = pd.DataFrame(rows).set_index(["feature", "model"]).unstack("model")
    table.columns = table.columns.swaplevel()
    metrics = [c for c in rows[0] if c not in ("feature", "model")]
    return table[[(m, k) for m in models for k in metrics]]


def drop_one(X, y, candidates, models=None, folds=None, n_jobs=-1):
    models = models or list(MODELS)
    _check(X, candidates, models)
    folds = folds or year_folds(X.index)
    full = list(X.columns)
    colsets = {"__all__": full, **{name: [c for c in full if c not in cols] for name, cols in candidates.items()}}
    errors = _errors(X, y, colsets, models, folds, n_jobs)
    rows = [{"feature": name, "model": m, **_gain(e_with=errors[m, "__all__"], e_without=errors[m, name])}
            for m in models for name in candidates]
    return _table(rows, models)


def compare_sets(X, y, sets, models=None, folds=None, n_jobs=-1, reducers=None):
    """Validation RMSE of whole feature sets, for example all features against a selection."""
    models = models or list(MODELS)
    _check(X, sets, models)
    unknown = [k for k in (reducers or {}) if k not in sets]
    assert not unknown, f"reducer for a set that does not exist: {unknown}"
    folds = folds or year_folds(X.index)
    errors = _errors(X, y, sets, models, folds, n_jobs, reducers)
    rows = []
    for m in models:
        for name in sets:
            e = errors[m, name]
            row = {"set": name, "model": m, "columns": len(sets[name]), "RMSE": _rmse(e)}
            row.update({str(yr): _rmse(e[e.index.year == yr]) for yr in sorted(set(e.index.year))})
            rows.append(row)
    table = pd.DataFrame(rows).set_index(["model", "set"]).round(2)
    return table


def add_one(X, y, candidates, base, models=None, folds=None, n_jobs=-1):
    models = models or list(MODELS)
    _check(X, {**candidates, "base": base}, models)
    folds = folds or year_folds(X.index)
    colsets = {"__base__": base, **{name: base + [c for c in cols if c not in base] for name, cols in candidates.items()}}
    errors = _errors(X, y, colsets, models, folds, n_jobs)
    rows = [{"feature": name, "model": m, **_gain(e_with=errors[m, name], e_without=errors[m, "__base__"])}
            for m in models for name in candidates]
    return _table(rows, models)
