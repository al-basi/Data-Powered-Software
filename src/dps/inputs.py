"""The two input sets from task 4, for tasks 7 and 8.

- "selected": the 20 columns kept by the feature selection in notebook 04a.
- "pls": the PLS components from notebook 04b. PLS uses the price, so whenever a model is
  validated on part of the training years, the components are refitted on the fitting
  rows only (as notebook 04b prescribes). Fitted on all of 2015-2017, this gives exactly
  the saved X_train_pls / X_test_pls files.
"""
import pandas as pd

from dps import config
from dps.reduction import PLSComponents

SETS = ["selected", "pls"]


def selected_columns():
    return list(pd.read_parquet(config.PROCESSED_DIR / "X_train_selected.parquet").columns)


def n_pls():
    return pd.read_parquet(config.PROCESSED_DIR / "X_train_pls.parquet").shape[1]


def make_inputs(kind, X_fit, y_fit):
    """A function that turns rows of the 86 features from 03b into the given input set,
    fitted on (X_fit, y_fit) only."""
    if kind == "selected":
        cols = selected_columns()
        return lambda X: X[cols]
    if kind == "pls":
        pls = PLSComponents(n_pls()).fit(X_fit, y_fit)
        names = pls.get_feature_names_out()
        return lambda X: pd.DataFrame(pls.transform(X), index=X.index, columns=names)
    raise ValueError(f"unknown input set {kind!r}, choose from {SETS}")
