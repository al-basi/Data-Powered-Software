"""The MLP shared by tasks 7 and 8."""
from sklearn.neural_network import MLPRegressor


class BootstrapMLP(MLPRegressor):
    """MLPRegressor whose fit() takes no sample weights.

    BaggingRegressor passes a bootstrap sample to a model that accepts sample weights as
    weights (how often each row was drawn) instead of as copied rows. With MLPRegressor that
    can fail: a small last minibatch may contain only rows that were not drawn, whose weights
    sum to zero. Without a sample_weight argument, bagging draws the sample by copying rows,
    which is the textbook procedure and gives the same model in expectation.
    """

    def fit(self, X, y):
        return super().fit(X, y)


def mlp(seed=None):
    """(64, 32) hidden units, L2 penalty 1e-3, early stopping on a 10 % hold-out of its own
    training rows; max_iter is only a safety cap. Deliberately not tuned: bagging is meant to
    fix the variance of a reasonable model, not to replace tuning."""
    return BootstrapMLP(hidden_layer_sizes=(64, 32), alpha=1e-3, early_stopping=True,
                        max_iter=500, random_state=seed)
