"""Dimensionality reduction for task 4"""
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression


class PLSComponents(BaseEstimator, TransformerMixin):
    def __init__(self, n_components=5):
        self.n_components = n_components

    def fit(self, X, y):
        # scale=False (already standardised or bounded in 03b)
        self.pls_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, y)
        return self

    def transform(self, X):
        return self.pls_.transform(X)

    def get_feature_names_out(self, input_features=None):
        return [f"pls_{i + 1}" for i in range(self.n_components)]
