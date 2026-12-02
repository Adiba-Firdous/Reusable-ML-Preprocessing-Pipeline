"""Custom scikit-learn-compatible preprocessing transformers."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class CategoricalCleaner(BaseEstimator, TransformerMixin):
    """Trim whitespace, lowercase strings, and turn blank strings into NaN."""

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") else np.asarray(X).shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        check_is_fitted(self, "n_features_in_")
        if isinstance(X, pd.DataFrame):
            result = X.copy()
            for column in result.columns:
                if (pd.api.types.is_object_dtype(result[column])
                        or pd.api.types.is_string_dtype(result[column])):
                    result[column] = result[column].map(
                        lambda value: value.strip().lower()
                        if isinstance(value, str) else value
                    ).replace("", np.nan)
            return result

        array = np.asarray(X, dtype=object).copy()
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        for row in range(array.shape[0]):
            for col in range(array.shape[1]):
                value = array[row, col]
                if isinstance(value, str):
                    value = value.strip().lower()
                    array[row, col] = np.nan if value == "" else value
        return array


class OutlierClipper(BaseEstimator, TransformerMixin):
    """Clip numeric features to quantile bounds learned during fit."""

    def __init__(self, lower_quantile=0.01, upper_quantile=0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X, y=None):
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")
        values = np.asarray(X, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2:
            raise ValueError("X must be a 2D array or DataFrame.")
        self.n_features_in_ = values.shape[1]
        self.lower_bounds_ = np.nanquantile(values, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(values, self.upper_quantile, axis=0)
        if np.isnan(self.lower_bounds_).any() or np.isnan(self.upper_bounds_).any():
            raise ValueError("Each numeric feature must contain at least one non-missing value.")
        return self

    def transform(self, X):
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_"])
        values = np.asarray(X, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, received {values.shape[1]}."
            )
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)
