"""Factory for a fitted, reusable preprocessing pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .transformers import CategoricalCleaner, OutlierClipper


def build_preprocessing_pipeline(
    X,
    numeric_features=None,
    categorical_features=None,
    lower_quantile=0.01,
    upper_quantile=0.99,
):
    """Build and fit a preprocessing Pipeline on feature DataFrame X.

    The returned Pipeline is fitted immediately. Fit on training data only,
    then call transform() on validation/test/new data.
    """
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")
    if X.empty:
        raise ValueError("X must contain at least one row and one column.")
    if X.columns.duplicated().any():
        raise ValueError("X must not contain duplicate column names.")

    if numeric_features is None:
        numeric_features = X.select_dtypes(include="number").columns.tolist()
    else:
        numeric_features = list(numeric_features)

    if categorical_features is None:
        categorical_features = [c for c in X.columns if c not in numeric_features]
    else:
        categorical_features = list(categorical_features)

    selected = numeric_features + categorical_features
    if len(selected) != len(set(selected)):
        raise ValueError("A feature cannot be listed as both numeric and categorical.")
    missing = [c for c in selected if c not in X.columns]
    if missing:
        raise ValueError(f"Features not found in X: {missing}")
    if set(selected) != set(X.columns):
        unassigned = [c for c in X.columns if c not in selected]
        raise ValueError(f"Every column must be assigned to a feature group. Unassigned: {unassigned}")
    if not selected:
        raise ValueError("At least one feature is required.")

    numeric_pipeline = Pipeline([
        ("outlier_clipper", OutlierClipper(lower_quantile, upper_quantile)),
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipeline = Pipeline([
        ("cleaner", CategoricalCleaner()),
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    transformers = []
    if numeric_features:
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    fitted_pipeline = Pipeline([
        ("preprocessor", ColumnTransformer(
            transformers=transformers,
            remainder="drop",
            verbose_feature_names_out=True,
        ))
    ])
    fitted_pipeline.fit(X)
    return fitted_pipeline
