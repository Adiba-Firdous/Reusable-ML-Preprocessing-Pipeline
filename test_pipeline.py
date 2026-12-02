import numpy as np
import pandas as pd
import pytest

from reusable_preprocessing import build_preprocessing_pipeline


def test_pipeline_fits_and_transforms_mixed_data():
    X = pd.DataFrame({
        "age": [22, np.nan, 35, 40, 28],
        "fare": [7.2, 8.1, 20.0, 30.0, 12.5],
        "sex": ["Male", "female", "female", "male", "Female"],
        "port": ["S", "C", "S", None, "Q"],
    })
    pipeline = build_preprocessing_pipeline(X)
    transformed = pipeline.transform(X)
    assert transformed.shape[0] == len(X)
    assert transformed.shape[1] >= 4
    assert np.isfinite(transformed).all()


def test_pipeline_handles_unseen_categories():
    X_train = pd.DataFrame({"age": [20, 30, 40], "city": ["Pune", "Mumbai", "Pune"]})
    pipeline = build_preprocessing_pipeline(X_train)
    result = pipeline.transform(pd.DataFrame({"age": [25], "city": ["Nagpur"]}))
    assert result.shape[0] == 1
    assert np.isfinite(result).all()


def test_pipeline_rejects_unknown_feature_names():
    X = pd.DataFrame({"age": [20, 30], "city": ["Pune", "Mumbai"]})
    with pytest.raises(ValueError, match="not found"):
        build_preprocessing_pipeline(X, ["height"], ["city"])


def test_pipeline_rejects_unassigned_columns():
    X = pd.DataFrame({"age": [20, 30], "city": ["Pune", "Mumbai"], "score": [1, 2]})
    with pytest.raises(ValueError, match="Unassigned"):
        build_preprocessing_pipeline(X, ["age"], ["city"])


def test_pipeline_rejects_non_dataframe():
    with pytest.raises(TypeError):
        build_preprocessing_pipeline([[1, "a"], [2, "b"]])
