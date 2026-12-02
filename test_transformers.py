import numpy as np
import pandas as pd
import pytest

from reusable_preprocessing import CategoricalCleaner, OutlierClipper


def test_categorical_cleaner_normalizes_and_handles_blanks():
    frame = pd.DataFrame({"city": ["  PUNE ", "Mumbai", "  "]})
    result = CategoricalCleaner().fit_transform(frame)
    assert result.loc[0, "city"] == "pune"
    assert result.loc[1, "city"] == "mumbai"
    assert pd.isna(result.loc[2, "city"])


def test_categorical_cleaner_preserves_missing_and_numeric_values():
    frame = pd.DataFrame({"category": [" A ", None], "number": [1, 2]})
    result = CategoricalCleaner().fit_transform(frame)
    assert result.loc[0, "category"] == "a"
    assert pd.isna(result.loc[1, "category"])
    assert result["number"].tolist() == [1, 2]


def test_outlier_clipper_learns_bounds_and_clips():
    X = np.array([[1.0], [2.0], [3.0], [4.0], [100.0]])
    clipper = OutlierClipper(0.0, 0.8).fit(X)
    result = clipper.transform(np.array([[-50.0], [3.0], [500.0]]))
    assert result.min() >= clipper.lower_bounds_[0]
    assert result.max() <= clipper.upper_bounds_[0]
    assert result[1, 0] == 3.0


def test_outlier_clipper_rejects_invalid_quantiles():
    with pytest.raises(ValueError):
        OutlierClipper(0.9, 0.2).fit(np.array([[1], [2]]))


def test_outlier_clipper_rejects_wrong_feature_count():
    clipper = OutlierClipper().fit(np.array([[1, 2], [3, 4]]))
    with pytest.raises(ValueError):
        clipper.transform(np.array([[1, 2, 3]]))
