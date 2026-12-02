"""End-to-end example: housing-price regression."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from reusable_preprocessing import build_preprocessing_pipeline


def main():
    data = pd.read_csv(ROOT / "data" / "housing_sample.csv")
    X, y = data.drop(columns=["price_lakh"]), data["price_lakh"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42
    )
    pipeline = build_preprocessing_pipeline(X_train)
    X_train_ready = pipeline.transform(X_train)
    X_test_ready = pipeline.transform(X_test)
    model = LinearRegression()
    model.fit(X_train_ready, y_train)
    predictions = model.predict(X_test_ready)
    print("Housing sample regression")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"MAE (lakh): {mean_absolute_error(y_test, predictions):.2f}")
    print(f"R²: {r2_score(y_test, predictions):.3f}")
    print(f"Transformed features: {X_train_ready.shape[1]}")


if __name__ == "__main__":
    main()
