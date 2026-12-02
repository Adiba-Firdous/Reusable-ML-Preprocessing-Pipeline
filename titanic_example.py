"""End-to-end example: Titanic-style survival classification."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

from reusable_preprocessing import build_preprocessing_pipeline


def main():
    data = pd.read_csv(ROOT / "data" / "titanic_sample.csv")
    X, y = data.drop(columns=["Survived"]), data["Survived"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    pipeline = build_preprocessing_pipeline(X_train)
    X_train_ready = pipeline.transform(X_train)
    X_test_ready = pipeline.transform(X_test)
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_train_ready, y_train)
    predictions = model.predict(X_test_ready)
    print("Titanic sample classification")
    print(f"Training rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.3f}")
    print(f"Transformed features: {X_train_ready.shape[1]}")


if __name__ == "__main__":
    main()
