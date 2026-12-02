# Reusable ML Preprocessing Pipeline

A reusable, testable Python package for preparing mixed-type tabular datasets with scikit-learn. It includes custom transformers, a fitted-pipeline factory, unit tests, and Titanic-style and housing-price examples.

> The bundled CSVs are small demonstration datasets created for this project, not the full official Titanic or California Housing datasets.

## Features
- `CategoricalCleaner`: trims whitespace, lowercases strings, and converts blanks to missing values.
- `OutlierClipper`: learns quantile bounds during fit and clips extreme numeric values.
- `build_preprocessing_pipeline()`: returns a fitted scikit-learn Pipeline.
- Numeric processing: outlier clipping, median imputation, standard scaling.
- Categorical processing: text cleaning, most-frequent imputation, one-hot encoding.
- Unit tests for both transformers and the pipeline.
- Two end-to-end examples: Titanic classification and housing regression.

## Structure
```text
Reusable-ML-Preprocessing-Pipeline/
├── data/ (Titanic and housing sample CSVs)
├── examples/ (two runnable examples)
├── src/reusable_preprocessing/
│   ├── __init__.py
│   ├── pipeline.py
│   └── transformers.py
├── tests/
│   ├── test_transformers.py
│   └── test_pipeline.py
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Install
Requires Python 3.9+.

```bash
python -m venv .venv
```
Windows PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```
Windows CMD:
```cmd
.venv\Scripts\activate.bat
```
Install package and test dependencies:
```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

## Run examples
Run from the project root:
```bash
python examples/titanic_example.py
python examples/housing_example.py
```

## Run tests
```bash
python -m pytest -v
```

## Reuse the fitted pipeline
```python
import pandas as pd
from reusable_preprocessing import build_preprocessing_pipeline

df = pd.read_csv("your_dataset.csv")
X_train = df.drop(columns=["target"])

pipeline = build_preprocessing_pipeline(
    X_train,
    numeric_features=["age", "income"],
    categorical_features=["city", "occupation"],
)
X_ready = pipeline.transform(X_train)
```

The factory fits immediately on the supplied DataFrame and returns a fitted Pipeline. In a real ML workflow, pass **training features only** to the factory, then call `.transform()` on validation/test features to avoid data leakage.

## Dataset columns
- Titanic: features `Pclass`, `Sex`, `Age`, `SibSp`, `Parch`, `Fare`, `Embarked`; target `Survived`.
- Housing: features `area_sqft`, `bedrooms`, `age_years`, `distance_to_city_km`, `neighborhood`; target `price_lakh`.

## Design
```text
Input DataFrame
   └── ColumnTransformer
       ├── Numeric: OutlierClipper → Median Imputer → StandardScaler
       └── Categorical: CategoricalCleaner → Mode Imputer → OneHotEncoder
```

## Notes
- Bundled data is for demonstration and code execution, not benchmark claims.
- Quantile clipping is a modelling choice; validate it for your use case.
- The examples use small datasets and baseline models to demonstrate package integration, not production-grade predictive performance.

## Upload to GitHub
1. Extract this ZIP.
2. Open the extracted folder.
3. Create a **public** GitHub repository named `Reusable-ML-Preprocessing-Pipeline`.
4. Choose **Add file → Upload files** and upload the contents inside the extracted folder.
5. Commit the upload, then copy the public repository URL into your project submission form.

Suggested description: `A reusable scikit-learn preprocessing package with custom transformers, unit tests, and Titanic and housing dataset examples.`
Suggested topics: `python`, `scikit-learn`, `machine-learning`, `data-preprocessing`, `pipeline`, `unit-testing`.
