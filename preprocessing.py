from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATHS = [
    PROJECT_ROOT / "data" / "credit_risk_dataset_cleaned.csv",
    PROJECT_ROOT / "data" / "credit_risk_dataset cleaned.csv",
    PROJECT_ROOT / "data" / "credit_risk_dataset.csv",
]
DATA_PATH = DATA_PATHS[0]
MODEL_DIR = PROJECT_ROOT / "models"

REQUIRED_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_status",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

COLUMN_ALIASES = {
    "person_age": ["age", "personage", "person_age"],
    "person_income": ["income", "person_income", "annual_income"],
    "person_home_ownership": ["home_ownership", "homeownership", "person_homeownership"],
    "person_emp_length": ["emp_length", "employment_length", "person_emp_length"],
    "loan_intent": ["loan_intent", "loan_purpose", "intent"],
    "loan_grade": ["loan_grade", "grade"],
    "loan_amnt": ["loan_amnt", "loan_amount", "amount", "loanamnt"],
    "loan_int_rate": ["loan_int_rate", "int_rate", "interest_rate", "loan_interest_rate"],
    "loan_status": ["loan_status", "status", "loanstatus", "target"],
    "loan_percent_income": ["loan_percent_income", "percent_income", "dti"],
    "cb_person_default_on_file": ["cb_person_default_on_file", "default_on_file", "default_flag"],
    "cb_person_cred_hist_length": ["cb_person_cred_hist_length", "cred_hist_length", "credit_history_length"],
}

NUMERIC_COLUMNS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]


def normalize_column_name(column_name: str) -> str:
    return str(column_name).strip().lower().replace(" ", "_").replace("-", "_")


def map_dataset_columns(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Rename dataset columns to a consistent internal format."""
    normalized_map = {normalize_column_name(c): c for c in dataframe.columns}
    renamed = dataframe.copy()

    for canonical_name, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized_map:
                renamed = renamed.rename(columns={normalized_map[alias]: canonical_name})
                break

    missing = [
        col
        for col in REQUIRED_COLUMNS
        if normalize_column_name(col) not in {normalize_column_name(c) for c in renamed.columns}
    ]
    if missing:
        missing_names = ", ".join(missing)
        raise ValueError(
            "The dataset is missing required columns: "
            f"{missing_names}. Please map your CSV columns to the expected names before training."
        )

    return renamed


def clean_loan_status(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    mapping = {
        "y": 1,
        "yes": 1,
        "approved": 1,
        "repaid": 1,
        "1": 1,
        "true": 1,
        "t": 1,
        "n": 0,
        "no": 0,
        "rejected": 0,
        "0": 0,
        "false": 0,
        "f": 0,
        "default": 0,
        "delinquent": 0,
    }
    return cleaned.map(mapping).fillna(np.nan)


def clean_binary_flag(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip().str.lower()
    mapping = {
        "y": 1,
        "yes": 1,
        "true": 1,
        "t": 1,
        "1": 1,
        "n": 0,
        "no": 0,
        "false": 0,
        "f": 0,
        "0": 0,
    }
    return cleaned.map(mapping).fillna(np.nan)


def get_default_data_path() -> Path:
    for path in DATA_PATHS:
        if path.exists():
            return path
    return DATA_PATHS[0]


def clean_dataset(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Perform general cleaning and feature preparation for credit-risk data."""
    df = dataframe.copy()

    if df.empty:
        raise ValueError("The dataset is empty. Please add a valid CSV file with loan application rows.")

    df = df.drop_duplicates().reset_index(drop=True)

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")

    if "loan_status" in df.columns:
        df["loan_status"] = clean_loan_status(df["loan_status"])

    if "cb_person_default_on_file" in df.columns:
        df["cb_person_default_on_file"] = clean_binary_flag(df["cb_person_default_on_file"])

    for column in df.select_dtypes(include=["object"]).columns:
        if column not in ["loan_status"]:
            df[column] = df[column].fillna(
                df[column].mode().iloc[0] if not df[column].mode().empty else "Unknown"
            )

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = df[column].fillna(df[column].median())

    if "loan_status" in df.columns and df["loan_status"].isnull().any():
        raise ValueError("The target column 'loan_status' contains invalid or missing values after cleaning.")

    return df


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_features = [col for col in X.columns if col not in numeric_features]

    transformers = []

    if numeric_features:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_features,
            )
        )

    if categorical_features:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_features,
            )
        )

    if not transformers:
        raise ValueError("No usable features were found after preprocessing. Check the dataset columns.")

    return ColumnTransformer(transformers=transformers, remainder="drop")


def load_and_split_dataset(data_path: str | Path | None = None, test_size: float = 0.25, random_state: int = 42):
    """Load the CSV, clean it, and return training/testing feature sets."""
    path = get_default_data_path() if data_path is None else Path(data_path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Place the CSV file in the data folder and name it credit_risk_dataset_cleaned.csv."
        )

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(
            "The dataset is empty. Please add a valid CSV file with the required columns and rows."
        )

    df = map_dataset_columns(df)
    df = clean_dataset(df)

    target_column = "loan_status"
    if target_column not in df.columns:
        raise ValueError(f"The target column '{target_column}' was not found after mapping the dataset columns.")

    X = df.drop(columns=[target_column])
    y = df[target_column].astype(int)

    if y.nunique() < 2:
        raise ValueError(
            "The target column must contain both classes, such as 0 and 1, for classification training."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    return X_train, X_test, y_train, y_test, preprocessor


def display_data_summary(data_path: str | Path | None = None):
    path = get_default_data_path() if data_path is None else Path(data_path)
    if not path.exists():
        raise FileNotFoundError(
            f"CSV file not found at {path}. Please add your dataset to {path.parent}."
        )

    df = pd.read_csv(path)
    print("First 5 rows of the dataset:")
    print(df.head())
    print(f"\nDataset shape: {df.shape}")
    print("\nMissing values per column:")
    print(df.isnull().sum())

    return df
