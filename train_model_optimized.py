from __future__ import annotations

import json
import pickle
import gzip
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from src.preprocessing import DATA_PATH, MODEL_DIR, load_and_split_dataset
except ImportError:  # pragma: no cover - allows direct script execution
    from preprocessing import DATA_PATH, MODEL_DIR, load_and_split_dataset

MODEL_PATH = MODEL_DIR / "credit_risk_model.pkl"
MODEL_PATH_COMPRESSED = MODEL_DIR / "credit_risk_model_optimized.pkl.gz"
PREPROCESSOR_PATH = MODEL_DIR / "credit_risk_preprocessor.pkl"
METRICS_PATH = MODEL_DIR / "model_metrics.json"


def train_and_evaluate_models_optimized(data_path: str | Path = DATA_PATH):
    """Train optimized models with reduced size for deployment."""
    X_train, X_test, y_train, y_test, preprocessor = load_and_split_dataset(data_path)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=5),
        "Random Forest": RandomForestClassifier(
            n_estimators=50,  # Reduced from 200
            random_state=42,
            class_weight="balanced",
            min_samples_leaf=5,  # Increased from 2
            max_depth=15,  # Limited depth
            n_jobs=-1,
        ),
    }

    results = []

    for name, model in models.items():
        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model),
        ])

        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_prob = pipeline.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        conf_matrix = confusion_matrix(y_test, y_pred)

        roc_auc = None
        if len(pd.unique(y_test)) == 2:
            try:
                roc_auc = roc_auc_score(y_test, y_prob)
            except ValueError:
                roc_auc = None

        result = {
            "model_name": name,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "roc_auc": roc_auc,
            "confusion_matrix": conf_matrix.tolist(),
            "pipeline": pipeline,
        }
        results.append(result)

    best_model = max(
        results,
        key=lambda result: (
            result["f1_score"],
            result["roc_auc"] if result["roc_auc"] is not None else 0.0,
            result["accuracy"],
        ),
    )

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save with standard pickle
    joblib.dump(best_model["pipeline"], MODEL_PATH)
    
    # Save with gzip compression for optimized size
    with gzip.open(MODEL_PATH_COMPRESSED, "wb") as f:
        pickle.dump(best_model["pipeline"], f, protocol=pickle.HIGHEST_PROTOCOL)
    
    joblib.dump(preprocessor, PREPROCESSOR_PATH)

    metrics_summary = {
        "best_model": best_model["model_name"],
        "models": [
            {
                "model_name": result["model_name"],
                "accuracy": round(float(result["accuracy"]), 4),
                "precision": round(float(result["precision"]), 4),
                "recall": round(float(result["recall"]), 4),
                "f1_score": round(float(result["f1_score"]), 4),
                "roc_auc": round(float(result["roc_auc"]), 4) if result["roc_auc"] is not None else None,
                "confusion_matrix": result["confusion_matrix"],
            }
            for result in results
        ],
    }
    with open(METRICS_PATH, "w", encoding="utf-8") as file:
        json.dump(metrics_summary, file, indent=2)

    print("\nModel comparison results (OPTIMIZED):\n")
    for result in results:
        roc_auc_value = f"{result['roc_auc']:.4f}" if result['roc_auc'] is not None else "N/A"
        print(
            f"{result['model_name']} -> Accuracy: {result['accuracy']:.4f}, "
            f"Precision: {result['precision']:.4f}, Recall: {result['recall']:.4f}, "
            f"F1: {result['f1_score']:.4f}, ROC-AUC: {roc_auc_value}"
        )

    print(f"\nBest model selected: {best_model['model_name']}")
    print(f"Standard model saved to: {MODEL_PATH}")
    print(f"Compressed model saved to: {MODEL_PATH_COMPRESSED}")
    print(f"Preprocessor saved to: {PREPROCESSOR_PATH}")
    
    # Display file sizes
    import os
    standard_size = os.path.getsize(MODEL_PATH) / (1024 * 1024)
    compressed_size = os.path.getsize(MODEL_PATH_COMPRESSED) / (1024 * 1024)
    print(f"\nFile sizes:")
    print(f"  Standard: {standard_size:.2f} MB")
    print(f"  Compressed (gzip): {compressed_size:.2f} MB")
    
    return results, best_model


if __name__ == "__main__":
    try:
        train_and_evaluate_models_optimized()
    except FileNotFoundError as exc:
        print(f"Error: {exc}")
        print("\nExpected dataset location: credit-risk-analysis/data/credit_risk_dataset_cleaned.csv")
        print(
            "Required columns: person_age, person_income, person_home_ownership, person_emp_length, "
            "loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, loan_percent_income, "
            "cb_person_default_on_file, cb_person_cred_hist_length"
        )
    except ValueError as exc:
        print(f"Error: {exc}")
    except Exception as exc:
        print(f"Unexpected error while training the model: {exc}")
