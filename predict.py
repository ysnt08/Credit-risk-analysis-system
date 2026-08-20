from __future__ import annotations

import gzip
import pickle
from pathlib import Path
from typing import Any, Dict

import joblib
import pandas as pd

try:
    from src.preprocessing import MODEL_DIR
except ImportError:  # pragma: no cover - allows direct script execution
    from preprocessing import MODEL_DIR

MODEL_PATH = MODEL_DIR / "credit_risk_model.pkl.gz"  # Compressed optimized model
MODEL_PATH_BACKUP = MODEL_DIR / "credit_risk_model.pkl"  # Fallback standard model
PREPROCESSOR_PATH = MODEL_DIR / "credit_risk_preprocessor.pkl"

RECOMMENDATION_THRESHOLDS = {
    "approve": 0.70,
    "manual_review": 0.55,
    "reject": 0.55,
}


def load_model_artifacts(model_path: str | Path = MODEL_PATH, preprocessor_path: str | Path = PREPROCESSOR_PATH):
    """Load model artifacts from compressed gzip format."""
    model_path = Path(model_path)
    preprocessor_path = Path(preprocessor_path)

    # Load compressed model (preferred)
    if model_path.exists() and str(model_path).endswith('.gz'):
        try:
            with gzip.open(model_path, "rb") as f:
                model = pickle.load(f)
        except Exception as e:
            # Fall back to standard model if compressed load fails
            if MODEL_PATH_BACKUP.exists():
                model = joblib.load(MODEL_PATH_BACKUP)
            else:
                raise FileNotFoundError(f"Model file not found. Train the model first. Error: {e}")
    # Load standard model if exists
    elif model_path.exists():
        model = joblib.load(model_path)
    # Try backup path
    elif MODEL_PATH_BACKUP.exists():
        model = joblib.load(MODEL_PATH_BACKUP)
    else:
        raise FileNotFoundError(f"Model file not found at {model_path}. Train the model first.")

    if not preprocessor_path.exists():
        return model

    preprocessor = joblib.load(preprocessor_path)
    if hasattr(model, "named_steps") and "preprocessor" in model.named_steps:
        model.named_steps["preprocessor"] = preprocessor
    return model


def _prepare_single_record(raw_input: Dict[str, Any]) -> pd.DataFrame:
    applicant = raw_input.copy()

    for key in [
        "person_age",
        "person_income",
        "person_emp_length",
        "loan_amnt",
        "loan_int_rate",
        "loan_percent_income",
        "cb_person_cred_hist_length",
    ]:
        if key in applicant and applicant[key] not in (None, ""):
            applicant[key] = float(applicant[key])

    if "cb_person_default_on_file" in applicant:
        value = str(applicant["cb_person_default_on_file"]).strip().lower()
        if value in {"yes", "y", "true", "t", "1"}:
            applicant["cb_person_default_on_file"] = 1
        elif value in {"no", "n", "false", "f", "0"}:
            applicant["cb_person_default_on_file"] = 0

    record = pd.DataFrame([applicant])
    return record


def get_recommendation(probability: float) -> str:
    if probability >= RECOMMENDATION_THRESHOLDS["approve"]:
        return "APPROVE LOAN"
    if probability >= RECOMMENDATION_THRESHOLDS["manual_review"]:
        return "REVIEW MANUALLY"
    return "REJECT APPLICATION"


def predict_risk(raw_input: Dict[str, Any]):
    model = load_model_artifacts()
    record = _prepare_single_record(raw_input)

    if hasattr(model, "predict_proba"):
        repay_probability = float(model.predict_proba(record)[0, 1])
        predicted_class = int(model.predict(record)[0])
    else:
        repay_probability = float(model.predict(record)[0])
        predicted_class = int(model.predict(record)[0])

    risk_score = 1 - repay_probability
    risk_category = "LOW RISK" if repay_probability >= 0.5 else "HIGH RISK"
    recommendation = get_recommendation(repay_probability)

    return {
        "predicted_class": predicted_class,
        "probability": round(repay_probability, 4),
        "risk_score": round(risk_score, 4),
        "risk_category": risk_category,
        "recommendation": recommendation,
    }


def predict_and_explain(raw_input: Dict[str, Any]):
    result = predict_risk(raw_input)
    result["probability_percent"] = round(result["probability"] * 100, 2)
    result["risk_score_percent"] = round(result["risk_score"] * 100, 2)
    result["explanation"] = (
        "This is the model's predicted probability of repayment for the applicant. "
        "It is not a guaranteed outcome and should be treated as a prototype risk estimate."
    )
    return result
