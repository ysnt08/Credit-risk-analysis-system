from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.predict import predict_and_explain
from src.preprocessing import DATA_PATH, clean_dataset, map_dataset_columns

PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "models" / "credit_risk_model.pkl.gz"
MODEL_PATH_BACKUP = PROJECT_ROOT / "models" / "credit_risk_model.pkl"
METRICS_PATH = PROJECT_ROOT / "models" / "model_metrics.json"

st.set_page_config(page_title="Credit Risk Analysis System", page_icon="📊", layout="wide")


@st.cache_data
def load_dataset(path: str = str(DATA_PATH)) -> pd.DataFrame:
    dataset_path = Path(path)
    if not dataset_path.exists():
        return pd.DataFrame()

    df = pd.read_csv(dataset_path)
    if df.empty:
        return pd.DataFrame()

    try:
        df = map_dataset_columns(df)
        df = clean_dataset(df)
    except Exception:
        return df

    return df


@st.cache_data
def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        return {}
    try:
        with open(METRICS_PATH, "r", encoding="utf-8") as file:
            return json.load(file)
    except Exception:
        return {}


def home_page():
    st.title("CREDIT RISK ANALYSIS SYSTEM")
    st.caption("Data-driven loan repayment and credit risk prediction")
    st.write(
        "This beginner-friendly system analyzes applicant financial information to estimate whether a loan is likely to be repaid. "
        "The system is a prototype for learning and dashboarding, not a real banking decision tool."
    )

    dataset = load_dataset()
    total_applicants = len(dataset)

    if dataset.empty:
        st.warning(
            "No usable training data was found. Add your CSV file at data/credit_risk_dataset_cleaned.csv with the expected columns. "
            "The file must include the fields used for risk modeling."
        )
        st.info(
            "Required columns: person_age, person_income, person_home_ownership, person_emp_length, "
            "loan_intent, loan_grade, loan_amnt, loan_int_rate, loan_status, loan_percent_income, "
            "cb_person_default_on_file, cb_person_cred_hist_length"
        )
        total_applicants = 0
        low_risk = 0
        high_risk = 0
    else:
        if "loan_status" in dataset.columns:
            risk_summary = dataset["loan_status"].map({1: "LOW RISK", 0: "HIGH RISK"})
            low_risk = int((risk_summary == "LOW RISK").sum())
            high_risk = int((risk_summary == "HIGH RISK").sum())
        else:
            low_risk = 0
            high_risk = 0

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Applicants", total_applicants)
    col2.metric("Low-Risk Applicants", low_risk)
    col3.metric("High-Risk Applicants", high_risk)

    if dataset.empty:
        return

    st.subheader("Applicant Overview")
    st.dataframe(dataset.head(10), width="stretch")

    if "loan_status" in dataset.columns:
        approval_rate = round((dataset["loan_status"].mean() * 100), 2) if len(dataset) else 0
        st.metric("Overall Approval Rate", f"{approval_rate}%")


def prediction_page():
    st.header("Applicant Prediction")
    st.write("Enter the financial details for a single loan applicant and estimate the risk category.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            person_age = st.number_input("Applicant Age", min_value=18, max_value=100, value=35)
            person_income = st.number_input("Annual Income", min_value=0.0, value=65000.0, format="%.2f")
            person_emp_length = st.number_input("Employment Length (years)", min_value=0.0, max_value=50.0, value=5.0, format="%.1f")
            loan_amnt = st.number_input("Loan Amount", min_value=0.0, value=15000.0, format="%.2f")
            loan_int_rate = st.number_input("Interest Rate (%)", min_value=0.0, max_value=100.0, value=12.5, format="%.2f")
            loan_percent_income = st.number_input("Loan Percent of Income", min_value=0.0, max_value=1.0, value=0.23, format="%.2f")
        with col2:
            person_home_ownership = st.selectbox("Home Ownership", ["RENT", "OWN", "MORTGAGE", "OTHER"])
            loan_intent = st.selectbox(
                "Loan Intent",
                ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "HOMEIMPROVEMENT", "DEBTCONSOLIDATION"],
            )
            loan_grade = st.selectbox("Loan Grade", ["A", "B", "C", "D", "E", "F", "G"])
            cb_person_default_on_file = st.selectbox("Default on File", ["Y", "N"], index=1)
            cb_person_cred_hist_length = st.number_input(
                "Credit History Length (years)",
                min_value=0.0,
                max_value=50.0,
                value=6.0,
                format="%.1f",
            )

        submitted = st.form_submit_button("Predict Risk")

    if submitted:
        request = {
            "person_age": person_age,
            "person_income": person_income,
            "person_home_ownership": person_home_ownership,
            "person_emp_length": person_emp_length,
            "loan_intent": loan_intent,
            "loan_grade": loan_grade,
            "loan_amnt": loan_amnt,
            "loan_int_rate": loan_int_rate,
            "loan_percent_income": loan_percent_income,
            "cb_person_default_on_file": cb_person_default_on_file,
            "cb_person_cred_hist_length": cb_person_cred_hist_length,
        }

        if not MODEL_PATH.exists():
            st.error("The trained model file is missing. Please run the training script first: python src/train_model.py")
            return

        try:
            result = predict_and_explain(request)
            probability = result["probability"]
            risk_category = result["risk_category"]
            recommendation = result["recommendation"]
            risk_score = result["risk_score"]

            st.subheader("Prediction Result")
            if risk_category == "LOW RISK":
                st.success(f"Risk Category: {risk_category}")
            else:
                st.error(f"Risk Category: {risk_category}")

            st.write(f"Prediction Probability (model): {probability * 100:.2f}%")
            st.write(f"Risk Score: {risk_score * 100:.2f}%")
            st.write(f"Recommendation: {recommendation}")
            st.caption(result["explanation"])
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")


def analytics_page():
    st.header("Risk Analytics")
    dataset = load_dataset()

    if dataset.empty:
        st.warning("The dataset is empty or missing. Upload a valid CSV to enable analytics charts.")
        return

    if "loan_status" in dataset.columns:
        dataset["Risk_Category"] = dataset["loan_status"].map({1: "LOW RISK", 0: "HIGH RISK"})

    if "Risk_Category" in dataset.columns:
        st.subheader("Risk Distribution")
        risk_counts = dataset["Risk_Category"].value_counts().reindex(["LOW RISK", "HIGH RISK"], fill_value=0)
        st.bar_chart(risk_counts)

    col1, col2 = st.columns(2)
    with col1:
        if "person_income" in dataset.columns:
            st.subheader("Applicant Income Distribution")
            st.line_chart(dataset["person_income"].value_counts().sort_index())
    with col2:
        if "loan_amnt" in dataset.columns:
            st.subheader("Loan Amount Distribution")
            st.line_chart(dataset["loan_amnt"].value_counts().sort_index())

    if "cb_person_cred_hist_length" in dataset.columns and "Risk_Category" in dataset.columns:
        st.subheader("Credit History Length vs Risk")
        pivot = dataset.groupby(["cb_person_cred_hist_length", "Risk_Category"]).size().unstack(fill_value=0)
        st.bar_chart(pivot)

    if "person_home_ownership" in dataset.columns and "Risk_Category" in dataset.columns:
        st.subheader("Home Ownership vs Risk")
        area_risk = dataset.groupby(["person_home_ownership", "Risk_Category"]).size().unstack(fill_value=0)
        st.bar_chart(area_risk)


def model_page():
    st.header("Model Performance")
    metrics = load_metrics()

    if not metrics:
        st.warning("Model metrics are not available yet. Train the model first using the script in the project root.")
        return

    model_results = metrics.get("models", [])
    if not model_results:
        st.info("No model evaluations were found in the saved metrics file.")
        return

    table_data = []
    for result in model_results:
        table_data.append({
            "Model": result["model_name"],
            "Accuracy": round(result["accuracy"], 4),
            "Precision": round(result["precision"], 4),
            "Recall": round(result["recall"], 4),
            "F1": round(result["f1_score"], 4),
            "ROC-AUC": round(result["roc_auc"], 4) if result.get("roc_auc") is not None else "N/A",
        })

    st.dataframe(pd.DataFrame(table_data), width="stretch")

    best_model = metrics.get("best_model", "Not available")
    st.info(f"Best model selected: {best_model}")


def insights_page():
    st.header("Risk Insights")
    dataset = load_dataset()

    if dataset.empty:
        st.warning("Add a valid dataset to generate risk insights.")
        return

    st.write("These are prototype insights generated from the loaded data. They are meant for learning and exploration, not for final banking decisions.")

    if "cb_person_cred_hist_length" in dataset.columns and "loan_status" in dataset.columns:
        credit_summary = dataset.groupby("cb_person_cred_hist_length")["loan_status"].mean().reset_index()
        credit_summary.columns = ["Credit_History_Length", "Approval_Rate"]
        st.subheader("Credit History Length and Loan Outcome")
        st.bar_chart(credit_summary.set_index("Credit_History_Length"))
        st.write(
            "Applicants with longer credit history often show more stable repayment patterns in the data. "
            "This pattern should still be validated for your specific dataset."
        )

    if "person_income" in dataset.columns and "loan_amnt" in dataset.columns:
        income_loan = dataset[["person_income", "loan_amnt"]].corr().iloc[0, 1]
        st.write(f"Income-to-loan correlation: {income_loan:.4f}")

    if "loan_amnt" in dataset.columns and "loan_status" in dataset.columns:
        high_loan = dataset.groupby(dataset["loan_amnt"] > dataset["loan_amnt"].median())["loan_status"].mean()
        st.write("Applicants with above-median loan amounts may show different risk outcomes depending on the dataset. Review the distribution before drawing conclusions.")
        st.dataframe(high_loan.rename("Average_Approval_Rate"))


def main():
    pages = {
        "Dashboard Home": home_page,
        "Applicant Prediction": prediction_page,
        "Risk Analytics": analytics_page,
        "Model Performance": model_page,
        "Risk Insights": insights_page,
    }

    page = st.sidebar.radio("Navigation", list(pages.keys()))
    pages[page]()


if __name__ == "__main__":
    main()
