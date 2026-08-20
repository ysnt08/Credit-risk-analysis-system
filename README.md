# Credit Risk Analysis System

## Project Title
Credit Risk Analysis System

## Project Overview
This project is a beginner-friendly data science capstone that predicts whether a loan applicant is likely to repay a loan or become a credit risk. The system analyzes customer financial information, trains a classification model, and presents the output through a simple Streamlit dashboard.

## Problem Statement
Banks and lending institutions need a simple way to identify applicants who are likely to repay loans versus applicants who may default. A data-driven model can help flag high-risk and low-risk applicants before approval decisions are made.

## Objectives
1. Analyze customer financial data.
2. Identify low-risk and high-risk applicants.
3. Predict loan approval and repayment probability.
4. Display results in a dashboard.
5. Suggest a basic recommendation such as Approve Loan, Review Manually, or Reject Application.

## Features
- Data cleaning and preprocessing
- Feature engineering and encoding
- Model training with Logistic Regression, Decision Tree, and Random Forest
- Model comparison and evaluation
- Risk classification
- Real-time prediction with a user form
- Interactive dashboard with charts and summary cards
- Beginner-friendly structure and documentation

## Technology Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Streamlit
- Joblib
- CSV dataset
- VS Code
- GitHub

## Project Architecture
credit-risk-analysis/
├── data/
│   ├── credit_risk_dataset_cleaned.csv
│   └── credit_risk_dataset.csv
├── models/
│   ├── credit_risk_model.pkl
│   ├── credit_risk_preprocessor.pkl
│   └── model_metrics.json
├── notebooks/
│   └── analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train_model.py
│   ├── predict.py
│   └── visualization.py
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
└── .venv/

## Dataset Description
The project expects a CSV file in the folder below:

`credit-risk-analysis/data/credit_risk_dataset_cleaned.csv`

If the dataset is missing, add a CSV file with the following columns:

- person_age
- person_income
- person_home_ownership
- person_emp_length
- loan_intent
- loan_grade
- loan_amnt
- loan_int_rate
- loan_status
- loan_percent_income
- cb_person_default_on_file
- cb_person_cred_hist_length

Important:
- `loan_status` should contain target labels such as `Y/N`, `Yes/No`, `1/0`, `Approved/Rejected`, `default`/`repaid`, or other values mappable to binary repayment outcome.
- If your dataset uses different column names, map them before training. The preprocessing script contains a mapping layer for common credit dataset names.
- Do not invent a real dataset and pass it off as actual production data. Use your real CSV or a demonstration dataset only for testing.

## Installation Instructions
1. Open a terminal in the project folder.
2. Create a virtual environment:

```bash
python -m venv venv
```

For Windows:

```bash
venv\Scripts\activate
```

For Mac/Linux:

```bash
source venv/bin/activate
```

3. Install the dependencies:

```bash
pip install -r requirements.txt
```

## How to Run the Project
### 1. Train the model
```bash
python src/train_model.py
```

### 2. Run the dashboard
```bash
streamlit run app.py
```

### 3. Open the notebook
Open `notebooks/analysis.ipynb` in VS Code or Jupyter.

## Model Details
The project trains and compares three classifiers:
- Logistic Regression
- Decision Tree
- Random Forest

The system selects the best model using a balanced approach based on F1-score, ROC-AUC, and accuracy. Accuracy alone is not enough for credit-risk classification because false approvals and missed risk cases can be expensive.

## Evaluation Metrics
Each model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- ROC-AUC if supported

## Dashboard Explanation
The Streamlit dashboard has these sections:
- Dashboard Home
- Applicant Prediction
- Risk Analytics
- Model Performance
- Risk Insights

It displays summary cards, charts, trained model results, and a prediction panel for new applicants.

## Recommendation Logic
The recommendation is generated from the model's predicted probability.

- If the model predicts a strong repayment probability, the recommendation is: `APPROVE LOAN`
- If the chance is moderate, the recommendation is: `REVIEW MANUALLY`
- If the chance is poor, the recommendation is: `REJECT APPLICATION`

These are prototype recommendations and should not be treated as real bank decisions.

## Limitations
- This is a learning project, not a production credit scoring model.
- Data quality strongly affects the predictions.
- Real-world lending decisions require regulatory and policy review.
- The risk probability is a model estimate, not a guarantee.

## Future Enhancements
- Add more features such as debt-to-income ratio and employment history.
- Use feature importance charts.
- Add custom thresholds for different loan products.
- Explore more advanced models like XGBoost or LightGBM.
- Save model versions and compare results over time.

## GitHub Upload Instructions
1. Initialize Git:

```bash
git init
```

2. Add files:

```bash
git add .
```

3. Commit changes:

```bash
git commit -m "Initial credit risk analysis project"
```

4. Create an empty repository on GitHub.
5. Connect the project to GitHub:

```bash
git branch -M main
git remote add origin https://github.com/your-username/credit-risk-analysis.git
git push -u origin main
```

## Beginner-Friendly Explanation
- `app.py` runs the dashboard.
- `src/preprocessing.py` cleans and prepares the dataset.
- `src/train_model.py` trains and compares models.
- `src/predict.py` makes predictions for a single applicant.
- `src/visualization.py` creates charts.
- `models/` stores the trained model and metrics.
- `data/` stores the CSV dataset.
- `README.md` explains how to run the project.

## Debugging Tips
If an error appears, check the following:
- Is the dataset file in the correct folder?
- Does the CSV have all required columns?
- Did you install the requirements?
- Did you activate the virtual environment?
- Did you run the training script before the dashboard?

## Final Notes
This project is structured as a complete student-level capstone that is easy to understand, extend, and present in a portfolio or class demonstration.
