from src.predict import predict_and_explain

sample = {
    "person_age": 35,
    "person_income": 65000.0,
    "person_home_ownership": "RENT",
    "person_emp_length": 5.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "B",
    "loan_amnt": 15000.0,
    "loan_int_rate": 12.5,
    "loan_percent_income": 0.23,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 6.0,
}

result = predict_and_explain(sample)
print(f"✓ Risk Category: {result['risk_category']}")
print(f"✓ Probability: {result['probability_percent']}%")
print(f"✓ Recommendation: {result['recommendation']}")
print(f"✓ Model loaded successfully from compressed file!")
