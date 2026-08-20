from __future__ import annotations

import matplotlib.pyplot as plt
import seaborn as sns


sns.set_theme(style="whitegrid")


def plot_risk_distribution(dataframe):
    plt.figure(figsize=(7, 5))
    sns.countplot(data=dataframe, x="Risk_Category", palette={"LOW RISK": "#2ecc71", "HIGH RISK": "#e74c3c"})
    plt.title("Risk Distribution")
    plt.xlabel("Risk Category")
    plt.ylabel("Applicant Count")
    plt.tight_layout()
    return plt.gcf()


def plot_income_distribution(dataframe):
    plt.figure(figsize=(8, 5))
    sns.histplot(dataframe["person_income"], bins=20, kde=True, color="#4e79a7")
    plt.title("Applicant Income Distribution")
    plt.xlabel("Person Income")
    plt.ylabel("Frequency")
    plt.tight_layout()
    return plt.gcf()


def plot_loan_amount_distribution(dataframe):
    plt.figure(figsize=(8, 5))
    sns.histplot(dataframe["loan_amnt"], bins=20, kde=True, color="#f28e2b")
    plt.title("Loan Amount Distribution")
    plt.xlabel("Loan Amount")
    plt.ylabel("Frequency")
    plt.tight_layout()
    return plt.gcf()


def plot_interest_rate_distribution(dataframe):
    plt.figure(figsize=(8, 5))
    sns.histplot(dataframe["loan_int_rate"], bins=20, kde=True, color="#76b7b2")
    plt.title("Interest Rate Distribution")
    plt.xlabel("Loan Interest Rate")
    plt.ylabel("Frequency")
    plt.tight_layout()
    return plt.gcf()


def plot_default_flag_vs_risk(dataframe):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=dataframe, x="cb_person_default_on_file", hue="Risk_Category", palette={"LOW RISK": "#2ecc71", "HIGH RISK": "#e74c3c"})
    plt.title("Default Flag vs Risk")
    plt.xlabel("Default on File")
    plt.ylabel("Applicant Count")
    plt.legend(title="Risk Category")
    plt.tight_layout()
    return plt.gcf()


def plot_correlation_heatmap(dataframe):
    numeric_columns = dataframe.select_dtypes(include=["number"]).columns
    corr = dataframe[numeric_columns].corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, cmap="coolwarm", annot=False, fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    return plt.gcf()


def plot_loan_grade_vs_risk(dataframe):
    plt.figure(figsize=(8, 5))
    sns.countplot(data=dataframe, x="loan_grade", hue="Risk_Category", palette={"LOW RISK": "#2ecc71", "HIGH RISK": "#e74c3c"})
    plt.title("Loan Grade vs Risk")
    plt.xlabel("Loan Grade")
    plt.ylabel("Applicant Count")
    plt.legend(title="Risk Category")
    plt.tight_layout()
    return plt.gcf()
