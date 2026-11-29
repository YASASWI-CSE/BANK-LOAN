"""Shared feature engineering (used by training and by the app)."""
import numpy as np
import pandas as pd

SENSITIVE = ["Gender", "Married"]
NUMERIC = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
           "Credit_History", "Dependents", "TotalIncome", "EMI", "BalanceIncome"]
CATEGORICAL = ["Education", "Self_Employed", "Property_Area"]


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Dependents"] = pd.to_numeric(df["Dependents"].replace("3+", 3), errors="coerce")
    df["TotalIncome"] = df["ApplicantIncome"] + df["CoapplicantIncome"]
    term = df["Loan_Amount_Term"].replace(0, np.nan)
    # LoanAmount is in thousands; incomes are monthly
    df["EMI"] = df["LoanAmount"] * 1000 / term
    df["BalanceIncome"] = df["TotalIncome"] - df["EMI"]
    return df
