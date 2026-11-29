"""Synthetic stand-in with the Kaggle schema, ONLY for testing the pipeline.
Use the real Kaggle train.csv for your actual results."""
import numpy as np, pandas as pd
rng = np.random.default_rng(42); n = 614
df = pd.DataFrame({
    "Loan_ID": [f"LP{i:06d}" for i in range(n)],
    "Gender": rng.choice(["Male", "Female"], n, p=[.8, .2]),
    "Married": rng.choice(["Yes", "No"], n, p=[.65, .35]),
    "Dependents": rng.choice(["0", "1", "2", "3+"], n, p=[.57, .17, .17, .09]),
    "Education": rng.choice(["Graduate", "Not Graduate"], n, p=[.78, .22]),
    "Self_Employed": rng.choice(["No", "Yes"], n, p=[.86, .14]),
    "ApplicantIncome": rng.lognormal(8.4, .55, n).round(),
    "CoapplicantIncome": np.where(rng.random(n) < .4, 0, rng.lognormal(7.4, .6, n)).round(),
    "LoanAmount": rng.lognormal(4.9, .45, n).round(),
    "Loan_Amount_Term": rng.choice([360, 180, 480, 300, 120], n, p=[.85, .07, .03, .03, .02]),
    "Credit_History": rng.choice([1.0, 0.0], n, p=[.85, .15]),
    "Property_Area": rng.choice(["Urban", "Semiurban", "Rural"], n),
})
score = 3.0*df.Credit_History - 1.5 + .0001*(df.ApplicantIncome+df.CoapplicantIncome) \
        - .004*df.LoanAmount + .4*(df.Property_Area == "Semiurban") + rng.normal(0, .8, n)
df["Loan_Status"] = np.where(score > 1.2, "Y", "N")
for c in ["Gender", "Married", "Self_Employed", "LoanAmount", "Credit_History"]:
    df.loc[rng.random(n) < .05, c] = np.nan
df.to_csv("data/train.csv", index=False); print(df.Loan_Status.value_counts())
