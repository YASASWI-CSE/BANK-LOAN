# 🏦 Bank Loan Approval Prediction

End-to-end machine learning project that predicts whether a loan application will be approved,
with a Streamlit web app for live predictions will be shown.

## Highlights
- Single scikit-learn `Pipeline` (feature engineering → imputation → scaling/encoding → model), so there is no train/serve skew
- Engineered features: `TotalIncome`, `EMI`, `BalanceIncome`
- Compared Logistic Regression, Random Forest and Gradient Boosting using 5-fold stratified CV + GridSearchCV (ROC-AUC)
- Evaluated on a held-out test set: accuracy, precision, recall, F1, ROC-AUC, confusion matrix, against a majority-class baseline
- Permutation feature importance for interpretability
- **Responsible-ML choice:** `Gender` and `Married` are excluded by default (protected attributes in lending); enable with `--include-sensitive`

## Results
> Fill in after training (see `reports/metrics.json`)

| Model | CV ROC-AUC |
|---|---|
| Logistic Regression | _ |
| Random Forest | _ |
| Gradient Boosting | _ |

Test set: Accuracy _ | F1 _ | ROC-AUC _ (baseline accuracy _)

![ROC](reports/roc_curve.png) ![Importance](reports/feature_importance.png)

## Project structure
```
app.py                 Streamlit app
src/features.py        Feature engineering
src/train.py           Training, tuning, evaluation
data/train.csv         Kaggle Loan Prediction data (not included)
models/ reports/       Generated artifacts
```

## Run it
```bash
pip install -r requirements.txt
# put Kaggle's train CSV at data/train.csv (columns: Loan_ID, Gender, ..., Loan_Status)
python -m src.train --data data/train.csv
streamlit run app.py
```

## Dataset
Loan Prediction Problem Dataset (Dream Housing Finance), Kaggle. 614 applicants, target `Loan_Status` (Y/N).

## Limitations
Small dataset; historical approvals may encode bias; educational use only, not for real credit decisions.
