"""Train, tune, evaluate and save the loan approval model.
Usage: python -m src.train --data data/train.csv [--include-sensitive]"""
import argparse, json
from pathlib import Path
import joblib, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, RocCurveDisplay, accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from src.features import CATEGORICAL, NUMERIC, SENSITIVE, add_features

SEED = 42


def build_pipeline(clf, cat_cols):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), cat_cols),
    ])
    return Pipeline([("fe", FunctionTransformer(add_features)), ("pre", pre), ("clf", clf)])


def main(a):
    out = Path("reports"); out.mkdir(exist_ok=True); Path("models").mkdir(exist_ok=True)
    df = pd.read_csv(a.data)
    y = (df["Loan_Status"] == "Y").astype(int)
    cat_cols = CATEGORICAL + (SENSITIVE if a.include_sensitive else [])
    raw_cols = ["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term",
                "Credit_History", "Dependents"] + cat_cols
    X = df[raw_cols]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, stratify=y, random_state=SEED)

    candidates = {
        "LogisticRegression": (LogisticRegression(max_iter=1000, class_weight="balanced"),
                               {"clf__C": [.01, .1, 1, 10]}),
        "RandomForest": (RandomForestClassifier(random_state=SEED, class_weight="balanced"),
                         {"clf__n_estimators": [200, 400], "clf__max_depth": [3, 5, 8],
                          "clf__min_samples_leaf": [3, 8]}),
        "GradientBoosting": (GradientBoostingClassifier(random_state=SEED),
                             {"clf__n_estimators": [100, 200], "clf__learning_rate": [.03, .1],
                              "clf__max_depth": [2, 3]}),
    }
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows, best = [], None
    for name, (clf, grid) in candidates.items():
        gs = GridSearchCV(build_pipeline(clf, cat_cols), grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        gs.fit(Xtr, ytr)
        rows.append({"model": name, "cv_roc_auc": round(gs.best_score_, 4), "best_params": gs.best_params_})
        print(f"{name:20s} CV ROC-AUC = {gs.best_score_:.4f}  {gs.best_params_}")
        if best is None or gs.best_score_ > best[1]:
            best = (name, gs.best_score_, gs.best_estimator_)
    pd.DataFrame(rows).to_csv(out / "model_comparison.csv", index=False)

    name, _, model = best
    pred, proba = model.predict(Xte), model.predict_proba(Xte)[:, 1]
    metrics = {"best_model": name, "accuracy": accuracy_score(yte, pred),
               "precision": precision_score(yte, pred), "recall": recall_score(yte, pred),
               "f1": f1_score(yte, pred), "roc_auc": roc_auc_score(yte, proba),
               "baseline_accuracy_always_approve": float(yte.mean())}
    metrics = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()}
    json.dump(metrics, open(out / "metrics.json", "w"), indent=2); print(metrics)

    ConfusionMatrixDisplay.from_predictions(yte, pred, display_labels=["Rejected", "Approved"], cmap="Blues")
    plt.title(f"Confusion matrix - {name}"); plt.savefig(out / "confusion_matrix.png", dpi=150, bbox_inches="tight"); plt.close()
    RocCurveDisplay.from_predictions(yte, proba); plt.plot([0, 1], [0, 1], "k--")
    plt.title("ROC curve"); plt.savefig(out / "roc_curve.png", dpi=150, bbox_inches="tight"); plt.close()

    imp = permutation_importance(model, Xte, yte, scoring="roc_auc", n_repeats=20, random_state=SEED)
    s = pd.Series(imp.importances_mean, index=raw_cols).sort_values()
    s.plot.barh(figsize=(7, 4)); plt.title("Permutation importance (drop in ROC-AUC)")
    plt.savefig(out / "feature_importance.png", dpi=150, bbox_inches="tight"); plt.close()

    joblib.dump(model, "models/loan_model.joblib")
    json.dump({"features": raw_cols, "metrics": metrics}, open("models/meta.json", "w"), indent=2)
    print("Saved models/loan_model.joblib")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/train.csv")
    p.add_argument("--include-sensitive", action="store_true",
                   help="Also use Gender/Married (not recommended: protected attributes)")
    main(p.parse_args())
