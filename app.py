import json
import joblib, pandas as pd, streamlit as st
from src import features  # noqa: F401  (needed to unpickle the pipeline)

st.set_page_config(page_title="Bank Loan Predictor", page_icon="🏦")
st.title("🏦 Bank Loan Approval Predictor")

@st.cache_resource
def load():
    return joblib.load("models/loan_model.joblib"), json.load(open("models/meta.json"))

model, meta = load()
feats = meta["features"]
with st.sidebar:
    st.subheader("Model performance (hold-out test set)")
    m = meta["metrics"]
    st.write(f"**{m['best_model']}**")
    st.metric("ROC-AUC", m["roc_auc"]); st.metric("Accuracy", m["accuracy"]); st.metric("F1", m["f1"])

c1, c2 = st.columns(2)
d = {}
d["ApplicantIncome"] = c1.number_input("Applicant monthly income", 0, 200000, 5000, 500)
d["CoapplicantIncome"] = c2.number_input("Co-applicant monthly income", 0, 100000, 0, 500)
d["LoanAmount"] = c1.number_input("Loan amount (in thousands)", 1, 700, 130)
d["Loan_Amount_Term"] = c2.selectbox("Loan term (months)", [360, 480, 300, 240, 180, 120, 84, 60, 36, 12])
d["Credit_History"] = 1.0 if c1.selectbox("Credit history meets guidelines?", ["Yes", "No"]) == "Yes" else 0.0
d["Dependents"] = c2.selectbox("Dependents", ["0", "1", "2", "3+"])
d["Education"] = c1.selectbox("Education", ["Graduate", "Not Graduate"])
d["Self_Employed"] = c2.selectbox("Self employed", ["No", "Yes"])
d["Property_Area"] = c1.selectbox("Property area", ["Urban", "Semiurban", "Rural"])
if "Gender" in feats: d["Gender"] = c2.selectbox("Gender", ["Male", "Female"])
if "Married" in feats: d["Married"] = c1.selectbox("Married", ["Yes", "No"])

if st.button("Predict", type="primary"):
    p = model.predict_proba(pd.DataFrame([d])[feats])[0, 1]
    (st.success if p >= .5 else st.error)(
        f"{'Likely APPROVED' if p >= .5 else 'Likely REJECTED'} (approval probability {p:.1%})")
    st.progress(float(p))
st.caption("Educational project. Not for real credit decisions.")
