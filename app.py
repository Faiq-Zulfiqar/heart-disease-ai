"""
app.py
Simple web demo (Streamlit) for the heart disease model.

Run:
    python train.py          # creates models/heart_model.joblib
    streamlit run app.py     # opens the demo in the browser
"""

import os

import joblib
import streamlit as st

from heart_model import CATEGORIES, TRAINING_RANGE, predict_patient

MODEL_PATH = "models/heart_model.joblib"

st.set_page_config(page_title="Heart Disease Risk (student project)", page_icon="❤️")
st.title("Heart Disease Risk Prediction")
st.caption("AI semester project, University of Lahore. Decision support demo only, "
           "NOT a medical diagnosis.")


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


if not os.path.exists(MODEL_PATH):
    st.error("Model not found. Run `python train.py` first, then restart this app.")
    st.stop()

bundle = load_bundle()
metrics = bundle["test_metrics"]
st.sidebar.header("Model")
st.sidebar.write(f"**{bundle['model_name']}**, trained {bundle['trained_on']}")
st.sidebar.write(f"Test ROC-AUC {metrics['roc_auc']}, recall {metrics['recall']}")
threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95,
                              float(bundle["threshold"]), 0.05,
                              help="Lower threshold = fewer missed patients, more false alarms.")

UNKNOWN = "Not measured"


def optional_number(label, col, default, step):
    """Number input with a 'not measured' checkbox (the model imputes it)."""
    c1, c2 = st.columns([3, 1])
    missing = c2.checkbox("Missing", key=f"miss_{col}")
    low, high = TRAINING_RANGE[col]
    value = c1.number_input(f"{label} (training range {low}-{high})",
                            value=default, step=step, disabled=missing)
    return None if missing else value


with st.form("patient"):
    st.subheader("Patient values")
    age = st.number_input("Age (years)", min_value=1, max_value=120, value=54)
    sex = st.selectbox("Sex", CATEGORIES["sex"])
    cp = st.selectbox("Chest pain type", CATEGORIES["cp"])
    trestbps = optional_number("Resting blood pressure (mm Hg)", "trestbps", 130.0, 1.0)
    chol = optional_number("Serum cholesterol (mg/dl)", "chol", 220.0, 1.0)
    thalch = optional_number("Maximum heart rate during exercise", "thalch", 140.0, 1.0)
    oldpeak = optional_number("ST depression (oldpeak)", "oldpeak", 0.5, 0.1)
    fbs = st.selectbox("Fasting blood sugar > 120 mg/dl", [UNKNOWN, "false", "true"])
    exang = st.selectbox("Exercise-induced angina", [UNKNOWN, "false", "true"])
    restecg = st.selectbox("Resting ECG", [UNKNOWN] + CATEGORIES["restecg"])
    slope = st.selectbox("Slope of peak exercise ST segment", [UNKNOWN] + CATEGORIES["slope"])
    thal = st.selectbox("Thallium stress test", [UNKNOWN] + CATEGORIES["thal"])
    submitted = st.form_submit_button("Predict")

if submitted:
    patient = {"age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
               "thalch": thalch, "oldpeak": oldpeak}
    for col, val in [("fbs", fbs), ("exang", exang), ("restecg", restecg),
                     ("slope", slope), ("thal", thal)]:
        patient[col] = None if val == UNKNOWN else val

    result = predict_patient(bundle["pipeline"], patient, threshold)
    for w in result["warnings"]:
        st.warning(w)
    if not result["ok"]:
        for e in result["errors"]:
            st.error(e)
    else:
        p = result["probability"]
        if result["high_risk"]:
            st.error(f"HIGH risk: estimated probability of heart disease {p:.1%}")
        else:
            st.success(f"LOW risk: estimated probability of heart disease {p:.1%}")
        st.progress(p)
        st.info("This tool supports a doctor; it does not replace one. It was trained on "
                "920 patients from 4 hospitals (78% male) and is less reliable for women "
                "and for patients unlike the training data.")
