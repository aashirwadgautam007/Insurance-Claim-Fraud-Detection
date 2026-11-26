"""Streamlit interface for the Insurance Claim Fraud Detection project."""
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "fraud_detection_pipeline.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

st.set_page_config(page_title="Insurance Claim Fraud Detection", page_icon="🛡️", layout="wide")
st.title("🛡️ Insurance Claim Fraud Detection")
st.caption("A machine-learning prototype that estimates whether a motor-insurance claim should be reviewed.")

st.warning(
    "Educational demonstration only: the included dataset is synthetic. A high score is not proof of fraud "
    "and must never be used as the sole reason to reject or delay a real insurance claim."
)

if not MODEL_PATH.exists() or not METADATA_PATH.exists():
    st.error("The trained model is not available yet. Open the project folder and run: `python src/train_model.py`")
    st.stop()

@st.cache_resource
def load_assets():
    model = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return model, metadata

model, metadata = load_assets()
threshold = float(metadata["decision_threshold"])

with st.sidebar:
    st.header("Model information")
    st.write(f"**Selected algorithm:** {metadata['selected_model']}")
    st.write(f"**Decision threshold:** {threshold:.3f}")
    st.write(f"**Training data:** {metadata['dataset_type']}")
    st.divider()
    st.caption("The threshold was selected using validation data. Final metrics were calculated on a held-out test set.")

st.subheader("Enter claim details")
st.write("Fill in the claim information below, then select **Analyse claim**.")

with st.form("claim_form"):
    c1, c2, c3 = st.columns(3)
    with c1:
        age = st.number_input("Customer age", min_value=18, max_value=100, value=34, step=1)
        gender = st.selectbox("Gender", ["Female", "Male", "Other"])
        policy_type = st.selectbox("Policy type", ["Comprehensive", "Third Party", "Collision Only"])
        vehicle_age = st.number_input("Vehicle age (years)", min_value=0, max_value=40, value=5, step=1)
        vehicle_ownership = st.selectbox("Vehicle ownership", ["Own", "Finance", "Lease"])
    with c2:
        accident_severity = st.selectbox("Accident severity", ["Minor", "Moderate", "Major"])
        incident_hour = st.slider("Incident hour (24-hour clock)", 0, 23, 14)
        claim_amount = st.number_input("Claim amount (₹)", min_value=1000, max_value=2000000, value=75000, step=1000)
        annual_premium = st.number_input("Annual premium (₹)", min_value=1000, max_value=200000, value=18000, step=500)
        days_to_report = st.number_input("Days taken to report", min_value=0, max_value=90, value=2, step=1)
    with c3:
        police_report = st.selectbox("Police report filed?", ["Yes", "No"])
        witness_present = st.selectbox("Witness present?", ["Yes", "No"])
        previous_claims = st.number_input("Previous claims", min_value=0, max_value=20, value=0, step=1)
        customer_tenure_years = st.number_input("Customer tenure (years)", min_value=0.0, max_value=50.0, value=4.0, step=0.5)
        address_change_6m = st.selectbox("Address changed in last 6 months?", ["No", "Yes"])
        claim_channel = st.selectbox("Claim submission channel", ["Online", "Agent", "Phone"])

    submitted = st.form_submit_button("Analyse claim", type="primary", use_container_width=True)

if submitted:
    claim = pd.DataFrame([{
        "age": age,
        "gender": gender,
        "policy_type": policy_type,
        "vehicle_age": vehicle_age,
        "accident_severity": accident_severity,
        "incident_hour": incident_hour,
        "claim_amount": claim_amount,
        "annual_premium": annual_premium,
        "days_to_report": days_to_report,
        "police_report": police_report,
        "witness_present": witness_present,
        "previous_claims": previous_claims,
        "customer_tenure_years": customer_tenure_years,
        "address_change_6m": address_change_6m,
        "vehicle_ownership": vehicle_ownership,
        "claim_channel": claim_channel,
    }])
    probability = float(model.predict_proba(claim)[0, 1])
    flagged = probability >= threshold

    st.divider()
    st.subheader("Screening result")
    metric_col, result_col = st.columns([1, 2])
    with metric_col:
        st.metric("Estimated fraud risk score", f"{probability * 100:.1f}%")
        st.progress(min(max(probability, 0.0), 1.0))
    with result_col:
        if flagged:
            st.error("Flag for further investigation")
            st.write("This claim's estimated score is at or above the model's review threshold.")
        else:
            st.success("Below the investigation threshold")
            st.write("This claim's estimated score is below the model's review threshold.")
    st.info(
        f"Model threshold: {threshold * 100:.1f}%. The result is a prioritisation aid only; "
        "a trained claims professional must review supporting evidence and apply the insurer's procedures."
    )

with st.expander("View held-out test-set evaluation"):
    metrics = metadata["test_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Precision", f"{metrics['precision']:.3f}")
    m2.metric("Recall", f"{metrics['recall']:.3f}")
    m3.metric("F1 score", f"{metrics['f1_score']:.3f}")
    m4.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    st.caption("Precision, recall, F1 and ranking metrics are more informative than accuracy alone when fraud labels are uncommon.")
    st.write("Confusion matrix — rows are actual labels; columns are predicted labels.")
    st.dataframe(pd.DataFrame(
        metrics["confusion_matrix"],
        index=["Actual: not flagged", "Actual: fraud-labelled"],
        columns=["Predicted: not flagged", "Predicted: fraud-labelled"],
    ), use_container_width=True)
