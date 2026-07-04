"""
STEP 5: Live demo dashboard
------------------------------
This turns our model into an actual clickable web app, using a tool called
Streamlit. You don't need to know web development (HTML/CSS/JavaScript) at
all - Streamlit lets you build a web page using plain Python.

To run this file, you do NOT use "python3 05_dashboard.py" like before.
Instead, in your terminal, type:

    streamlit run 05_dashboard.py

This will open a web browser tab automatically, showing your dashboard.
"""

import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ---------- Page setup ----------

st.set_page_config(page_title="Patient Deterioration Monitor", layout="wide")
st.title(" Early Warning Dashboard")
st.caption("A simulated deterioration monitoring system, built on wearable-style vitals data")

# ---------- Load data and train model (same as before) ----------
# We use @st.cache_data so Streamlit doesn't retrain the model every single
# time you click something on the page - it trains ONCE and remembers.

@st.cache_data
def load_data_and_train():
    full_data = pd.read_csv("patient_vitals.csv")
    features = pd.read_csv("patient_features.csv")

    feature_columns = ["heart_rate_mean", "heart_rate_trend", "resp_rate_mean",
                        "resp_rate_trend", "spo2_mean", "spo2_trend", "temp_mean", "temp_trend"]

    X = features[feature_columns]
    y = features["deteriorated"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    return full_data, features, model, feature_columns

full_data, features, model, feature_columns = load_data_and_train()

# ---------- Sidebar controls ----------

st.sidebar.header("Controls")

patient_list = sorted(features["patient_id"].unique())
selected_patient = st.sidebar.selectbox("Select a patient", patient_list)

alert_threshold = st.sidebar.slider(
    "Alert threshold (risk %)", min_value=0, max_value=100, value=50, step=5
) / 100

st.sidebar.markdown("---")
st.sidebar.write("Lower threshold = more sensitive, more false alarms")
st.sidebar.write("Higher threshold = fewer alarms, might miss real cases")

# ---------- Get this patient's data ----------

patient_vitals = full_data[full_data["patient_id"] == selected_patient]
patient_features = features[features["patient_id"] == selected_patient][feature_columns]

# Ask the model for this patient's risk score
risk_score = model.predict_proba(patient_features)[0][1]  # [0][1] = first patient, "deteriorating" probability

# ---------- Top row: risk score + alert ----------

col1, col2, col3 = st.columns(3)

col1.metric("Risk Score", f"{risk_score*100:.0f}%")
col2.metric("Alert Threshold", f"{alert_threshold*100:.0f}%")

if risk_score >= alert_threshold:
    col3.error("🚨 ALERT: High deterioration risk")
else:
    col3.success("✅ Stable")

# ---------- Charts: vitals over time ----------

st.subheader(f"Patient {selected_patient} — Vitals Over Time (first 10 hours used for prediction)")

tab1, tab2, tab3, tab4 = st.tabs(["Heart Rate", "Resp Rate", "SpO2", "Temperature"])

with tab1:
    st.line_chart(patient_vitals.set_index("hour")["heart_rate"])
with tab2:
    st.line_chart(patient_vitals.set_index("hour")["resp_rate"])
with tab3:
    st.line_chart(patient_vitals.set_index("hour")["spo2"])
with tab4:
    st.line_chart(patient_vitals.set_index("hour")["temp"])

# ---------- Show the actual outcome (for demo purposes) ----------

actual_outcome = "Deteriorated" if patient_vitals["deteriorated"].iloc[0] == 1 else "Stayed Stable"
st.info(f"(For demo purposes) This patient's real recorded outcome was: **{actual_outcome}**")
