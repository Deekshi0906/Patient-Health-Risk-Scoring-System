import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import csv
import shap
import matplotlib.pyplot as plt
from fpdf import FPDF

# ---------------- PAGE CONFIG ---------------- #
st.set_page_config(
    page_title="AI Health Risk System",
    page_icon="🏥",
    layout="wide"
)

# ---------------- LOAD MODEL ---------------- #
model = joblib.load("model.pkl")

# ---------------- LOAD CSS ---------------- #
def load_css():
    if os.path.exists("style.css"):
        with open("style.css") as f:
            st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ---------------- HEADER ---------------- #
st.markdown("""
# 🏥 AI Health Risk Prediction System  
### Explainable • Intelligent • Healthcare Analytics Dashboard
""")

# ---------------- INPUT UI ---------------- #
st.subheader("📋 Patient Details")

col1, col2, col3 = st.columns(3)

with col1:
    age = st.number_input("Age", 0, 120)
    male = st.selectbox("Gender (0 = Female, 1 = Male)", [0, 1])
    cigsPerDay = st.number_input("Cigarettes Per Day", 0)
    totChol = st.number_input("Total Cholesterol")

with col2:
    sysBP = st.number_input("Systolic BP")
    diaBP = st.number_input("Diastolic BP")
    BMI = st.number_input("BMI")
    heartRate = st.number_input("Heart Rate")

with col3:
    glucose = st.number_input("Glucose")
    diabetes = st.selectbox("Diabetes (0 = No, 1 = Yes)", [0, 1])
    prevalentHyp = st.selectbox("Hypertension (0 = No, 1 = Yes)", [0, 1])


# ---------------- FUNCTIONS ---------------- #
def predict_risk(input_data):
    prob = model.predict_proba([input_data])[0][1]
    return int(prob * 100)


def risk_level(score):
    if score < 30:
        return "Low Risk 🟢"
    elif score < 60:
        return "Medium Risk 🟡"
    else:
        return "High Risk 🔴"


def save_patient_data(data, score, level):
    file_path = "data/data.csv"
    os.makedirs("data", exist_ok=True)

    file_exists = os.path.isfile(file_path)

    with open(file_path, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        if not file_exists:
            writer.writerow(list(data.keys()) + ["score", "risk_level"])

        writer.writerow(list(data.values()) + [score, level])


# ---------------- SHAP EXPLAINABILITY ---------------- #
def explain_shap(model, input_data):

    st.subheader("🧠 Explainable AI (Feature Impact Analysis)")

    feature_names = [
        "age","male","cigsPerDay","totChol",
        "sysBP","diaBP","BMI","heartRate",
        "glucose","diabetes","prevalentHyp"
    ]

    df_input = pd.DataFrame([input_data], columns=feature_names)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(df_input)

    # ---------------- SAFE CLASS SELECTION ---------------- #
    if isinstance(shap_values, list):
        values = shap_values[1]   # class 1 (risk)
    else:
        values = shap_values

    # ---------------- HANDLE 2D CASE ---------------- #
    values = np.array(values)

    if len(values.shape) == 2:
        values = values[0]   # take first sample

    values = values.flatten()

    # ---------------- SAFETY CHECK ---------------- #
    values = values[:len(feature_names)]  # FORCE MATCH LENGTH

    # ---------------- BUILD DATAFRAME ---------------- #
    explanation_df = pd.DataFrame({
        "Feature": feature_names,
        "Impact": values
    })

    explanation_df = explanation_df.sort_values(
        by="Impact",
        ascending=False
    )

    st.dataframe(explanation_df)

    # ---------------- SIMPLE VISUAL ---------------- #
    st.bar_chart(explanation_df.set_index("Feature"))
# ---------------- PDF GENERATOR ---------------- #
def generate_pdf(patient, score, level):

    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", size=12)

    pdf.cell(200, 10, txt="AI Health Risk Report", ln=True)

    pdf.ln(5)
    pdf.cell(200, 10, txt=f"Risk Score: {score}", ln=True)

    # 🚨 REMOVE EMOJIS SAFELY
    clean_level = (
        level.replace("🟢", "")
             .replace("🟡", "")
             .replace("🔴", "")
             .strip()
    )

    pdf.cell(200, 10, txt=f"Risk Level: {clean_level}", ln=True)

    pdf.ln(5)
    pdf.cell(200, 10, txt="Patient Details:", ln=True)

    for k, v in patient.items():
        pdf.cell(200, 10, txt=f"{k}: {v}", ln=True)

    file_path = "report.pdf"
    pdf.output(file_path)

    return file_path


# ---------------- PREDICTION ---------------- #
st.divider()

if st.button("🔍 Predict Risk"):

    input_data = [
        age,
        male,
        cigsPerDay,
        totChol,
        sysBP,
        diaBP,
        BMI,
        heartRate,
        glucose,
        diabetes,
        prevalentHyp
    ]

    score = predict_risk(input_data)
    level = risk_level(score)

    patient = {
        "age": age,
        "male": male,
        "cigsPerDay": cigsPerDay,
        "totChol": totChol,
        "sysBP": sysBP,
        "diaBP": diaBP,
        "BMI": BMI,
        "heartRate": heartRate,
        "glucose": glucose,
        "diabetes": diabetes,
        "prevalentHyp": prevalentHyp
    }

    save_patient_data(patient, score, level)

    # ---------------- RESULT ---------------- #
    st.success("Prediction Completed 🎉")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Risk Score", score)

    with col2:
        st.metric("Risk Level", level)

    # ---------------- RECOMMENDATION ---------------- #
    st.subheader("💡 Recommendation")

    if score < 30:
        st.success("Maintain healthy lifestyle 👍")
    elif score < 60:
        st.warning("Start exercise + diet control ⚠️")
    else:
        st.error("Immediate doctor consultation required 🚨")

    # ---------------- SHAP ---------------- #
    explain_shap(model, input_data)

    # ---------------- PDF ---------------- #
    pdf_file = generate_pdf(patient, score, level)

    with open(pdf_file, "rb") as f:
        st.download_button(
            "⬇ Download Medical Report (PDF)",
            f,
            file_name="health_report.pdf"
        )


# ---------------- DASHBOARD ---------------- #
st.divider()
st.subheader("📊 Patient History Dashboard")

file_path = "data/data.csv"

if os.path.exists(file_path):

    df = pd.read_csv(file_path)

    if len(df) > 0:

        st.dataframe(df, use_container_width=True)

        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📈 Risk Distribution")
            st.bar_chart(df["risk_level"].value_counts())

        with col2:
            st.subheader("📉 Score Trend")
            st.line_chart(df["score"])

    else:
        st.warning("No data available yet.")

else:
    st.info("Click 'Predict Risk' to generate patient data.")