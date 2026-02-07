import streamlit as st
import numpy as np
import joblib

# Page configuration
st.set_page_config(
    page_title="Diabetes Prediction App",
    page_icon="🩺",
    layout="centered"
)

# Custom CSS styling
st.markdown("""
    <style>
        .main {
            background-color: #f4f6f9;
        }
        .stButton>button {
            background-color: #4CAF50;
            color: white;
            border-radius: 8px;
            height: 3em;
            width: 100%;
            font-size: 16px;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
        .result-box {
            padding: 20px;
            border-radius: 10px;
            text-align: center;
            font-size: 20px;
            font-weight: bold;
        }
    </style>
""", unsafe_allow_html=True)

# Load model and scaler
model = joblib.load("diabetes_model.pkl")
scaler = joblib.load("scaler.pkl")

# Header
st.title("🩺 Diabetes Risk Prediction System")
st.markdown("### Enter Patient Medical Details")

st.markdown("---")

# Create two columns
col1, col2 = st.columns(2)

with col1:
    pregnancies = st.number_input("Pregnancies", 0, 20, 1)
    glucose = st.number_input("Glucose Level", 0, 200, 120)
    blood_pressure = st.number_input("Blood Pressure", 0, 150, 70)
    skin_thickness = st.number_input("Skin Thickness", 0, 100, 20)

with col2:
    insulin = st.number_input("Insulin", 0, 900, 80)
    bmi = st.number_input("BMI", 0.0, 70.0, 25.0)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
    age = st.number_input("Age", 1, 120, 30)

st.markdown("---")

if st.button("🔍 Predict Diabetes Risk"):
    
    input_data = np.array([[pregnancies, glucose, blood_pressure,
                            skin_thickness, insulin, bmi, dpf, age]])

    scaled_data = scaler.transform(input_data)

    prediction = model.predict(scaled_data)
    probability = model.predict_proba(scaled_data)

    if prediction[0] == 1:
        st.error("⚠ High Risk of Diabetes")
        st.write(f"Confidence: {round(probability[0][1]*100, 2)}%")
    else:
        st.success("✅ Low Risk of Diabetes")
        st.write(f"Confidence: {round(probability[0][0]*100, 2)}%")

st.markdown("---")
st.caption("Model trained using RandomForestClassifier | Deployed with Streamlit")

