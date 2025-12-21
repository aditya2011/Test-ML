import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

st.title("Wellness Tourism Package Prediction")

# Load model from Hugging Face Model Hub
model_path = hf_hub_download(
    repo_id="adityasharma2011/tourism-model",
    filename="model.pkl"
)

model = joblib.load(model_path)

st.subheader("Enter Customer Details")

age = st.number_input("Age", min_value=18, max_value=80)
monthly_income = st.number_input("Monthly Income", min_value=0)
number_of_trips = st.number_input("Number of Trips", min_value=0)
pitch_score = st.slider("Pitch Satisfaction Score", 1, 5)

if st.button("Predict"):
    input_df = pd.DataFrame([{
        "Age": age,
        "MonthlyIncome": monthly_income,
        "NumberOfTrips": number_of_trips,
        "PitchSatisfactionScore": pitch_score
    }])

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.success("✅ Customer is likely to purchase the Wellness Package")
    else:
        st.warning("❌ Customer is unlikely to purchase the Wellness Package")
