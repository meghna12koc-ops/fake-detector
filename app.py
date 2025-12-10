import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load model & feature columns
model = joblib.load("insta_fake_model.joblib")
feature_cols = joblib.load("insta_feature_cols.joblib")

st.title("Instagram Fake Account Detector")
st.write("This app predicts whether an Instagram profile is REAL or FAKE using a Random Forest model.")

# Input fields for all features
user_input = {}
for col in feature_cols:
    user_input[col] = st.number_input(f"{col}", value=0.0)

# Prediction
if st.button("Predict"):
    df = pd.DataFrame([user_input])[feature_cols]
    pred = model.predict(df)[0]
    prob = model.predict_proba(df)[0][1]  # probability of fake

    if pred == 1:
        st.error(f"FAKE Account Detected! (Probability: {prob*100:.2f}%)")
    else:
        st.success(f"REAL Account (Fake Probability: {prob*100:.2f}%)")
