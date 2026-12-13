import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(
    page_title="House Price Predictor",
    page_icon="🏠",
    layout="wide"
)

# Load trained model
model = joblib.load("models/house_price_model.pkl")

# Load evaluation metrics
with open("outputs/metrics.json") as file:
    metrics = json.load(file)

st.title("🏠 AI House Price Prediction System")

st.write(
    "Predict median house values using Machine Learning."
)

st.sidebar.header("Model Information")
st.sidebar.write("Algorithm: Linear Regression")
st.sidebar.write("Dataset: California Housing")
st.sidebar.write("Input Feature: Median Income")

income = st.slider(
    "Annual Median Household Income ($)",
    min_value=5000,
    max_value=150000,
    value=50000,
    step=1000
)

if st.button("Predict House Price"):

    features = pd.DataFrame({
        "MedInc": [income / 10000]
    })

    prediction = model.predict(features)[0]

    st.success(
        f"Estimated House Value: ${prediction * 100000:,.2f}"
    )

    st.balloons()

st.divider()

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric(
    "R² Score",
    f"{metrics['Testing_R2']:.4f}"
)

col2.metric(
    "Mean Absolute Error",
    f"${metrics['MAE_USD']:,.2f}"
)

col3.metric(
    "RMSE",
    f"${metrics['RMSE_USD']:,.2f}"
)

st.info(
    "Educational model trained on historical California "
    "census data. Not intended for current property valuation."
)