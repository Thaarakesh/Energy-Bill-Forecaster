"""Streamlit app for the Energy Bill Forecaster."""

import os

import joblib
import pandas as pd
import streamlit as st

from model import FEATURES, train_model

st.set_page_config(page_title="Energy Bill Forecaster", page_icon="⚡")
st.title("⚡ Energy Bill Forecaster")
st.write(
    "Predict monthly electricity units and estimate your bill "
    "from household and appliance usage."
)


@st.cache_resource
def load_model():
    if os.path.exists("energy_model.pkl"):
        return joblib.load("energy_model.pkl")
    return train_model()


model = load_model()
data = pd.read_csv("dataset/energy_data.csv")

st.subheader("Enter household details")
month = st.slider("Month", 1, 12, 6)
avg_temp_c = st.slider("Average temperature (°C)", 15.0, 45.0, 32.0)
household_size = st.slider("Household size", 1, 10, 4)
ac_hours = st.slider("AC usage (hours/day)", 0.0, 16.0, 4.0)
fan_hours = st.slider("Fan usage (hours/day)", 0.0, 24.0, 10.0)
appliance_count = st.slider("Number of appliances", 1, 25, 8)
previous_units = st.number_input(
    "Previous month units", min_value=0, max_value=2000, value=220
)
tariff = st.number_input(
    "Tariff per unit (₹)", min_value=0.0, max_value=30.0, value=6.5
)

if st.button("Predict bill"):
    input_data = pd.DataFrame(
        [
            {
                "month": month,
                "avg_temp_c": avg_temp_c,
                "household_size": household_size,
                "ac_hours_per_day": ac_hours,
                "fan_hours_per_day": fan_hours,
                "appliance_count": appliance_count,
                "previous_units": previous_units,
            }
        ],
        columns=FEATURES,
    )
    predicted_units = max(0, float(model.predict(input_data)[0]))
    estimated_bill = predicted_units * tariff

    st.success(f"Predicted consumption: {predicted_units:.0f} units")
    st.success(f"Estimated bill: ₹{estimated_bill:,.2f}")

st.subheader("Consumption pattern in the sample data")
monthly = data.groupby("month")["units_consumed"].mean()
st.line_chart(monthly)
