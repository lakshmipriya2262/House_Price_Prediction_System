import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏡",
    layout="wide"
)

# Load trained model
model_data = joblib.load("models/house_price_model.pkl")
coefficients = model_data["coefficients"]
columns = model_data["columns"]

# Custom styling
st.markdown("""
<style>
.stApp {
    background-color: #F5F2FA;
}
.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #39245E;
}
.subtitle {
    color: #777087;
    font-size: 17px;
}
div.stButton > button {
    background-color: #7950C9;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: bold;
    border: none;
}
div.stButton > button:hover {
    background-color: #5E3BA6;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# Header
st.markdown('<div class="main-title">🏡House Price Prediction</div>',
            unsafe_allow_html=True)
st.markdown(
    '<div class="subtitle">House Price Prediction · Chennai</div>',
    unsafe_allow_html=True
)

st.divider()

# Introduction
st.subheader("Property Details")
st.write("Enter the property information to estimate its market price.")

left, right = st.columns(2)

with left:
    location_options = [
    column.replace("Location_", "")
    for column in columns
    if column.startswith("Location_")
]
    location = st.selectbox(
    "📍 Property Location",
    sorted(location_options)
)

    area = st.number_input(
        "📐 Total Area (sq.ft)",
        min_value=100,
        max_value=10000,
        value=1000
    )

with right:
    baths = st.number_input(
        "🛁 Number of Bathrooms",
        min_value=1,
        max_value=10,
        value=2
    )

    balcony = st.selectbox(
        "🌿 Balcony",
        ["Yes", "No"]
    )

st.divider()

# Prediction
if st.button("✨ Predict House Price", type="primary",
             use_container_width=True):

    input_data = {column: 0 for column in columns}

    input_data["Total_Area"] = area
    input_data["Baths"] = baths

    location_column = "Location_" + location
    balcony_column = "Balcony_" + balcony

    if location_column in input_data:
        input_data[location_column] = 1

    if balcony_column in input_data:
        input_data[balcony_column] = 1

    input_values = np.array(
        [1] + list(input_data.values()),
        dtype=float
    )

    predicted_log_price = input_values @ coefficients
    predicted_price = np.expm1(predicted_log_price)

    st.success("Prediction completed successfully!")

    st.metric(
        label="Estimated House Price",
        value=f"₹ {predicted_price:,.0f}"
    )

    st.caption(
        "This estimate is based on the trained dataset "
        "and is not a guaranteed market price."
    )

st.divider()