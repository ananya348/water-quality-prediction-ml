
import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(
    page_title="Water Quality Prediction",
    page_icon="💧",
    layout="centered"
)

# Load trained model and features
model = joblib.load("water_quality_model.pkl")
features = joblib.load("water_quality_features.pkl")

# Application title
st.title("💧 Water Quality Prediction System")

st.write(
    "Enter the water-quality parameters below "
    "to predict water potability using Machine Learning."
)

st.divider()

# Input form
st.subheader("Enter Water Quality Parameters")

with st.form("water_quality_form"):

    ph = st.number_input("pH", value=7.0, format="%.3f")

    hardness = st.number_input(
        "Hardness", value=200.0, format="%.3f"
    )

    solids = st.number_input(
        "Solids", value=20000.0, format="%.3f"
    )

    chloramines = st.number_input(
        "Chloramines", value=7.0, format="%.3f"
    )

    sulfate = st.number_input(
        "Sulfate", value=330.0, format="%.3f"
    )

    conductivity = st.number_input(
        "Conductivity", value=400.0, format="%.3f"
    )

    organic_carbon = st.number_input(
        "Organic Carbon", value=14.0, format="%.3f"
    )

    trihalomethanes = st.number_input(
        "Trihalomethanes", value=65.0, format="%.3f"
    )

    turbidity = st.number_input(
        "Turbidity", value=4.0, format="%.3f"
    )

    submitted = st.form_submit_button(
        "Predict Water Quality"
    )

# Prediction
if submitted:

    input_data = pd.DataFrame(
        [[
            ph,
            hardness,
            solids,
            chloramines,
            sulfate,
            conductivity,
            organic_carbon,
            trihalomethanes,
            turbidity
        ]],
        columns=features
    )

    prediction = model.predict(input_data)[0]

    st.divider()
    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Prediction: Potable Water")
    else:
        st.error("Prediction: Non-Potable Water")

    # Display estimated probability
    probabilities = model.predict_proba(input_data)[0]
    classes = model.named_steps["classifier"].classes_

    potable_index = list(classes).index(1)
    potable_probability = probabilities[potable_index] * 100

    st.metric(
        "Estimated Potable Class Probability",
        f"{potable_probability:.2f}%"
    )

    st.caption(
        "This is a machine-learning estimate, not a "
        "certification of drinking-water safety. "
        "Laboratory testing is essential."
    )

st.divider()

st.caption(
    "VOIS AICTE Batch 2 | Water Quality Prediction and Analysis"
)
