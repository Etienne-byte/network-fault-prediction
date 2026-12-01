
import streamlit as st
import joblib
import pandas as pd

# Load saved model
bundle = joblib.load("fault_model.joblib")

model = bundle["model"]
features = bundle["features"]
threshold = bundle["threshold"]

# App title
st.title("📡 Network Site Fault Prediction")
st.write("Enter the network site information to estimate the probability of a fault next month.")

# Input fields
st.header("Site Information")

district = st.selectbox(
    "District",
    ["Rusizi", "Gasabo", "Huye"]
)

technology = st.selectbox(
    "Technology",
    ["2G", "3G", "4G", "5G"]
)

vendor = st.selectbox(
    "Vendor",
    ["VendorA", "VendorB", "VendorC"]
)

backup_power = st.selectbox(
    "Backup Power",
    ["No backup", "Generator", "Battery"]
)

users = st.number_input(
    "Number of users",
    min_value=0,
    value=1000
)

traffic_gb_day = st.number_input(
    "Daily traffic (GB)",
    min_value=0.0,
    value=500.0
)

avg_signal_dbm = st.number_input(
    "Average signal (dBm)",
    min_value=-150,
    max_value=0,
    value=-85
)

temperature_c = st.number_input(
    "Temperature (°C)",
    min_value=-10,
    max_value=60,
    value=30
)

power_outages_month = st.number_input(
    "Power outages per month",
    min_value=0,
    value=2
)

site_age_years = st.number_input(
    "Site age (years)",
    min_value=0,
    value=5
)

# Prediction button
if st.button("Predict Fault Risk"):

    # Prepare input data
    input_data = pd.DataFrame([{
        "district": district,
        "technology": technology,
        "vendor": vendor,
        "backup_power": backup_power,
        "users": users,
        "traffic_gb_day": traffic_gb_day,
        "avg_signal_dbm": avg_signal_dbm,
        "temperature_c": temperature_c,
        "power_outages_month": power_outages_month,
        "site_age_years": site_age_years
    }])

    # Match model feature order
    input_data = input_data[features]

    # Predict probability
    probability = model.predict_proba(input_data)[0][1]

    # Classify using threshold
    prediction = int(probability >= threshold)

    # Display result
    st.subheader("Prediction Results")

    st.metric(
        "Fault Probability",
        f"{probability:.2%}"
    )

    if prediction == 1:
        st.error("⚠️ HIGH RISK: A fault is predicted.")
        st.write(
            "Action: Schedule preventive maintenance, "
            "inspect power backup, and check site equipment."
        )
    else:
        st.success("✅ LOW RISK: No fault is predicted.")
        st.write(
            "Action: Continue routine monitoring "
            "and scheduled maintenance."
        )
