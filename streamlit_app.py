import streamlit as st
import requests
import pandas as pd

st.title("Customer Churn Prediction")

# Create input fields for each feature
st.header("Customer Information")

gender = st.selectbox("Gender", ['Female', 'Male'])
senior_citizen = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ['Yes', 'No'])
dependents = st.selectbox("Dependents", ['Yes', 'No'])
tenure = st.number_input("Tenure (Months)", min_value=0, max_value=72, value=1)
phone_service = st.selectbox("Phone Service", ['No', 'Yes'])
multiple_lines = st.selectbox("Multiple Lines", ['No phone service', 'No', 'Yes'])
internet_service = st.selectbox("Internet Service", ['DSL', 'Fiber optic', 'No'])
online_security = st.selectbox("Online Security", ['No', 'Yes', 'No internet service'])
online_backup = st.selectbox("Online Backup", ['Yes', 'No', 'No internet service'])
device_protection = st.selectbox("Device Protection", ['No', 'Yes', 'No internet service'])
tech_support = st.selectbox("Tech Support", ['No', 'Yes', 'No internet service'])
streaming_tv = st.selectbox("Streaming TV", ['No', 'Yes', 'No internet service'])
streaming_movies = st.selectbox("Streaming Movies", ['No', 'Yes', 'No internet service'])
contract = st.selectbox("Contract", ['Month-to-month', 'One year', 'Two year'])
paperless_billing = st.selectbox("Paperless Billing", ['Yes', 'No'])
payment_method = st.selectbox("Payment Method", ['Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'])
monthly_charges = st.number_input("Monthly Charges", min_value=0.0, value=29.85)
total_charges = st.number_input("Total Charges", min_value=0.0, value=29.85)

# Prediction button
if st.button("Predict Churn"):
    # Create input data dictionary
    input_data = {
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges
    }

    # FastAPI endpoint URL (adjust if running on a different host/port)
    fastapi_url = "http://localhost:8000/predict"

    try:
        # Send POST request to FastAPI
        response = requests.post(fastapi_url, json=input_data)

        # Check response status
        if response.status_code == 200:
            prediction_result = response.json()
            prediction = prediction_result["prediction"]
            prob_no_churn = prediction_result["prediction_probability_no_churn"]
            prob_churn = prediction_result["prediction_probability_churn"]

            # Display results
            st.subheader("Prediction Result:")
            if prediction == 1:
                st.error(f"Prediction: Churn (Probability: {prob_churn:.2f})")
            else:
                st.success(f"Prediction: No Churn (Probability: {prob_no_churn:.2f})")

            st.write(f"Probability of No Churn: {prob_no_churn:.2f}")
            st.write(f"Probability of Churn: {prob_churn:.2f}")

        else:
            st.error(f"Error from FastAPI: {response.status_code} - {response.text}")

    except requests.exceptions.RequestException as e:
        st.error(f"Could not connect to FastAPI. Please ensure it is running at {fastapi_url}. Error: {e}")
