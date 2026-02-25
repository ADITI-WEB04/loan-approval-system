import streamlit as st
import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score

st.title("🏦 Loan Prediction System")

# Session state for model
if "model" not in st.session_state:
    st.session_state.model = None
if "encoders" not in st.session_state:
    st.session_state.encoders = {}

# Upload dataset
uploaded_file = st.file_uploader("Upload Loan Dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Dataset Preview:")
    st.dataframe(df.head())

    if st.button("Train Model"):
        df_train = df.copy()

        # Encode categorical columns
        encoders = {}
        for col in df_train.select_dtypes(include="object").columns:
            le = LabelEncoder()
            df_train[col] = le.fit_transform(df_train[col])
            encoders[col] = le

        X = df_train.drop("Loan_Status", axis=1)
        y = df_train["Loan_Status"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(n_estimators=200, random_state=42)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        st.success(f"Model Trained Successfully! Accuracy: {acc*100:.2f}%")

        st.session_state.model = model
        st.session_state.encoders = encoders

# Prediction Section
if st.session_state.model is not None:
    st.header("🔍 Check Loan Approval")

    ApplicantIncome = st.number_input("Applicant Income", 0)
    CoapplicantIncome = st.number_input("Coapplicant Income", 0)
    LoanAmount = st.number_input("Loan Amount", 0)
    Loan_Amount_Term = st.selectbox("Loan Term", [180, 240, 300, 360])
    Credit_History = st.selectbox("Credit History", [0, 1])
    Dependents = st.selectbox("Dependents", [0, 1, 2, 3])
    Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
    Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
    Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

    if st.button("Check Approval"):
        input_data = pd.DataFrame([{
            "ApplicantIncome": ApplicantIncome,
            "CoapplicantIncome": CoapplicantIncome,
            "LoanAmount": LoanAmount,
            "Loan_Amount_Term": Loan_Amount_Term,
            "Credit_History": Credit_History,
            "Dependents": Dependents,
            "Education": Education,
            "Self_Employed": Self_Employed,
            "Property_Area": Property_Area
        }])

        # Apply encoders
        for col, le in st.session_state.encoders.items():
            input_data[col] = le.transform(input_data[col])

        prediction = st.session_state.model.predict(input_data)

        if prediction[0] == 1:
            st.success("✅ Loan Approved")
        else:
            st.error("❌ Loan Not Approved")