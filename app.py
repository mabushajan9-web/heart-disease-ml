import streamlit as st
import pandas as pd
import joblib
import os


st.title("Heart Disease Prediction")


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "..", "models", "model.pkl")
columns_path = os.path.join(BASE_DIR, "..", "models", "columns.pkl")

model = joblib.load(model_path)
columns = joblib.load(columns_path)

st.subheader("Enter Patient Details")


age = st.number_input("Age", min_value=20, max_value=100, value=50)
sex = st.selectbox("Sex", [0, 1])
restbp = st.number_input("Resting Blood Pressure", min_value=80, max_value=200, value=120)
chol = st.number_input("Cholesterol", min_value=100, max_value=600, value=200)
maxhr = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150)


if st.button("Predict"):
    input_data = {
        "Age": age,
        "Sex": sex,
        "RestBP": restbp,
        "Chol": chol,
        "MaxHR": maxhr
    }

    input_df = pd.DataFrame([input_data])

    
    input_df = input_df.reindex(columns=columns, fill_value=0)

    prediction = model.predict(input_df)[0]

    if prediction == 1:
        st.write("Result: High risk of heart disease")
    else:
        st.write("Result: Low risk of heart disease")