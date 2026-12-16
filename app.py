
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Heart Disease Prediction",
    page_icon="❤️",
    layout="centered"
)

st.title("❤️ Heart Disease Prediction System")
st.write("Machine Learning based Heart Disease Risk Prediction")
st.info("Enter patient details below to generate a prediction.")

@st.cache_resource
def train_model():
    df = pd.read_csv("cardio_data_processed.csv")

    features = [
        "age_years",
        "gender",
        "height",
        "weight",
        "ap_hi",
        "ap_lo",
        "cholesterol",
        "gluc",
        "smoke",
        "alco",
        "active"
    ]

    X = df[features]
    y = df["cardio"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

    accuracy = accuracy_score(y_test, model.predict(X_test))

    return model, accuracy


try:
    model, accuracy = train_model()

    st.subheader("Patient Information")

    age = st.number_input(
        "Age (Years)", min_value=18, max_value=100, value=30
    )

    gender = st.selectbox(
        "Gender", ["Female", "Male"]
    )

    height = st.number_input(
        "Height (cm)", 100, 220, 165
    )

    weight = st.number_input(
        "Weight (kg)", 25.0, 250.0, 65.0
    )

    st.subheader("Blood Pressure")

    col1, col2 = st.columns(2)

    with col1:
        ap_hi = st.number_input(
            "Systolic BP (mmHg)", 60, 250, 120
        )

    with col2:
        ap_lo = st.number_input(
            "Diastolic BP (mmHg)", 40, 200, 80
        )

    st.subheader("Medical Information")

    cholesterol = st.selectbox(
        "Cholesterol",
        ["Normal", "Above Normal", "Well Above Normal"]
    )

    gluc = st.selectbox(
        "Glucose",
        ["Normal", "Above Normal", "Well Above Normal"]
    )

    smoke = st.selectbox("Smoking", ["No", "Yes"])
    alco = st.selectbox("Alcohol Consumption", ["No", "Yes"])
    active = st.selectbox("Physical Activity", ["Yes", "No"])

    if st.button("Predict Heart Disease Risk", type="primary"):

        if ap_hi <= ap_lo:
            st.error("Systolic BP should be higher than diastolic BP.")
        else:
            input_data = pd.DataFrame([{
                "age_years": age,
                "gender": 1 if gender == "Female" else 2,
                "height": height,
                "weight": weight,
                "ap_hi": ap_hi,
                "ap_lo": ap_lo,
                "cholesterol": cholesterol.index(""),
                "gluc": gluc.index(""),
                "smoke": 1 if smoke == "Yes" else 0,
                "alco": 1 if alco == "Yes" else 0,
                "active": 1 if active == "Yes" else 0
            }])

            prediction = model.predict(input_data)[0]

            st.subheader("Prediction Result")

            if prediction == 1:
                st.error("Higher predicted heart disease risk")
            else:
                st.success("Lower predicted heart disease risk")

            st.caption(
                f"Model test accuracy: {accuracy * 100:.2f}%"
            )

            st.warning(
                "This is an educational ML project, not a medical "
                "diagnostic tool. Consult a qualified healthcare professional."
            )

except Exception as e:
    st.error(f"Application Error: {e}")
