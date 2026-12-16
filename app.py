
import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Heart Disease Prediction", page_icon="❤️")

st.title("❤️ Heart Disease Prediction")
st.write("Machine Learning based prediction using Random Forest")

@st.cache_resource
def train_model():
    df = pd.read_csv("cardio_data_processed.csv")
    target = "cardio"

    if target not in df.columns:
        raise ValueError("Target column 'cardio' not found.")

    X = df.drop(columns=[target])
    y = df[target]

    X = X.select_dtypes(include="number")
    model = RandomForestClassifier(
        n_estimators=100, random_state=42
    )
    model.fit(X, y)
    return model, X

try:
    model, X = train_model()

    st.subheader("Enter Patient Details")
    values = {}

    for col in X.columns:
        values[col] = st.number_input(
            col, value=float(X[col].median())
        )

    if st.button("Predict"):
        result = model.predict(pd.DataFrame([values]))[0]
        if result == 1:
            st.error("Higher predicted heart disease risk")
        else:
            st.success("Lower predicted heart disease risk")

        st.caption("Educational demonstration only, not a medical diagnosis.")

except Exception as e:
    st.error(f"Application error: {e}")
