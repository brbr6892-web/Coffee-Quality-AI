
from pathlib import Path
import streamlit as st
import pandas as pd
import joblib

# Load trained models

folder = Path(__file__).parent

knn = joblib.load(folder / "knn_model.pkl")
linear = joblib.load(folder / "linear_model.pkl")
mlp = joblib.load(folder / "mlp_model.pkl")
scaler = joblib.load(folder / "scaler.pkl")


# Website settings

st.set_page_config(
    page_title="Coffee Quality AI",
    page_icon="☕",
    layout="wide"
)

st.title("☕ Coffee Quality AI")
st.write("Predict coffee quality using machine learning.")
st.divider()


# Sidebar

st.sidebar.title("Coffee Quality AI")
st.sidebar.write("Artificial Intelligence Project")
st.sidebar.write("Umm Al-Qura University")

st.sidebar.header("AI Models")
st.sidebar.write("• K-Nearest Neighbors")
st.sidebar.write("• Linear Regression")
st.sidebar.write("• Neural Network (MLP)")


# User inputs

st.header("Coffee Characteristics")

with st.form("coffee_form"):

    col1, col2 = st.columns(2)

    with col1:

        aroma = st.number_input("Aroma", 0.0, 10.0, 8.0)
        flavor = st.number_input("Flavor", 0.0, 10.0, 7.5)
        aftertaste = st.number_input("Aftertaste", 0.0, 10.0, 7.8)
        acidity = st.number_input("Acidity", 0.0, 10.0, 8.0)

    with col2:

        body = st.number_input("Body", 0.0, 10.0, 8.0)
        balance = st.number_input("Balance", 0.0, 10.0, 7.0)
        moisture = st.number_input("Moisture", 0.0, 1.0, 0.12, step=0.01)
        altitude = st.number_input("Altitude (meters)", 100, 5000, 1500)

    predict = st.form_submit_button("Predict Coffee Quality")


# Prediction

if predict:

    new_coffee = pd.DataFrame({

        "Aroma": [aroma],
        "Flavor": [flavor],
        "Aftertaste": [aftertaste],
        "Acidity": [acidity],
        "Body": [body],
        "Balance": [balance],
        "Moisture": [moisture],
        "altitude_mean_meters": [altitude]

    })

    new_coffee_scaled = scaler.transform(new_coffee)

    knn_score = knn.predict(new_coffee_scaled)[0]
    linear_score = linear.predict(new_coffee_scaled)[0]
    mlp_score = mlp.predict(new_coffee_scaled)[0]

    combined_score = (knn_score + linear_score + mlp_score) / 3


    # Display results

    st.divider()
    st.header("Prediction Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("KNN", f"{knn_score:.2f}")
    col2.metric("Linear Regression", f"{linear_score:.2f}")
    col3.metric("Neural Network", f"{mlp_score:.2f}")

    st.subheader("Combined Score")

    st.metric("Estimated Coffee Quality", f"{combined_score:.2f} / 100")

    if any(not 0 <= score <= 100 for score in
           [knn_score, linear_score, mlp_score]):

        st.warning("Prediction outside the expected score range.")

    elif combined_score >= 80:

        st.success("Estimated Specialty Coffee")

    else:

        st.info("Estimated Regular Coffee")


    # Comparison chart

    results = pd.DataFrame({

        "Model": ["KNN", "Linear Regression", "MLP"],
        "Score": [knn_score, linear_score, mlp_score]

    })

    st.subheader("Models Comparison")

    st.bar_chart(results.set_index("Model"))

    st.caption("Estimated scores, not a certified coffee assessment.")


st.divider()
st.caption("Coffee Quality Prediction | AI3101 | UQU")
