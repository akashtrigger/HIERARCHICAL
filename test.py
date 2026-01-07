import streamlit as st
import pickle
import numpy as np

# -------------------------
# PAGE CONFIG
# -------------------------
st.set_page_config(
    page_title="KNN Prediction App",
    page_icon="🤖",
    layout="centered"
)

st.title("🤖 hierarchical Cluster Prediction")
st.write("Enter your details below to get a prediction.")

st.divider()

# -------------------------
# LOAD MODEL AND SCALER
# -------------------------
@st.cache_data
def load_artifacts():
    try:
        knn_model = pickle.load(open("knn_model.pkl", "rb"))
        scaler = pickle.load(open("scaler.pkl", "rb"))
        return knn_model, scaler
    except FileNotFoundError as e:
        st.error(f"Model or scaler file not found: {e}")
        return None, None

model, scaler = load_artifacts()

# -------------------------
# USER INPUT
# -------------------------
if model and scaler:
    st.subheader("Input Features")
    
    # Example features: adjust according to your dataset
    age = st.number_input("Age", min_value=0, max_value=100, value=25)
    hours = st.number_input("work Hours", min_value=0, max_value=24, value=5)
    income = st.number_input("Income", min_value=0, max_value=100000, value=30000)

    user_input = np.array([[age, hours, income]])

    if st.button("Predict"):
        # Scale the input first
        input_scaled = scaler.transform(user_input)

        # Make prediction
        prediction = model.predict(input_scaled)

        # Display result
        st.success(f"Belong to cluster: {prediction[0]}")
else:
    st.warning("Please make sure 'knn_model.pkl' and 'scaler.pkl' exist in the same folder.")
