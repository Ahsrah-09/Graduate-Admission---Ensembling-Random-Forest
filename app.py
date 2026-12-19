"""Streamlit app: predict the chance of graduate admission.

Run `python train_model.py` first to create model.joblib.
"""
import joblib
import pandas as pd
import streamlit as st

FEATURES = ["GRE Score", "TOEFL Score", "University Rating", "SOP", "LOR", "CGPA", "Research"]

model = joblib.load("model.joblib")

st.title("Chance of Admission Predictor")

gre = st.number_input("GRE Score (260 to 340)", min_value=260.0, max_value=340.0, value=316.0, step=1.0)
toefl = st.number_input("TOEFL Score (0 to 120)", min_value=0.0, max_value=120.0, value=107.0, step=1.0)
rating = st.selectbox("University Rating", [1, 2, 3, 4, 5], index=2)
sop = st.number_input("SOP strength (1 to 5)", min_value=1.0, max_value=5.0, value=3.5, step=0.5)
lor = st.number_input("LOR strength (1 to 5)", min_value=1.0, max_value=5.0, value=3.5, step=0.5)
cgpa = st.number_input("CGPA (out of 10)", min_value=1.0, max_value=10.0, value=8.5, step=0.01)
research = st.selectbox("Research experience (0 = no, 1 = yes)", [0, 1], index=1)

if st.button("Predict"):
    row = pd.DataFrame([[gre, toefl, rating, sop, lor, cgpa, research]], columns=FEATURES)
    chance = float(model.predict(row)[0])
    st.write(f"Estimated chance of admission: **{chance:.1%}**")
