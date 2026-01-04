# =====================================
# app.py
# =====================================
import streamlit as st
import numpy as np
import joblib

# =====================================
# 1. Load trained KMeans model
# =====================================
kmeans_model = joblib.load("kmeans_model.joblib")

st.title("🟢 KMeans Cluster Prediction App")
st.write("Enter features to predict cluster label")

# =====================================
# 2. User Inputs
# =====================================
# Example for Boston Housing features
# Adjust number and names according to your trained KMeans dataset
CRIM = st.number_input("CRIM: per capita crime rate by town", value=0.1)
ZN = st.number_input("ZN: proportion of residential land zoned", value=0.0)
INDUS = st.number_input("INDUS: proportion of non-retail business acres", value=10.0)
CHAS = st.number_input("CHAS: Charles River dummy variable (0 or 1)", value=0)
NOX = st.number_input("NOX: nitric oxides concentration (0-1)", value=0.5)
RM = st.number_input("RM: average number of rooms per dwelling", value=6.0)
AGE = st.number_input("AGE: proportion of owner-occupied units built prior to 1940", value=60.0)
DIS = st.number_input("DIS: weighted distances to employment centers", value=4.0)
RAD = st.number_input("RAD: index of accessibility to highways", value=1.0)
TAX = st.number_input("TAX: full-value property-tax rate", value=300.0)
PTRATIO = st.number_input("PTRATIO: pupil-teacher ratio by town", value=16.0)
B = st.number_input("B: 1000(Bk - 0.63)^2 where Bk is proportion of blacks", value=390.0)
LSTAT = st.number_input("LSTAT: % lower status of the population", value=12.0)

# =====================================
# 3. Button to predict cluster
# =====================================
if st.button("Predict Cluster"):
    # Prepare input array
    features = np.array([[CRIM, ZN, INDUS, CHAS, NOX, RM, AGE, DIS, RAD, TAX, PTRATIO, B, LSTAT]])
    
    # Predict cluster label
    cluster_label = kmeans_model.predict(features)[0]
    
    st.success(f"Predicted Cluster Label: {cluster_label}")
