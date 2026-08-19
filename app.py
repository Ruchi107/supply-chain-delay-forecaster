"""
Streamlit web app for the Supply Chain Delay & Inventory Risk Forecaster.
Run with: streamlit run app.py
(train_model.py must be run first to produce model.pkl and scaler.pkl)
"""

import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Supply Chain Delay Forecaster", page_icon="📦")

model = joblib.load("model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("📦 Supply Chain Delay & Inventory Risk Forecaster")
st.write(
    "Predicts actual shipping days from order details, so at-risk shipments "
    "can be flagged before they arrive late."
)

scheduled_days = st.number_input("Days for shipment (scheduled)", 0, 10, 4)
quantity = st.number_input("Order Item Quantity", 1, 50, 5)
discount = st.number_input("Order Item Discount ($)", 0.0, 500.0, 10.0)
price = st.number_input("Order Item Product Price ($)", 0.0, 2000.0, 100.0)
late_risk = st.selectbox("Late Delivery Risk (historical flag)", [0, 1])

if st.button("Predict Delay"):
    X = np.array([[scheduled_days, quantity, discount, price, late_risk]])
    X_scaled = scaler.transform(X)
    pred = model.predict(X_scaled)[0]

    st.success(f"Predicted actual shipping days: **{pred:.2f}**")

    if pred > scheduled_days:
        st.warning(
            f"⚠️ Predicted to arrive {pred - scheduled_days:.1f} days late — "
            "consider expediting or holding safety stock."
        )
    else:
        st.info("✅ On track for on-time delivery.")

st.caption("Model: trained on the DataCo Smart Supply Chain dataset.")
