"""
Exploratory Data Analysis for the DataCo Smart Supply Chain dataset.
Run this before train_model.py to understand the data.
Produces console output + saved PNG plots for your report/notebook.
"""

import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("supply_chain.csv", encoding="latin-1")

print("Shape:", df.shape)
print("\nMissing values (top 10 columns):")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\nDelivery Status counts:")
print(df["Delivery Status"].value_counts())

print("\nSummary stats for shipping days:")
print(df[["Days for shipment (scheduled)", "Days for shipping (real)"]].describe())

# Distribution of actual shipping delay
plt.figure(figsize=(7, 4))
df["Days for shipping (real)"].plot(kind="hist", bins=15, edgecolor="black")
plt.title("Distribution of Actual Shipping Days")
plt.xlabel("Days for shipping (real)")
plt.tight_layout()
plt.savefig("eda_shipping_days_distribution.png", dpi=150)
print("\nSaved eda_shipping_days_distribution.png")

# Late delivery risk balance
plt.figure(figsize=(5, 4))
df["Late_delivery_risk"].value_counts().plot(kind="bar")
plt.title("Late Delivery Risk (0 = on time, 1 = at risk)")
plt.xlabel("Late_delivery_risk")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig("eda_late_risk_balance.png", dpi=150)
print("Saved eda_late_risk_balance.png")
