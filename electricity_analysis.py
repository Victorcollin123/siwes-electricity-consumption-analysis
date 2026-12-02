"""
Electricity Consumption Analysis — SIWES Project
Olisa Power Tech, Nnewi — data from daily electricity-consumption records.

Demonstrates the full workflow from the SIWES report (Chapters 3.2–3.5):
  1. Data transformation & cleaning (Pandas)
  2. Descriptive analysis (mean, median, standard deviation)
  3. Regression — predict daily consumption (scikit-learn)
  4. Classification — high vs low demand days (scikit-learn)
  5. Clustering — group similar usage days with K-Means + PCA (scikit-learn)
  6. Visualisation (Matplotlib)

Run:  venv/bin/python electricity_analysis.py
Data: data/electricity_consumption.csv (synthetic worked-example records,
      modelled on the electricity-consumption example in the report)
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, accuracy_score, precision_score, recall_score, f1_score

RAW = "data/electricity_consumption.csv"

# ---------------------------------------------------------------- 1. Load
df = pd.read_csv(RAW)
print(f"Raw records: {len(df)}")

# ------------------------------------------- 2. Clean & transform (Ch. 3.2)
# Two formats appear in the raw file ("2026-01-05" and "05/01/2026"):
# parse each explicitly so no day/month swap can happen.
df["date"] = pd.to_datetime(df["date"], format="%Y-%m-%d", errors="coerce").fillna(
    pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce"))
df = df.drop_duplicates()                                   # duplicate records
df["units_kwh"] = df["units_kwh"].fillna(
    df.groupby("equipment")["units_kwh"].transform("median"))  # missing values
df = df[df["units_kwh"] > 0]                                # invalid readings
df = df.sort_values("date").reset_index(drop=True)
print(f"Clean records: {len(df)}  |  {df['date'].min().date()} to {df['date'].max().date()}")

# Monthly totals (daily records grouped by month)
df["month"] = df["date"].dt.to_period("M")
monthly = df.groupby("month")["units_kwh"].sum()

# ------------------------------------------------ 3. Descriptive (Ch. 3.3)
summary = df.groupby("equipment")["units_kwh"].agg(["mean", "median", "std", "count"])
print("\nDescriptive statistics by equipment (kWh):")
print(summary.round(2).to_string())

# ------------------------------------------------------ 4. Charts (Ch. 3.6)
plt.figure(figsize=(9, 4))
monthly.plot(marker="o")
plt.title("Monthly Electricity Consumption")
plt.ylabel("Total kWh")
plt.tight_layout()
plt.savefig("charts/monthly_trend.png")

plt.figure(figsize=(9, 4))
summary["mean"].plot(kind="bar")
plt.title("Average Daily Consumption by Equipment")
plt.ylabel("Mean kWh")
plt.tight_layout()
plt.savefig("charts/equipment_mean.png")

# --------------------------------------------- 5. Regression (Ch. 3.5.1)
# Predict daily consumption from temperature and equipment type.
X = pd.get_dummies(df[["temperature_c", "equipment"]], columns=["equipment"], drop_first=True)
y = df["units_kwh"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
reg = LinearRegression().fit(X_train, y_train)
mae = mean_absolute_error(y_test, reg.predict(X_test))
print(f"\nRegression (LinearRegression) — mean absolute error: {mae:.2f} kWh")

# ------------------------------------------ 6. Classification (Ch. 3.5.1)
# High-demand day = consumption above the median.
df["high_demand"] = (df["units_kwh"] > df["units_kwh"].median()).astype(int)
Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, df["high_demand"], test_size=0.2, random_state=42)
clf = DecisionTreeClassifier(max_depth=4, random_state=42).fit(Xc_train, yc_train)
pred = clf.predict(Xc_test)
print("Classification (DecisionTree) — high vs low demand days:")
print(f"  accuracy:  {accuracy_score(yc_test, pred):.3f}")
print(f"  precision: {precision_score(yc_test, pred):.3f}")
print(f"  recall:    {recall_score(yc_test, pred):.3f}")
print(f"  F1-score:  {f1_score(yc_test, pred):.3f}")

# -------------------------------------------- 7. Clustering (Ch. 3.5.2)
# Group similar usage days (K-Means, k=3), visualised with PCA.
features = df[["units_kwh", "temperature_c"]].values
kmeans = KMeans(n_clusters=3, n_init=10, random_state=42).fit(features)
df["cluster"] = kmeans.labels_
pca = PCA(n_components=2).fit_transform(features)
plt.figure(figsize=(8, 5))
plt.scatter(pca[:, 0], pca[:, 1], c=df["cluster"], cmap="viridis")
plt.title("Usage Days Grouped by K-Means (PCA view)")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.tight_layout()
plt.savefig("charts/clusters.png")
print("\nClustering (K-Means, k=3) — days per group:")
print(df["cluster"].value_counts().sort_index().to_string())

print("\nDone. Charts saved in charts/ (monthly_trend.png, equipment_mean.png, clusters.png)")
