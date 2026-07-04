"""
STEP 3: Build our first real machine learning model
-----------------------------------------------------
Plan:
1. Only look at each patient's first 12 hours (hour 0 to 12) - this simulates
   "early warning" - we're not allowed to peek at the obvious decline later.
2. Summarize those 12 hours into a handful of numbers per patient (features).
3. Train a model: given those numbers, predict "deteriorated" (0 or 1).
4. Check how good the model is.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# ---------- 1. Load data and keep only early hours ----------

df = pd.read_csv("patient_vitals.csv")

# Keep only hour 0 through 10 (the "early warning window")
early_data = df[df["hour"] <= 10]

print(f"Early window data shape: {early_data.shape}")

# ---------- 2. Turn 13 rows per patient into 1 row per patient ----------

# groupby("patient_id") groups all rows belonging to the same patient together.
# .agg({...}) then computes summary stats for each group.
features = early_data.groupby("patient_id").agg(
    heart_rate_mean=("heart_rate", "mean"),
    heart_rate_trend=("heart_rate", lambda x: x.iloc[-1] - x.iloc[0]),  # end - start = trend
    resp_rate_mean=("resp_rate", "mean"),
    resp_rate_trend=("resp_rate", lambda x: x.iloc[-1] - x.iloc[0]),
    spo2_mean=("spo2", "mean"),
    spo2_trend=("spo2", lambda x: x.iloc[-1] - x.iloc[0]),
    temp_mean=("temp", "mean"),
    temp_trend=("temp", lambda x: x.iloc[-1] - x.iloc[0]),
    deteriorated=("deteriorated", "max"),  # same for all 13 rows of a patient, just grab it
).reset_index()

print("\nFirst 5 patients' features:")
print(features.head())

# Save this - we'll reuse it later
features.to_csv("patient_features.csv", index=False)

# ---------- 3. Split into inputs (X) and answer (y) ----------

# X = everything the model is ALLOWED to see (the clues)
# y = the answer we want it to learn to predict

feature_columns = ["heart_rate_mean", "heart_rate_trend", "resp_rate_mean",
                    "resp_rate_trend", "spo2_mean", "spo2_trend", "temp_mean", "temp_trend"]

X = features[feature_columns]
y = features["deteriorated"]

print(f"\nX shape: {X.shape}  (patients, features)")
print(f"y shape: {y.shape}  (patients,)")
print(f"How many patients deteriorated? {y.sum()} out of {len(y)}")

# ---------- 4. Split into training data and testing data ----------

# We train the model on most patients, then TEST it on patients it has NEVER seen.
# This is the single most important rule in ML: never test on what you trained on.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

print(f"\nTraining on {len(X_train)} patients, testing on {len(X_test)} patients")

# ---------- 5. Train the model ----------

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)  # this is the "learning" step

# ---------- 6. Test it on patients it's never seen ----------

predictions = model.predict(X_test)
probabilities = model.predict_proba(X_test)[:, 1]  # probability of deteriorating

print("\n--- RESULTS ---")
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
print(f"AUC score: {roc_auc_score(y_test, probabilities):.2f}")
print("\nDetailed report:")
print(classification_report(y_test, predictions, target_names=["Stable", "Deteriorated"]))

# ---------- 7. Which features mattered most? ----------

importance = pd.Series(model.feature_importances_, index=feature_columns).sort_values(ascending=False)
print("\nWhich clues mattered most to the model?")
print(importance)
