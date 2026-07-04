"""
STEP 4: Evaluate like a hospital would, not like a leaderboard would
-----------------------------------------------------------------------
Goal: instead of one fixed threshold (50%), try SEVERAL thresholds and see
the tradeoff between:
    - False alarms (stable patients we wrongly flagged)  -> annoys nurses
    - Missed cases (deteriorating patients we failed to catch) -> dangerous

We reuse the same trained model from Step 3, just look at the results differently.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix

# ---------- Reload and retrain (same as Step 3, so this script can run standalone) ----------

features = pd.read_csv("patient_features.csv")

feature_columns = ["heart_rate_mean", "heart_rate_trend", "resp_rate_mean",
                    "resp_rate_trend", "spo2_mean", "spo2_trend", "temp_mean", "temp_trend"]

X = features[feature_columns]
y = features["deteriorated"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

probabilities = model.predict_proba(X_test)[:, 1]

# ---------- Try several different alert thresholds ----------

print(f"{'Threshold':<12}{'False Alarms':<15}{'Caught':<10}{'Missed':<10}")
print("-" * 47)

for threshold in [0.9, 0.7, 0.5, 0.3, 0.1]:

    # If probability >= threshold, sound the alarm (predict 1), else don't (predict 0)
    alert = (probabilities >= threshold).astype(int)

    # confusion_matrix compares real answers (y_test) to our alerts, and counts 4 outcomes
    tn, fp, fn, tp = confusion_matrix(y_test, alert).ravel()

    # tn = correctly said "stable"          (good, no action needed)
    # fp = FALSE ALARM: said "sick" but patient was actually fine  (annoying)
    # fn = MISSED CASE: said "stable" but patient actually got sick (dangerous!)
    # tp = correctly caught a real deteriorating patient           (great!)

    print(f"{threshold:<12}{fp:<15}{tp:<10}{fn:<10}")

print("""
Reading this table:
- Lower threshold  -> catches MORE real cases, but MORE false alarms too
- Higher threshold -> fewer false alarms, but risks MISSING real cases

There's no single "correct" threshold - it's a business/clinical decision,
not a pure math decision. A hospital would pick based on how costly a
missed case is vs. how costly alarm fatigue is for their nursing staff.
""")
