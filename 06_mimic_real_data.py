"""
STEP 6: Validate the pipeline on REAL clinical data (MIMIC-III Demo)
------------------------------------------------------------------------
Everything before this step used FAKE data we generated ourselves.
Now we apply the same basic idea (look at early vitals, predict a bad
outcome) to 100 REAL, de-identified ICU patients from a real hospital,
using the freely-downloadable MIMIC-III Clinical Database Demo.

BEFORE RUNNING THIS: download the demo from
https://physionet.org/content/mimiciii-demo/1.4/ and unzip it into a
folder called "mimic_demo" inside this project folder.

Real data is messier than our fake data:
- Vitals are stored as a long list of individual timestamped readings,
  not a neat table - we have to build that neat table ourselves.
- We don't have a clean "deteriorated" label like before. As a simple
  stand-in, we use whether the patient died during that hospital
  admission (a column called HOSPITAL_EXPIRE_FLAG).
- There will be missing values, because real sensors and real nurses
  don't record things as perfectly as our fake data generator did.
"""

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

MIMIC_FOLDER = "mimic_demo/mimic-iii-clinical-database-demo-1.4/mimic-iii-clinical-database-demo-1.4"

# ---------- 1. Load the MIMIC tables we need ----------

print("Loading MIMIC files...")

icu_stays = pd.read_csv(MIMIC_FOLDER + "/ICUSTAYS.csv")
admissions = pd.read_csv(MIMIC_FOLDER + "/ADMISSIONS.csv")
vitals_raw = pd.read_csv(MIMIC_FOLDER + "/CHARTEVENTS.csv", low_memory=False)

# This version of the demo files uses lowercase column names -
# convert everything to uppercase so the rest of our script (written
# using uppercase names like ITEMID, VALUENUM) keeps working correctly.
icu_stays.columns = icu_stays.columns.str.upper()
admissions.columns = admissions.columns.str.upper()
vitals_raw.columns = vitals_raw.columns.str.upper()

print(f"Loaded {len(vitals_raw)} total chart readings (all types, not just vitals)")
# ---------- 2. Keep only the rows that are our 4 vitals ----------
# MIMIC marks every reading with a code called ITEMID instead of a plain
# name. We looked up which codes correspond to our 4 vitals of interest.

heart_rate_codes = [211, 220045]
resp_rate_codes = [618, 615, 220210, 224690]
spo2_codes = [646, 834, 220277]
temp_f_codes = [678, 223761]   # recorded in Fahrenheit
temp_c_codes = [676, 223762]   # recorded in Celsius

all_vital_codes = (heart_rate_codes + resp_rate_codes + spo2_codes
                    + temp_f_codes + temp_c_codes)

vitals = vitals_raw[vitals_raw["ITEMID"].isin(all_vital_codes)].copy()
vitals = vitals.dropna(subset=["ICUSTAY_ID", "VALUENUM"])

print(f"Kept {len(vitals)} readings that are one of our 4 vitals")

# ---------- 3. Label each reading with a simple vital name ----------
# We add a new column "vital_name" so instead of a confusing code like
# 220045, each row just says "heart_rate", "resp_rate", etc.

def get_vital_name(item_code):
    if item_code in heart_rate_codes:
        return "heart_rate"
    elif item_code in resp_rate_codes:
        return "resp_rate"
    elif item_code in spo2_codes:
        return "spo2"
    elif item_code in temp_f_codes:
        return "temp_f"
    elif item_code in temp_c_codes:
        return "temp_c"
    else:
        return "unknown"

vitals["vital_name"] = vitals["ITEMID"].apply(get_vital_name)

# Convert Fahrenheit temperature readings to Celsius, then treat them
# the same as the Celsius ones by giving them the same name.
is_fahrenheit = vitals["vital_name"] == "temp_f"
vitals.loc[is_fahrenheit, "VALUENUM"] = (vitals.loc[is_fahrenheit, "VALUENUM"] - 32) * 5 / 9
vitals["vital_name"] = vitals["vital_name"].replace("temp_f", "temp")
vitals["vital_name"] = vitals["vital_name"].replace("temp_c", "temp")

# ---------- 4. Work out how many hours after ICU admission each reading was ----------

vitals = vitals.merge(icu_stays[["ICUSTAY_ID", "INTIME"]], on="ICUSTAY_ID", how="left")

vitals["CHARTTIME"] = pd.to_datetime(vitals["CHARTTIME"])
vitals["INTIME"] = pd.to_datetime(vitals["INTIME"])

time_since_admission = vitals["CHARTTIME"] - vitals["INTIME"]
vitals["hours_since_admission"] = time_since_admission.dt.total_seconds() / 3600

# Just like before: only keep the first 10 hours as our "early window"
early_vitals = vitals[vitals["hours_since_admission"] <= 10]
early_vitals = early_vitals[early_vitals["hours_since_admission"] >= 0]

print(f"Kept {len(early_vitals)} readings from the first 10 hours of each ICU stay")

# ---------- 5. Build one row per patient, same idea as groupby().agg() before ----------
# This time we write it as a plain loop, which is easier to follow than
# a one-line groupby/agg when there's more custom logic involved.

patient_ids = early_vitals["ICUSTAY_ID"].unique()

feature_rows = []

for patient_id in patient_ids:

    this_patient = early_vitals[early_vitals["ICUSTAY_ID"] == patient_id]

    row = {"ICUSTAY_ID": patient_id}

    for vital_name in ["heart_rate", "resp_rate", "spo2", "temp"]:

        readings = this_patient[this_patient["vital_name"] == vital_name]
        readings = readings.sort_values("hours_since_admission")

        if len(readings) >= 2:
            first_reading = readings["VALUENUM"].iloc[0]
            last_reading = readings["VALUENUM"].iloc[-1]
            average_reading = readings["VALUENUM"].mean()

            row[vital_name + "_mean"] = average_reading
            row[vital_name + "_trend"] = last_reading - first_reading
        else:
            # Not enough readings for this vital - leave blank for now
            row[vital_name + "_mean"] = None
            row[vital_name + "_trend"] = None

    feature_rows.append(row)

features = pd.DataFrame(feature_rows)

print(f"\nBuilt one row per patient for {len(features)} ICU stays")

# ---------- 6. Handle missing values ----------
# Real data has gaps. Simple approach: drop patients missing most of their
# vitals, and fill any remaining small gaps with the average value.

feature_columns = ["heart_rate_mean", "heart_rate_trend", "resp_rate_mean",
                    "resp_rate_trend", "spo2_mean", "spo2_trend", "temp_mean", "temp_trend"]

features = features.dropna(thresh=6, subset=feature_columns)

for column in feature_columns:
    features[column] = features[column].fillna(features[column].mean())

print(f"After removing patients with too much missing data: {len(features)} ICU stays")

# ---------- 7. Add our outcome label ----------
# We use HOSPITAL_EXPIRE_FLAG (did the patient die during this hospital
# admission?) as a simple, understandable stand-in for "got seriously worse."

icu_stays_with_outcome = icu_stays.merge(
    admissions[["HADM_ID", "HOSPITAL_EXPIRE_FLAG"]], on="HADM_ID", how="left"
)

features = features.merge(
    icu_stays_with_outcome[["ICUSTAY_ID", "HOSPITAL_EXPIRE_FLAG"]],
    on="ICUSTAY_ID", how="left"
)

features = features.rename(columns={"HOSPITAL_EXPIRE_FLAG": "deteriorated"})
features = features.dropna(subset=["deteriorated"])

print(f"\nFinal number of patients we can use: {len(features)}")
print(f"Number who deteriorated (died during admission): {int(features['deteriorated'].sum())}")

# ---------- 8. Train and test the model - same steps as Step 3 ----------

X = features[feature_columns]
y = features["deteriorated"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("\n--- RESULTS ON REAL MIMIC-III DEMO DATA ---")
print(f"Accuracy: {accuracy_score(y_test, predictions):.2f}")
print("\nDetailed report:")
print(classification_report(y_test, predictions, target_names=["Stable", "Deteriorated"], zero_division=0))

print("""
NOTE: This demo only has 100 patients total, and even fewer with enough
early vitals recorded. So these results are a small illustrative test,
not a statistically solid result - that's expected and worth mentioning
honestly. The goal of this step is to prove the SAME pipeline we built
on fake data also runs successfully on real hospital data, end to end.
""")
