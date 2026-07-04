"""
STEP 1: Create fake patient vitals data
-----------------------------------------
Why fake data? Because it's clean and simple, so we can learn the TOOLS
(pandas, etc.) without fighting messy real-world data at the same time.

We're simulating: a hospital watching 200 patients.
Each patient is monitored every hour for 24 hours.
For each hour, we record: heart_rate, resp_rate (breathing rate), spo2 (oxygen %), temp.

Some patients (about 15%) will slowly get WORSE over the day (deteriorating).
Most patients (85%) will stay roughly stable (healthy/normal).

Our final goal: build a model that can look at a patient's numbers and say
"this one looks like they're heading toward the deteriorating group."
"""

import numpy as np
import pandas as pd

np.random.seed(42)  # this just makes the "randomness" repeatable every time we run it

NUM_PATIENTS = 200
HOURS_PER_PATIENT = 24

rows = []  # we'll collect all our data here, one row per patient per hour

for patient_id in range(1, NUM_PATIENTS + 1):

    # Decide: is this patient going to deteriorate today? (15% chance = yes)
    will_deteriorate = np.random.rand() < 0.15

    # Every patient starts with NORMAL baseline vitals (with some natural variation)
    heart_rate = np.random.normal(75, 5)     # normal resting heart rate ~75 bpm
    resp_rate  = np.random.normal(16, 2)     # normal breathing rate ~16 breaths/min
    spo2       = np.random.normal(98, 1)     # normal oxygen level ~98%
    temp       = np.random.normal(36.8, 0.3) # normal body temp ~36.8 C

    for hour in range(HOURS_PER_PATIENT):

        if will_deteriorate and hour > 6:
            # After hour 12, slowly drift in the BAD direction each hour
            heart_rate += np.random.normal(1.5, 0.5)   # heart rate creeping UP
            resp_rate  += np.random.normal(0.4, 0.2)   # breathing rate creeping UP
            spo2       -= np.random.normal(0.3, 0.15)  # oxygen creeping DOWN
            temp       += np.random.normal(0.05, 0.05) # temp creeping UP (fever)
        else:
            # Just small random noise, no real trend (stable patient)
            heart_rate += np.random.normal(0, 0.5)
            resp_rate  += np.random.normal(0, 0.2)
            spo2       += np.random.normal(0, 0.2)
            temp       += np.random.normal(0, 0.05)

        # The "label" we want to predict: did this patient deteriorate by end of day?
        label = 1 if will_deteriorate else 0

        rows.append({
            "patient_id": patient_id,
            "hour": hour,
            "heart_rate": round(heart_rate, 1),
            "resp_rate": round(resp_rate, 1),
            "spo2": round(min(spo2, 100), 1),   # spo2 can't go above 100%
            "temp": round(temp, 2),
            "deteriorated": label
        })

# Turn our list of rows into a pandas DataFrame = basically an Excel table in Python
df = pd.DataFrame(rows)

# Save it to a CSV file (a simple spreadsheet file format) so we can reuse it later
df.to_csv("patient_vitals.csv", index=False)

print("Done! Created patient_vitals.csv")
print(f"Shape of data: {df.shape[0]} rows, {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())
