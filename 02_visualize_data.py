"""
STEP 2: Look at our data with a chart
-----------------------------------------
Goal: pick ONE stable patient and ONE deteriorating patient,
and plot their heart rate over the 24 hours side by side.

Why do this before building any model? Because you should ALWAYS
look at your data visually before modeling. If you can't see the
pattern with your own eyes, the model probably can't either.
"""

import pandas as pd
import matplotlib.pyplot as plt

# Load the CSV file we created in step 1 back into a table
df = pd.read_csv("patient_vitals.csv")

# --- Find one example of each type of patient ---

# Get a list of patient_ids where deteriorated == 1 (the "bad" group)
deteriorating_patients = df[df["deteriorated"] == 1]["patient_id"].unique()

# Get a list of patient_ids where deteriorated == 0 (the "stable" group)
stable_patients = df[df["deteriorated"] == 0]["patient_id"].unique()

# Just grab the FIRST patient from each group as our example
example_deteriorating_id = deteriorating_patients[0]
example_stable_id = stable_patients[0]

print(f"Example stable patient ID: {example_stable_id}")
print(f"Example deteriorating patient ID: {example_deteriorating_id}")

# --- Pull out just that one patient's 24 rows of data ---

stable_data = df[df["patient_id"] == example_stable_id]
deteriorating_data = df[df["patient_id"] == example_deteriorating_id]

# --- Plot both patients' heart rate over time, on the same chart ---

plt.figure(figsize=(10, 5))  # size of the chart in inches (width, height)

plt.plot(stable_data["hour"], stable_data["heart_rate"],
         label=f"Stable patient (ID {example_stable_id})", color="green", marker="o")

plt.plot(deteriorating_data["hour"], deteriorating_data["heart_rate"],
         label=f"Deteriorating patient (ID {example_deteriorating_id})", color="red", marker="o")

plt.xlabel("Hour")
plt.ylabel("Heart Rate (bpm)")
plt.title("Heart Rate Over 24 Hours: Stable vs Deteriorating Patient")
plt.legend()          # shows the little box explaining which line is which color
plt.grid(True, alpha=0.3)  # light grid lines, easier to read values

plt.savefig("heart_rate_comparison.png", dpi=150, bbox_inches="tight")
print("Saved chart as heart_rate_comparison.png")
