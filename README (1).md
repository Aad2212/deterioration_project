# Patient Deterioration Early Warning System — Setup Guide

## What this project does
Predicts whether a hospital patient will deteriorate, using only their first
10 hours of vital signs (heart rate, respiratory rate, SpO2, temperature).
Built as a modular pipeline: data → features → model → evaluation → live dashboard.

## Setup (do this once)

1. Create a new folder, e.g. `deterioration_project`, and put all 5 `.py`
   files from this package into it.

2. Open the folder in VS Code (File → Open Folder).

3. Open a terminal in VS Code (Terminal → New Terminal) and install the
   required libraries:

   ```
   pip install pandas numpy matplotlib scikit-learn streamlit
   ```

## Run the pipeline, in this exact order

### Step 1 — Generate the data
```
python3 01_make_fake_data.py
```
Creates `patient_vitals.csv` (200 simulated patients, 24 hours each).
You should see a printed preview table and "Done! Created patient_vitals.csv".

### Step 2 — Visualize it
```
python3 02_visualize_data.py
```
Creates `heart_rate_comparison.png` — a chart comparing a stable vs.
deteriorating patient's heart rate over time. Open the image to view it.

### Step 3 — Train the model
```
python3 03_train_model.py
```
Builds features, trains a Random Forest, and prints accuracy/AUC/precision/
recall plus which features mattered most. Also saves `patient_features.csv`
(needed by later steps).

Expected output includes:
```
Accuracy: 1.00
AUC score: 1.00
...
heart_rate_trend    0.51   <- most important feature
```

### Step 4 — Threshold / trade-off analysis
```
python3 04_threshold_analysis.py
```
Prints a table showing false alarms vs. caught cases vs. missed cases at
several different alert thresholds.

### Step 5 — Launch the live dashboard
```
streamlit run 05_dashboard.py
```
**Note the different command** — not `python3`, but `streamlit run`.
Opens a browser tab with an interactive dashboard: pick a patient, drag the
alert threshold, see the live risk score and charts.

### Step 6 — Validate on REAL data (MIMIC-III Demo)

1. Download the demo (free, no credentialing needed) from:
   https://physionet.org/content/mimiciii-demo/1.4/
   Click "Download the ZIP file" (13.4 MB)
2. Unzip it into a folder named `mimic_demo` inside your project folder,
   so you have e.g. `deterioration_project/mimic_demo/CHARTEVENTS.csv`
3. Run:
   ```
   python3 06_mimic_real_data.py
   ```

This reshapes real ICU bedside-monitor data into the same mean/trend
features we used before, and trains/evaluates the same kind of model —
but now on 100 real patients instead of simulated ones. Expect noisier,
lower (but more trustworthy) results than the synthetic version — that's
normal and worth explaining, not hiding, in your presentation.

**If this script errors out**, paste the error back and we'll fix it —
real hospital data formats can be finicky, and debugging this live is
itself a good story to tell your team.


## File overview

| File | Purpose |
|---|---|
| `01_make_fake_data.py` | Generates synthetic patient vitals data |
| `02_visualize_data.py` | Charts a stable vs. deteriorating patient |
| `03_train_model.py` | Feature engineering + Random Forest training + evaluation |
| `04_threshold_analysis.py` | False-alarm vs. missed-case trade-off analysis |
| `05_dashboard.py` | Interactive Streamlit demo dashboard |
| `06_mimic_real_data.py` | Validates the approach on real MIMIC-III Demo ICU data |

## Troubleshooting
- If Step 3/4/5 give errors about missing files, make sure you ran the
  steps **in order** — each step depends on files created by earlier steps.
- If you change anything in `01_make_fake_data.py`, you must **re-run it**
  before re-running later steps, or they'll use stale data.
