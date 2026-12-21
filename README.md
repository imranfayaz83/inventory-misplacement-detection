# Warehouse Item Misplacement Predictor

Predicts the probability that a warehouse item is stored in the wrong place and shows which signals drove the score, so teams can fix misplacements before a pick fails.

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B)](https://your-streamlit-url.streamlit.app)

---

## Live Demo

**[Open the live dashboard](https://your-streamlit-url.streamlit.app)**

Adjust item signals in the sidebar, run a prediction, and see the SHAP breakdown of what drove the score.

---

## Why This Prediction (SHAP)

Every prediction is explained with SHAP (SHapley Additive exPlanations) values. Each bar shows how much a feature moved the score: bars to the right push the item toward "misplaced," and bars to the left push it toward "consistent placement."

![SHAP feature impact](screenshots/trial-02-shap-chart.png)

**Example (8.9% misplacement probability, low risk):**

| Feature | SHAP impact | Direction |
|---|---|---|
| `scan_count_7d` | -4.04 | Toward consistent |
| `scan_anomaly_score` | -3.50 | Toward consistent |
| `days_since_last_scan` | -1.62 | Toward consistent |
| `pick_failure_rate` | -0.73 | Toward consistent |
| `velocity_encoded` | -0.34 | Toward consistent |
| `bin_utilization` | +0.90 | Toward misplaced |
| `bin_overcapacity` | +1.06 | Toward misplaced |
| `weight_zone_mismatch` | +1.57 | Toward misplaced |
| `stale_item` | +1.59 | Toward misplaced |
| `category_zone_mismatch` | +2.48 | Toward misplaced |

Frequent scanning and a low anomaly score keep this item's risk low, even though several zone and staleness flags push the other way. The largest single push toward misplacement is `category_zone_mismatch`, but the consistent-placement signals outweigh it. SHAP values are in log-odds units.

---

## Problem

Misplaced items cause failed picks, wasted search time, and delayed orders. Warehouse teams usually find a misplacement only after a pick fails. This project scores each item's misplacement risk from scan and location signals, flags high-risk items for audit, and explains the score so a supervisor can act on it.

---

## Features

- **Misplacement risk scoring** from 10 operational signals using a trained XGBoost classifier
- **Explainable predictions** with per-feature SHAP impact, shown as both a table and a chart
- **Risk levels** with a clear threshold: items at or above 50% are flagged for a physical audit
- **Interactive dashboard** for testing scenarios and inspecting model behavior
- **REST API** (FastAPI) for integrating predictions into other systems
- **Reproducible pipeline** from synthetic data generation through training to serving

---

## Model Inputs

**Binary flags (0 or 1)**

| Feature | Description |
|---|---|
| `category_zone_mismatch` | Item category does not match the zone it is stored in |
| `weight_zone_mismatch` | Item weight does not match the zone's expected profile |
| `bin_overcapacity` | Bin holds more items than its rated capacity |
| `stale_item` | Item has not been seen in a scan for an extended period |

**Numeric signals**

| Feature | Description |
|---|---|
| `velocity_encoded` | Encoded pick-velocity category (0 to 3) |
| `scan_anomaly_score` | Anomaly score from scan data (0 to 1) |
| `pick_failure_rate` | Share of picks from this item that failed (0 to 1) |
| `days_since_last_scan` | Days since the item was last scanned |
| `bin_utilization` | Bin fill ratio |
| `scan_count_7d` | Number of scans in the last 7 days |

---

## Architecture

```
  Streamlit Dashboard  ──►  XGBoost Model  ──►  SHAP Explanations
          │                       ▲
          ▼                       │
   FastAPI Service  ──────────────┘
```

- **XGBoost** is trained on the 10 features and saved as a single artifact.
- **Streamlit** provides the dashboard. It loads the model, returns the prediction, and computes SHAP explanations for each request.
- **FastAPI** exposes the same model over HTTP through a `/predict` endpoint for system-to-system use.

---

## Project Structure

```
inventory-misplacement-detection/
├── data_generator.py    # Builds the synthetic training dataset
├── features.py          # Defines the 10 model features
├── train.py             # Trains and saves the XGBoost model
├── api.py               # FastAPI prediction service
├── app.py               # Streamlit dashboard
├── config.py            # Shared settings and file paths
├── data/                # Generated dataset
├── model/               # Saved model and feature list
├── screenshots/         # Result trial screenshots
├── requirements.txt     # Python dependencies
└── .devcontainer/       # Dev environment configuration
```

---

## Result Trials

Screenshots from the deployed dashboard, showing the model's output for two test inputs. The trials use the synthetic dataset, so they demonstrate how the pipeline and explanations behave, not measured performance on live warehouse data.

### Trial 1: Low risk (3.8%)

Dashboard output for the input set, with the feature table and SHAP chart below it.

![Trial 1 dashboard](screenshots/trial-01-dashboard.png)

![Trial 1 feature impact table](screenshots/trial-01-shap-table.png)

![Trial 1 SHAP chart](screenshots/trial-01-shap-chart.png)

### Trial 2: Low risk (8.9%)

Dashboard output after changing bin utilization to 1.08 and scans in the last 7 days to 8. The probability rises from 3.8% but remains in the low-risk band.

![Trial 2 dashboard](screenshots/trial-02-dashboard.png)

![Trial 2 feature impact table](screenshots/trial-02-shap-table.png)

![Trial 2 SHAP chart](screenshots/trial-02-shap-chart.png)

---

## Run Locally

**Prerequisites:** Python 3.9+ and Git

```bash
# 1. Clone the repository
git clone https://github.com/imranfayaz83/inventory-misplacement-detection.git
cd inventory-misplacement-detection

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the synthetic dataset
python data_generator.py

# 5. Train the model
python train.py

# 6. Launch the Streamlit dashboard
streamlit run app.py
```

To run the API instead of, or alongside, the dashboard:

```bash
uvicorn api:app --reload
# Then open http://127.0.0.1:8000/docs
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"category_zone_mismatch":1,"weight_zone_mismatch":1,"velocity_encoded":1,"scan_anomaly_score":0.2,"bin_overcapacity":1,"stale_item":1,"days_since_last_scan":7,"pick_failure_rate":0.1,"bin_utilization":0.23,"scan_count_7d":5}'
```

---

## Tech Stack

- **Language:** Python (virtual environment)
- **Modeling:** XGBoost, scikit-learn
- **Explainability:** SHAP
- **Data:** pandas, NumPy
- **Visualization:** Plotly
- **Serving:** FastAPI
- **Dashboard:** Streamlit
- **Tooling:** VS Code, GitHub, Dev Containers
- **Deployment:** Streamlit Community Cloud

---

## Lessons and Next Steps

**Lessons learned**

Early on, the continuous features pushed the predicted probability to 100% for almost every input. Fixing that behavior made the low, medium, and high cases respond correctly.

**Next steps**

- Train on real warehouse scan and pick data to replace the synthetic dataset
- Add a configurable alert threshold for high-risk items, with routing to an audit queue
- Track model performance and feature drift over time, and retrain on a schedule

---

## Author

**Imran Fayaz Sheikh**
B.Tech in Mechanical Engineering (Minor in Data Science), Manipal Academy of Higher Education
Data Analyst and Data Scientist | Python, SQL, Power BI, GCP

[LinkedIn](https://www.linkedin.com/in/your-profile)
