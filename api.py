import json

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

from config import MODEL_PATH, FEATURES_PATH

app = FastAPI(title="Inventory Misplacement Detection API")
model = joblib.load(MODEL_PATH)
with open(FEATURES_PATH) as f:
    FEATURES = json.load(f)


class Item(BaseModel):
    category_zone_mismatch: int
    weight_zone_mismatch: int
    velocity_encoded: int
    scan_anomaly_score: float
    bin_overcapacity: int
    stale_item: int
    days_since_last_scan: int
    pick_failure_rate: float
    bin_utilization: float
    scan_count_7d: int


@app.get("/")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(item: Item):
    values = item.model_dump() if hasattr(item, "model_dump") else item.dict()
    row = pd.DataFrame([[values[feature] for feature in FEATURES]], columns=FEATURES)
    probabilities = model.predict_proba(row)
    prob = float(probabilities[0][1])
    return {"misplacement_probability": round(prob, 4), "flagged": prob >= 0.5}