import streamlit as st
from config import MODEL_PATH

st.set_page_config(page_title="Inventory Misplacement Detection", page_icon="📦", layout="wide")
st.title("📦 Inventory Misplacement Detection")
st.caption("XGBoost + SHAP explainability for warehouse bin-level misplacement risk")

try:
    import joblib
    import pandas as pd
    import numpy as np
    import shap
    import plotly.express as px
except Exception as e:
    st.error(f"Import failed: {e}")
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


try:
    artifact = load_model()
    if isinstance(artifact, dict):
        model = artifact.get("model")
        features = artifact.get("features")
    else:
        model = artifact
        features = list(getattr(model, "feature_names_in_", []))
    if model is None:
        raise ValueError("The model artifact does not contain a model")
    st.success("Model loaded")
except Exception as e:
    st.error(f"Model load failed: {e}")
    st.stop()


st.subheader("Item details")
col1, col2, col3 = st.columns(3)

with col1:
    category_zone_mismatch = st.selectbox("Category/zone mismatch", [0, 1])
    weight_zone_mismatch = st.selectbox("Weight/zone mismatch", [0, 1])
    bin_overcapacity = st.selectbox("Bin over capacity", [0, 1])
    stale_item = st.selectbox("Stale item", [0, 1])

with col2:
    velocity_encoded = st.slider("Velocity (encoded)", 0, 3, 1)
    scan_anomaly_score = st.slider("Scan anomaly score", 0.0, 1.0, 0.2)
    pick_failure_rate = st.slider("Pick failure rate", 0.0, 1.0, 0.1)

with col3:
    days_since_last_scan = st.number_input("Days since last scan", 0, 365, 7)
    bin_utilization = st.slider("Bin utilization", 0.0, 1.5, 0.7)
    scan_count_7d = st.number_input("Scans in last 7 days", 0, 100, 5)

row = pd.DataFrame([{
    "category_zone_mismatch": category_zone_mismatch,
    "weight_zone_mismatch": weight_zone_mismatch,
    "velocity_encoded": velocity_encoded,
    "scan_anomaly_score": scan_anomaly_score,
    "bin_overcapacity": bin_overcapacity,
    "stale_item": stale_item,
    "days_since_last_scan": days_since_last_scan,
    "pick_failure_rate": pick_failure_rate,
    "bin_utilization": bin_utilization,
    "scan_count_7d": scan_count_7d,
}])

if features:
    row = row.reindex(columns=features, fill_value=0)

if st.button("Predict misplacement risk", type="primary"):
    try:
        probabilities = model.predict_proba(row)
        prob = float(np.asarray(probabilities)[0, -1])
        st.metric("Misplacement probability", f"{prob:.1%}")
        st.progress(min(max(prob, 0.0), 1.0))

        if prob >= 0.5:
            st.error("High risk: flag this item for a physical audit.")
        else:
            st.success("Low risk: placement looks consistent.")

        st.subheader("Why this prediction?")
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(row)
        if isinstance(shap_values, list):
            values = shap_values[-1]
        else:
            values = shap_values

        impact = np.asarray(values).reshape(-1)
        contrib = pd.DataFrame({
            "feature": row.columns,
            "impact": impact,
        }).sort_values("impact", key=abs, ascending=True)

        fig = px.bar(
            contrib,
            x="impact",
            y="feature",
            orientation="h",
            color="impact",
            color_continuous_scale="RdBu_r",
            title="SHAP feature impact (right pushes toward misplaced)",
        )
        st.write(contrib)  # Show tabular feature impact for debugging/transparency
        st.plotly_chart(fig, use_container_width=True)
    except Exception as e:
        st.error(f"Prediction failed: {e}")