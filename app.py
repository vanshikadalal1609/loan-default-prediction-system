from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Loan Risk Intelligence", page_icon="🏦", layout="wide")
st.title("Loan Risk Intelligence")
st.caption("Applicant risk scoring with a locally trained model.")
if not Path("artifacts/model.joblib").exists():
    st.warning("No trained model is available. Run python train.py after adding your dataset.")
    st.stop()
model = joblib.load("artifacts/model.joblib")
metadata = json.loads(Path("artifacts/model_metadata.json").read_text())
st.info(f"Model: {metadata['selected_model']} · Target: {metadata['target_column']}. Decision support only.")
threshold = st.slider("Classification threshold", .05, .95, .50, .01)
uploaded = st.file_uploader("Upload applicant CSV", type=["csv"])
if uploaded:
    data = pd.read_csv(uploaded)
    features = metadata["features"]
    missing = sorted(set(features) - set(data.columns))
    if missing:
        st.error(f"Required columns missing: {missing}")
    else:
        probability = model.predict_proba(data[features])[:, 1]
        result = data.copy()
        result["risk_probability"] = probability
        result["predicted_class"] = (probability >= threshold).astype(int)
        result["risk_band"] = pd.cut(probability, [-.001, .30, .60, 1.0],
                                     labels=["Low", "Medium", "High"], include_lowest=True).astype(str)
        a, b, c = st.columns(3)
        a.metric("Applicants", len(result))
        b.metric("High probability (≥60%)", int((probability >= .60).sum()))
        c.metric("Mean risk probability", f"{probability.mean():.1%}")
        st.dataframe(result, use_container_width=True)
        st.download_button("Download scored applicants", result.to_csv(index=False).encode(),
                           "loan_risk_predictions.csv", "text/csv")
