import argparse
import json
from pathlib import Path
import joblib
import pandas as pd


def predict_frame(frame, threshold=0.5):
    model_path = Path("artifacts/model.joblib")
    metadata_path = Path("artifacts/model_metadata.json")
    if not model_path.exists() or not metadata_path.exists():
        raise FileNotFoundError("Trained model missing. Run python train.py first.")
    model = joblib.load(model_path)
    metadata = json.loads(metadata_path.read_text())
    features = metadata["features"]
    missing = sorted(set(features) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required input columns: {missing}")
    probability = model.predict_proba(frame[features])[:, 1]
    result = frame.copy()
    result["risk_probability"] = probability
    result["predicted_class"] = (probability >= threshold).astype(int)
    result["risk_band"] = pd.cut(
        probability, [-0.001, .30, .60, 1.0],
        labels=["Low", "Medium", "High"], include_lowest=True
    ).astype(str)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="predictions.csv")
    parser.add_argument("--threshold", type=float, default=.5)
    args = parser.parse_args()
    predict_frame(pd.read_csv(args.input), args.threshold).to_csv(args.output, index=False)
    print("Predictions saved to", args.output)


if __name__ == "__main__":
    main()
