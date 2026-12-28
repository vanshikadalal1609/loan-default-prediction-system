import argparse
from pathlib import Path
import yaml
from src.loan_risk.data import load_dataset
from src.loan_risk.modeling import train


def main():
    parser = argparse.ArgumentParser(description="Train a loan credit-risk classifier.")
    parser.add_argument("--data", default=None)
    parser.add_argument("--target", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(Path("config.yaml").read_text())
    data_path = args.data or config["data_path"]
    target = args.target or config["target_column"]
    target_type = config.get("target_type", "default")
    if target_type == "default" and target.lower() in {"loan_status", "approval_status", "approved"}:
        raise ValueError("Loan_Status is an approval target, not a realised default outcome. Configure target_type: approval for this dataset.")
    frame = load_dataset(data_path)
    name, comparison, final_metrics = train(
        frame, target, seed=int(config.get("random_state", 42)),
        test_size=float(config.get("test_size", .2)),
        validation_size=float(config.get("validation_size", .2)),
        folds=int(config.get("cv_folds", 5)),
        objective=config.get("threshold_objective", "f1"),
    )
    print("Selected model:", name)
    print("Holdout metrics:")
    for key, value in final_metrics.items():
        if key != "classification_report":
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()
