import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import average_precision_score, roc_auc_score
from .data import identifier_columns, validate_target
from .evaluation import metrics, select_threshold, save_plots
from .pipeline import candidates, make_pipeline


def train(frame, target, seed=42, test_size=0.2, validation_size=0.2,
          folds=5, objective="f1", artifacts="artifacts", reports="reports"):
    y_raw = validate_target(frame, target)
    labels = sorted(y_raw.unique(), key=lambda value: str(value))
    mapping = {labels[0]: 0, labels[1]: 1}
    y = y_raw.map(mapping).astype(int)
    X = frame.drop(columns=[target] + identifier_columns(frame.columns))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train, y_train, test_size=validation_size,
        stratify=y_train, random_state=seed
    )
    cv = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    summary, trained = {}, {}
    for name, estimator in candidates(seed).items():
        model = make_pipeline(estimator)
        scores = cross_val_score(model, X_fit, y_fit, cv=cv, scoring="average_precision")
        model.fit(X_fit, y_fit)
        p = model.predict_proba(X_val)[:, 1]
        summary[name] = {
            "cv_pr_auc_mean": float(scores.mean()),
            "cv_pr_auc_std": float(scores.std()),
            "validation_pr_auc": float(average_precision_score(y_val, p)),
            "validation_roc_auc": float(roc_auc_score(y_val, p)),
        }
        trained[name] = model

    best_name = max(summary, key=lambda name: summary[name]["cv_pr_auc_mean"])
    best = trained[best_name]
    validation_probability = best.predict_proba(X_val)[:, 1]
    threshold = select_threshold(y_val, validation_probability, objective)

    # Refit on all training rows. Test is used once for the final evaluation.
    best.fit(X_train, y_train)
    test_probability = best.predict_proba(X_test)[:, 1]
    final_metrics = metrics(y_test, test_probability, threshold)
    save_plots(y_test, test_probability, threshold, reports)

    output = Path(artifacts)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(best, output / "model.joblib")
    metadata = {
        "selected_model": best_name, "target_column": target,
        "class_mapping": {str(key): value for key, value in mapping.items()},
        "features": list(X.columns), "random_state": seed,
        "test_size": test_size, "validation_size": validation_size,
        "cv_folds": folds, "threshold_objective": objective,
    }
    (output / "model_metadata.json").write_text(json.dumps(metadata, indent=2))
    (output / "metrics.json").write_text(json.dumps({
        "comparison": summary, "selected_model": best_name, "holdout_metrics": final_metrics
    }, indent=2))
    return best_name, summary, final_metrics
