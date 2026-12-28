from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix, classification_report,
    brier_score_loss, ConfusionMatrixDisplay, RocCurveDisplay
)


def select_threshold(y, probability, objective="f1"):
    from sklearn.metrics import precision_recall_curve
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if not len(thresholds):
        return 0.5
    if objective == "f1":
        values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    elif objective == "recall":
        values = recall[:-1]
    elif objective == "precision":
        values = precision[:-1]
    else:
        raise ValueError("objective must be f1, recall, or precision")
    return float(thresholds[int(np.nanargmax(values))])


def metrics(y, probability, threshold=0.5):
    prediction = (np.asarray(probability) >= threshold).astype(int)
    result = {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
        "confusion_matrix": confusion_matrix(y, prediction).tolist(),
        "classification_report": classification_report(y, prediction, output_dict=True, zero_division=0),
    }
    if len(np.unique(y)) == 2:
        result["roc_auc"] = float(roc_auc_score(y, probability))
        result["pr_auc"] = float(average_precision_score(y, probability))
        result["brier_score"] = float(brier_score_loss(y, probability))
    return result


def save_plots(y, probability, threshold, folder="reports"):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pred = (np.asarray(probability) >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(y, pred, ax=ax, colorbar=False)
    fig.tight_layout()
    fig.savefig(folder / "confusion_matrix.png", dpi=160)
    plt.close(fig)
    if len(np.unique(y)) == 2:
        fig, ax = plt.subplots(figsize=(5, 4))
        RocCurveDisplay.from_predictions(y, probability, ax=ax)
        fig.tight_layout()
        fig.savefig(folder / "roc_curve.png", dpi=160)
        plt.close(fig)
