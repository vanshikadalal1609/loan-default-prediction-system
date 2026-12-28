# Loan Default Prediction & Credit Risk Analytics

A reproducible machine-learning project for borrower credit-risk assessment, from data validation and EDA through leakage-safe model training, evaluation, explainability, and applicant-level inference.

> **Target integrity matters:** the often-used Loan Prediction dataset has `Loan_Status` (Y/N), which records an approval decision—not whether the borrower subsequently defaulted. Training on that field creates a loan-approval model, not a default model. This repository intentionally refuses to call approval prediction “default prediction”. For genuine default-risk estimation, use an observed repayment-outcome label (e.g. `default`, with 1 = default and 0 = repaid), and ensure all predictors were available at the prediction date.

## Capabilities

- CSV schema and binary-target checks
- EDA-ready data workflow with explicit identifier removal
- Train/validation/test partitions and stratified cross-validation
- Logistic Regression, Decision Tree, Random Forest, Extra Trees and HistGradientBoosting candidates
- Imputation, one-hot encoding and scaling fitted inside sklearn Pipelines
- PR-AUC-driven model comparison, validation-only threshold selection, holdout evaluation
- Accuracy, balanced accuracy, precision, recall, F1, ROC-AUC, PR-AUC, Brier score and confusion matrix
- Saved end-to-end inference pipeline and Streamlit batch-scoring interface

## Structure

```text
app.py
train.py
predict.py
config.yaml
requirements.txt
src/loan_risk/{data,pipeline,evaluation,modeling}.py
tests/test_pipeline.py
notebooks/Loan_Default_Prediction_System.ipynb
data/       # local CSV only; never commit borrower data
artifacts/  # generated model and metrics
reports/    # generated plots
```

## Setup

Python 3.10–3.12 recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the dataset at `data/loan_data.csv`, then configure `target_column` and `target_type` in `config.yaml`.

### Genuine default target

For default modelling, set `target_column: default` (or your real target column) and `target_type: default`. The target must represent an observed repayment outcome, not approval status or a future field unavailable at decision time.

### Assignment approval dataset

For the sample columns ending in `Loan_Status`, set:

```yaml
target_column: Loan_Status
target_type: approval
```

This trains an approval classifier. It does **not** predict whether an approved loan will default.

## Run

```bash
python train.py --data data/loan_data.csv
streamlit run app.py
```

Batch inference:

```bash
python predict.py --input applicants.csv --output predictions.csv
```

Generated outputs include `artifacts/model.joblib`, `artifacts/metrics.json`, `artifacts/model_metadata.json`, and evaluation plots in `reports/`.

## Validation design

The test partition is held back for final evaluation. Cross-validation and threshold selection use only the training partition. Missing-value imputation, categorical encoding and scaling are fitted inside the model pipeline to avoid fitting preprocessing on holdout data. The selected threshold is determined on the validation partition using the configured objective.

Accuracy alone is insufficient for an imbalanced default target. Review precision, recall, PR-AUC, calibration and the costs of false approvals and false declines.

## Responsible use and limitations

This is an educational decision-support prototype, not an automated lending decision system. Historical data may reflect biased lending policies and unequal access. Before operational use, conduct legal/compliance review, subgroup performance analysis, calibration and drift monitoring, security review, and human oversight. Do not commit personal or sensitive applicant data or generated artifacts containing it.

## Reproducibility and current status

The random seed and split parameters are recorded in `config.yaml`; training records metrics and model metadata. **No accuracy or performance result is claimed until a real dataset has been supplied and the training run has completed.**
