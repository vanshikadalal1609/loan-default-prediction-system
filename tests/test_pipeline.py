import pandas as pd
from sklearn.linear_model import LogisticRegression
from src.loan_risk.pipeline import make_pipeline


def test_preprocessing_handles_missing_and_unseen_categories():
    X = pd.DataFrame({
        "income": [30000, 40000, None, 80000, 90000, 50000],
        "area": ["Urban", "Rural", "Urban", "Semiurban", "Rural", "Urban"],
    })
    y = [0, 0, 0, 1, 1, 0]
    model = make_pipeline(LogisticRegression(max_iter=1000))
    model.fit(X, y)
    prob = model.predict_proba(pd.DataFrame({"income": [55000], "area": ["NewArea"]}))
    assert prob.shape == (1, 2)
    assert 0 <= prob[0, 1] <= 1
