from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier


def build_preprocessor():
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("numeric", numeric, make_column_selector(dtype_include=["number"])),
        ("categorical", categorical, make_column_selector(dtype_exclude=["number"])),
    ])


def candidates(seed=42):
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=10, class_weight="balanced", random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced_subsample", n_jobs=-1, random_state=seed),
        "Extra Trees": ExtraTreesClassifier(n_estimators=300, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=seed),
        "Hist Gradient Boosting": HistGradientBoostingClassifier(max_iter=180, learning_rate=0.06, l2_regularization=1.0, random_state=seed),
    }


def make_pipeline(estimator):
    return Pipeline([("preprocessor", build_preprocessor()), ("model", estimator)])
