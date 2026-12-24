"""Facts about a dataset. Used for training AND for the app, so both stay identical."""
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

MAX_ROWS = 5000
FEATURES = [
    "rows",
    "columns",
    "classes",
    "missing_share",
    "numeric_share",
    "smallest_class_share",
    "landmark_stump",
    "landmark_tree3",
]


def sample_rows(X, y):
    if len(X) > MAX_ROWS:
        X = X.sample(MAX_ROWS, random_state=42)
        y = y.loc[X.index]
    return X, y


def landmark_scores(X, y):
    numeric = X.select_dtypes("number").columns
    categorical = X.columns.difference(numeric)
    prep = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                       StandardScaler()), numeric),
        (make_pipeline(SimpleImputer(strategy="most_frequent", keep_empty_features=True),
                       OneHotEncoder(handle_unknown="ignore", max_categories=20)), categorical),
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    models = {
        "landmark_stump": DecisionTreeClassifier(max_depth=1, random_state=42),
        "landmark_tree3": DecisionTreeClassifier(max_depth=3, random_state=42),
    }
    return {
        name: cross_val_score(
            make_pipeline(prep, model), X, y, cv=cv, scoring="balanced_accuracy"
        ).mean()
        for name, model in models.items()
    }


def compute_features(X, y):
    X, y = sample_rows(X, y)
    shares = y.value_counts(normalize=True)
    facts = {
        "rows": X.shape[0],
        "columns": X.shape[1],
        "classes": y.nunique(),
        "missing_share": X.isna().mean().mean(),
        "numeric_share": X.select_dtypes("number").shape[1] / X.shape[1],
        "smallest_class_share": shares.min(),
    }
    facts.update(landmark_scores(X, y))
    return {name: facts[name] for name in FEATURES}
