import os

import numpy as np
import openml
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

OUTPUT = "extra_features.csv"


def extra_features(X, y):
    numeric = X.select_dtypes("number")
    categorical = X.drop(columns=numeric.columns)
    shares = y.value_counts(normalize=True)
    skew = numeric.skew().abs().mean() if numeric.shape[1] > 0 else 0.0
    max_categories = categorical.nunique().max() if categorical.shape[1] > 0 else 0
    return {
        "class_entropy": float(-(shares * np.log(shares)).sum()),
        "rows_per_column": X.shape[0] / X.shape[1],
        "categorical_columns": categorical.shape[1],
        "max_categories": int(max_categories),
        "mean_abs_skew": float(0.0 if np.isnan(skew) else skew),
    }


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


if __name__ == "__main__":
    suite = openml.study.get_suite(99)
    rows = pd.read_csv(OUTPUT).to_dict("records") if os.path.exists(OUTPUT) else []
    done = {row["task_id"] for row in rows}

    for task_id in suite.tasks:
        if task_id in done:
            continue
        try:
            task = openml.tasks.get_task(task_id)
            X, y = task.get_X_and_y(dataset_format="dataframe")
            if len(X) > 5000:
                X = X.sample(5000, random_state=42)
                y = y.loc[X.index]
            facts = {"task_id": task_id}
            facts.update(extra_features(X, y))
            facts.update(landmark_scores(X, y))
            rows.append(facts)
            pd.DataFrame(rows).to_csv(OUTPUT, index=False)
            print("done", task_id, "-", len(rows), "saved")
        except Exception as error:
            print("skipped", task_id, "-", error)
