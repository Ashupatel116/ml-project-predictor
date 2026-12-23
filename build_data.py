import os 
import openml
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def meta_features(X, y):
    shares = y.value_counts(normalize=True)
    return {
        "rows": X.shape[0],
        "columns": X.shape[1],
        "classes": y.nunique(),
        "missing_share": X.isna().mean().mean(),
        "numeric_share": X.select_dtypes("number").shape[1] / X.shape[1],
        "smallest_class_share": shares.min(),
    }


def model_scores(X, y):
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
        "logistic": LogisticRegression(max_iter=1000),
        "forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    }
    return {
        f"score_{name}": cross_val_score(
            make_pipeline(prep, model), X, y, cv=cv, scoring="balanced_accuracy"
        ).mean()
        for name, model in models.items()
    }

OUTPUT = "meta_dataset.csv"

suite = openml.study.get_suite(99)

if os.path.exists(OUTPUT):
    rows = pd.read_csv(OUTPUT).to_dict("records")
else:
    rows = []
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
        facts = meta_features(X, y)
        facts["task_id"] = task_id
        facts.update(model_scores(X, y))
        rows.append(facts)
        pd.DataFrame(rows).to_csv(OUTPUT, index=False)
        print("done", task_id, "-", len(rows), "saved")
    except Exception as error:
        print("skipped", task_id, "-", error)