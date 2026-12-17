import openml
import pandas as pd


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


suite = openml.study.get_suite(99)
rows = []

for task_id in suite.tasks[:3]:
    task = openml.tasks.get_task(task_id)
    X, y = task.get_X_and_y(dataset_format="dataframe")
    facts = meta_features(X, y)
    facts["task_id"] = task_id
    rows.append(facts)
    print("done", task_id)

table = pd.DataFrame(rows)
print(table)