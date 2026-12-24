import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict

BASIC = ["rows", "columns", "classes", "missing_share", "numeric_share", "smallest_class_share"]
EXTRA = ["class_entropy", "rows_per_column", "categorical_columns", "max_categories", "mean_abs_skew"]
LANDMARKS = ["landmark_stump", "landmark_tree3"]

SETS = {
    "basic only": BASIC,
    "basic + extra facts": BASIC + EXTRA,
    "basic + landmarks": BASIC + LANDMARKS,
    "all": BASIC + EXTRA + LANDMARKS,
}

table = pd.read_csv("meta_dataset.csv").merge(
    pd.read_csv("extra_features.csv"), on="task_id"
)
print("datasets used:", len(table))

for target in ["score_logistic", "score_forest"]:
    y = table[target]
    print(target)
    for name, features in SETS.items():
        model = RandomForestRegressor(n_estimators=200, random_state=42)
        predicted = cross_val_predict(model, table[features], y, cv=LeaveOneOut())
        print(f"  {name}: {mean_absolute_error(y, predicted):.3f}")