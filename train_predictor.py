import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict

FEATURES = [
    "rows",
    "columns",
    "classes",
    "missing_share",
    "numeric_share",
    "smallest_class_share",
    "class_entropy",
    "rows_per_column",
    "categorical_columns",
    "max_categories",
    "mean_abs_skew",
    "landmark_stump",
    "landmark_tree3",
]

TARGETS = ["score_logistic", "score_forest"]

table = pd.read_csv("meta_dataset.csv").merge(
    pd.read_csv("extra_features.csv"), on="task_id"
)
X = table[FEATURES]

for target in TARGETS:
    y = table[target]

    # Predictor: each dataset is predicted by a model that never saw it.
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    predicted = cross_val_predict(model, X, y, cv=LeaveOneOut())
    predictor_error = mean_absolute_error(y, predicted)

    # Baseline: predict the average score of the OTHER 71 datasets.
    baseline_predicted = (y.sum() - y) / (len(y) - 1)
    baseline_error = mean_absolute_error(y, baseline_predicted)

    print(target)
    print("  predictor error (MAE):", round(predictor_error, 3))
    print("  baseline error  (MAE):", round(baseline_error, 3))
    print("  predictor better than baseline:", predictor_error < baseline_error)