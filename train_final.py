import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from features import FEATURES

table = pd.read_csv("meta_dataset.csv").merge(
    pd.read_csv("extra_features.csv"), on="task_id"
)
print("datasets used:", len(table))

models = {}
for target in ["score_logistic", "score_forest"]:
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(table[FEATURES], table[target])
    models[target] = model

joblib.dump({"features": FEATURES, "models": models}, "predictor.joblib")
print("saved predictor.joblib")