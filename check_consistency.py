import openml
import pandas as pd

from features import compute_features

task = openml.tasks.get_task(3)
X, y = task.get_X_and_y(dataset_format="dataframe")
fresh = compute_features(X, y)

stored = pd.read_csv("meta_dataset.csv").merge(
    pd.read_csv("extra_features.csv"), on="task_id"
)
stored = stored[stored["task_id"] == 3].iloc[0]

for name, value in fresh.items():
    print(f"{name}: fresh={value:.4f} stored={stored[name]:.4f}")