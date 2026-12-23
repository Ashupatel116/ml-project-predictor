import pandas as pd

table = pd.read_csv("meta_dataset.csv")

print(table.shape)
print(table.isna().sum())
print(table.describe().round(3))
print()
print("Lowest forest scores:")
print(table.sort_values("score_forest").head(5)[["task_id", "rows", "columns", "classes", "score_forest"]])