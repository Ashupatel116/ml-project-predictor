import openml

task = openml.tasks.get_task(3)
X, y = task.get_X_and_y(dataset_format="dataframe")

print("Type of X:", type(X))
print("Rows, columns:", X.shape)
print("Number of classes:", y.nunique())
print("Share of missing values:", X.isna().mean().mean())
print("Share of numeric columns:", X.select_dtypes("number").shape[1] / X.shape[1])
print("Class shares:")
print(y.value_counts(normalize=True))