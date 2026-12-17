import openml

suite = openml.study.get_suite(99)

print("Number of tasks:", len(suite.tasks))
print("First five task ids:", suite.tasks[:5])
