# Study Log: ML Project Predictor

My notes for interviews. Updated after every step. Each entry has what I did, why, key terms, and likely interview questions.

---

## The project in one minute

**Goal:** a tool where you upload a CSV and it predicts how well common ML models will score on it, before you train them.

**How:** I run many datasets through two models (logistic regression and random forest). For each dataset I save simple facts (rows, columns, class balance...) and the scores. Then I train a second model that learns "dataset facts -> expected score".

**Name of the idea:** meta-learning ("learning to learn"). AutoML tools use similar ideas.

**Honest limits:** the predictor only knows the datasets it was trained on, so it can be wrong on data unlike those. I must measure how wrong, and compare against a baseline that always guesses the average score.

---

## Step 0: Tools and setup

**What I did:** installed Python, Git, VS Code; made a project folder; made a virtual environment; installed libraries.

**Key terms**
- **Virtual environment (.venv):** a private folder of libraries for one project, so projects don't clash. Never commit it to Git.
- **requirements.txt:** the list of libraries (made with `pip freeze > requirements.txt`). Anyone can rebuild the environment from it with `pip install -r requirements.txt`.
- **Library:** reusable code someone else wrote (pandas, scikit-learn, openml).

**Interview questions**
- Why use a virtual environment?
- What is requirements.txt for?

---

## Step 1: Git and GitHub

**What I did:** `git init`, made README.md and .gitignore, committed, created a GitHub repo and pushed.

**Commands I used**
- `git add .` stages files. `git commit -m "msg"` saves a snapshot. `git push` uploads to GitHub.
- `git status` shows what will be committed. Run it before every commit.
- `git remote add origin <url>` connects my folder to the GitHub repo.
- `git rm -r --cached .venv` stops tracking a folder without deleting it.
- `git commit --amend` rewrites the last commit. `git push --force` overwrites GitHub's history. Only safe on my own repo with no other users.

**Mistake I made and fixed:** I ran `git add .` before creating `.gitignore`, so the whole `.venv` (about 19,000 files, 164 MB) was committed and pushed. Fix: create .gitignore, untrack .venv, amend the commit, force push.

**Lesson:** create `.gitignore` before the first `git add .`, and check `git status` first.

**Interview questions**
- What is .gitignore and what goes in it?
- What's the difference between commit and push?
- What does `--force` do and why is it dangerous on shared repos?
- Tell me about a Git mistake and how you fixed it. (Use the .venv story.)

---

## Step 2: OpenML, suites and tasks

**What I did:** ran `openml.study.get_suite(99)` and got 72 task ids.

**Key terms**
- **OpenML:** an open platform for sharing datasets, tasks and experiment results.
- **Dataset:** a table of data.
- **Task:** a dataset plus what to predict (the target) and how to evaluate. It's the unit of benchmarking.
- **Suite:** a curated collection of tasks. Suite 99 is **OpenML-CC18**, a benchmark of 72 classification datasets chosen to be a fair, reasonable test set.
- **Classification:** predicting a category (e.g. won / nowin).

**Why a suite:** I need many different datasets so my predictor has something to learn from. A curated suite saves me from picking them by hand.

**Interview questions**
- What is OpenML? What is OpenML-CC18?
- What's the difference between a dataset and a task?
- Why did you use a benchmark suite instead of picking datasets yourself?

---

## Step 3: Loading one dataset and measuring facts

**What I did:** loaded task 3 and measured facts. Result: 3196 rows, 36 columns, 2 classes, 0 missing values, 0 numeric columns (all categorical), class shares about 52% / 48%.

**Key terms**
- **X and y:** X is the input columns (features). y is the answer to predict (target/label).
- **DataFrame vs array:** pandas DataFrame has named columns and mixed types. A numpy array is plain numbers. I need the DataFrame to tell numeric and categorical columns apart. (openml warned that the array default is being removed.)
- **Meta-features:** simple facts about a whole dataset, used as inputs to my predictor.
- **Categorical vs numeric column:** text-like categories vs numbers. Models need categories converted to numbers (one-hot encoding).
- **Class imbalance:** when one class is much rarer than the others. A model can look accurate while ignoring the rare class, so I record "smallest class share".
- **Missing values:** empty cells. They must be filled or removed before most models can train.

**Meta-features so far:** rows, columns, classes, missing_share, numeric_share, smallest_class_share.

**Interview questions**
- What are X and y?
- Why is accuracy misleading on imbalanced data?
- What are meta-features and why use them?
- How do you handle categorical columns and missing values?

---

## Step 4: Reusable function (in progress)

**Goal:** wrap the measuring code in `meta_features(X, y)` returning a dictionary, loop over datasets, collect rows into a pandas DataFrame. Testing on the first 3 tasks before running all 72.

**Key terms**
- **Function:** reusable block of code.
- **Dictionary:** name -> value pairs. One dictionary = one dataset's facts.
- **Test small first:** check on 3 items before running 72, so mistakes are cheap.

---

## Still to come

- Score two models on each dataset with cross-validation (balanced accuracy)
- Handle failures (`try/except`) and save after every dataset
- Train the predictor, test with leave-one-dataset-out
- Compare with a baseline, report honest results
- Streamlit app, deploy, final README

## Terms to learn next
Cross-validation, balanced accuracy, one-hot encoding, pipelines, logistic regression, random forest, overfitting, leave-one-out validation, MAE (mean absolute error), baseline.

## Questions I still can't answer (fill in as I study)
-
