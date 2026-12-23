# Study Log: ML Project Predictor

This is my learning diary for the project. I write it as I build, so it covers what I did, why I did it, the mistakes I made, and the concepts I had to learn. I'm a fresher, and many of these ideas (OpenML, benchmark suites, meta-learning, pipelines) were new to me when I started.

**Last updated:** after building the full meta-dataset (72 datasets).

---

## 1. What this project is

**Question I'm trying to answer:** before someone spends hours training models on a dataset, can a tool tell them roughly how well common models will do?

**My approach (meta-learning):**
1. Take many datasets and train two models on each: logistic regression and random forest.
2. For each dataset, record simple facts about it (number of rows, columns, classes, and so on) and the score each model got.
3. Train a second model that learns the link between those facts and the scores.
4. Build a small app: upload a CSV, get the expected scores.

**Meta-learning** means "learning to learn": using results from many past learning tasks to predict how a new one will go. AutoML tools use related ideas, so this is not a new invention. My aim is to build it properly and report honestly how accurate it is.

**Why I picked it:** it needs the whole ML workflow (data collection, cleaning, validation, modelling, evaluation, a deployed app), and the evaluation can be checked rather than assumed.

## 2. Status

- [x] Environment setup, Git and GitHub
- [x] Learn how OpenML works and get the list of datasets
- [x] Measure simple facts (meta-features) about each dataset
- [x] Score two models on every dataset with cross-validation
- [x] Run all 72 datasets and save `meta_dataset.csv`
- [x] Check the collected data
- [ ] Train the predictor
- [ ] Test it on datasets it has not seen, against a simple baseline
- [ ] Build the web app
- [ ] Deploy and finish the README with results and limitations

---

## 3. What I did, step by step

### Step 0: Tools and setup
I installed Python, Git and VS Code, made a project folder and created a **virtual environment** (`.venv`) for this project's libraries. I installed pandas, scikit-learn, openml, matplotlib and streamlit, then saved the list with `pip freeze > requirements.txt`.

**What I learned**
- A **virtual environment** keeps one project's libraries separate from others. It must be **activated** in each new terminal. I once ran `pip show scikit-learn` without it active and got "not found", because pip was looking in the wrong place. Now I check that my terminal line starts with `(.venv)`.
- `requirements.txt` lets anyone rebuild my environment with `pip install -r requirements.txt`, so the `.venv` folder itself never needs to be shared.

### Step 1: Git and GitHub
I started the repo with `git init`, made a README and `.gitignore`, committed, created a GitHub repository and pushed.

**A mistake I made, and how I fixed it.** I ran `git add .` before my `.gitignore` existed, so Git committed and pushed my whole `.venv` folder: about 19,000 files and 164 MB. The fix:
1. Create `.gitignore` containing `.venv/`, `__pycache__/` and `*.pyc`.
2. `git rm -r --cached .venv` to stop tracking the folder without deleting it from my computer.
3. `git add .` and `git status` to check only the right files were staged.
4. `git commit --amend` to rewrite the commit, then `git push --force`.

`--force` overwrites history on GitHub, so it's dangerous on shared repositories. I used it only because this was my own new repo with a single commit.

**Lesson:** create `.gitignore` before the first `git add .`, and run `git status` before every commit.

**Commands I now use confidently:** `git add`, `git commit -m`, `git push`, `git status`, `git log --oneline`, `git ls-files`.

### Step 2: OpenML and benchmark suites
I needed many different datasets. Instead of picking them by hand, I used **OpenML**, an open platform where researchers share datasets, tasks and experiment results.

- A **dataset** is a table of data.
- A **task** is a dataset plus the column to predict and how to evaluate it.
- A **suite** is a curated collection of tasks. Suite 99 is **OpenML-CC18**, a benchmark of 72 classification datasets chosen to be a fair and varied test set.

I confirmed my connection worked with `openml.study.get_suite(99)`, which returned 72 tasks.

### Step 3: Loading one dataset and measuring facts
I loaded task 3 and looked at it before writing any bigger code. It has 3,196 rows, 36 columns and 2 classes, no missing values, and every column is categorical. The two classes are about 52% and 48%.

**What I learned**
- **X** is the input columns (features), and **y** is the answer to predict (the target).
- I request a pandas **DataFrame**, not a numpy array. A DataFrame keeps column names and tells me which columns are numeric and which are categories. OpenML warned that the array format is being phased out.
- **Class imbalance** matters. If 95% of rows are one class, a model can look 95% accurate while ignoring the rare class.

**The six facts (meta-features) I record for every dataset**

| Fact | Meaning |
|---|---|
| `rows` | number of examples |
| `columns` | number of input columns |
| `classes` | number of different answers |
| `missing_share` | share of empty cells (0 to 1) |
| `numeric_share` | share of columns that are numbers |
| `smallest_class_share` | share of the rarest class |

### Step 4: Scoring models with cross-validation
For every dataset I score two models. Each score goes through a **pipeline**:
- Numeric columns: fill missing values with the median, then scale them.
- Category columns: fill missing values with the most common value, then **one-hot encode** (each category becomes its own 0/1 column).
- Then the model: **logistic regression** (simple and fast) or **random forest** (many decision trees voting).

I measure each with **3-fold stratified cross-validation**. The data is split into three parts; the model trains on two and is tested on the third, three times, and the scores are averaged. Because the cleaning is inside the pipeline, it is re-learned inside each fold, so the test part never influences the cleaning (this avoids data leakage).

The score is **balanced accuracy**, the average accuracy over each class, so a rare class counts as much as a common one.

### Step 5: Running all 72 datasets safely
A long job on 72 datasets can fail halfway, so I built in protection:
- `try/except` around each dataset, so one failure only prints "skipped" and the loop continues.
- The CSV is saved after every dataset, so nothing is lost.
- The script reads the existing CSV on start and skips datasets already done, so I can stop it with Ctrl + C and run it again to **resume**.
- Datasets above 5,000 rows are randomly sampled down to 5,000 so each one finishes in a reasonable time.

The full run took about 25 minutes. **71 datasets finished and one was skipped** (task 167124) with `IncompleteRead`: the internet connection dropped while downloading a roughly 190 MB dataset. That was a network error, not a code error. Because the script is resumable, I re-ran it, and it downloaded only that one. I now have all **72** rows.

### Step 6: Checking the data before modelling
I wrote `check_data.py` to look at `meta_dataset.csv` before using it.

- Shape `(72, 9)`: 72 datasets, 9 columns. No missing values anywhere.
- Rows per dataset range from 500 to 5,000 (my cap). Columns range from 4 to 3,072.
- Mean balanced accuracy: **random forest 0.785**, **logistic regression 0.746**.
- Scores range from about 0.19 to 0.995, so the data has easy and hard datasets. That variety is what a predictor needs.

**A correction I learned from.** I first expected all scores to be between 0.5 and 1.0, but the minimums were about 0.22 and 0.19. That is not a bug. For balanced accuracy, random guessing scores about **1 divided by the number of classes**. A 10-class dataset has a guessing level near 0.10, so 0.2 is poor but still above chance. A score only means something when compared with the chance level and a baseline.

---

## 4. Concepts I can now explain

- **Meta-learning:** using results from many tasks to predict how a new task will go.
- **Meta-features:** simple facts about a whole dataset, used as inputs to the predictor.
- **Benchmark suite (OpenML-CC18):** a curated set of datasets for fair comparison.
- **X and y:** inputs and target.
- **One-hot encoding:** turning each category into its own 0/1 column.
- **Pipeline:** chaining cleaning and model so the same steps run inside every test fold.
- **Cross-validation:** testing on unseen parts of the data by rotating which part is held out.
- **Balanced accuracy and chance level:** per-class average accuracy, where guessing scores about 1 divided by the number of classes.
- **Class imbalance:** why plain accuracy can mislead.
- **Resumable jobs and error handling:** `try/except`, saving after each unit of work.

## 5. Questions I should be able to answer in an interview

1. Walk me through your project in one minute.
2. Why did you use a benchmark suite instead of choosing datasets yourself?
3. Why cross-validation instead of one train/test split?
4. Why balanced accuracy instead of plain accuracy?
5. A model scored 0.3. Is that bad? (Depends on the number of classes. Compare with chance and a baseline.)
6. What did you do when one dataset failed? (Found it was a network error, made the script resumable, retried it.)
7. Tell me about a Git mistake and how you fixed it. (The `.venv` story above.)
8. What are the weaknesses of your approach? (See the next section.)

## 6. Known limitations so far

- Only **72 datasets**, so the predictor will have limited examples to learn from.
- Only **classification** and only **two models**.
- Large datasets are **sampled to 5,000 rows**, so the predictor sees an approximation of their size.
- Only six simple facts describe each dataset. They may not capture everything that makes a dataset hard.
- Datasets in this benchmark are cleaned and curated, so messy real-world CSVs may behave differently.

I will measure how large the prediction error is, not just assume it is small.

## 7. Next steps

1. Train a regression model to predict each score from the six facts.
2. Test with **leave-one-dataset-out**: hold out one dataset, train on the other 71, predict it, and repeat for all 72.
3. Compare the error (MAE) with a baseline that always predicts the average score.
4. Build the Streamlit app, deploy it and write up the results, including where it fails.
