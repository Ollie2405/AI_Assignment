# Task 7 – Training, tuning and comparing the ASL classifiers

CMP-7058A Artificial Intelligence, Group D07 (100440269, 100429050, 100423557, 100541060)

Task 7 trains supervised classifiers that recognise the static ASL letters A–Z
from the hand-landmark features prepared in Task 6. It tunes them with 5-fold
cross-validation, compares them, and saves the best one.

This is an additional Task 7 study by 100541060, kept in its own folder
`task7_100541060/` so that its `knn.py` and `training_and_optimisation.py` do
not clash with the group's Task 7 in `supervised_learning_model/`, whose Random
Forest (`models/random_forest.pkl`) is the classifier `a3_advGame.py` uses.
All paths below are relative to the project folder; run the commands from there.

| File | Purpose |
|---|---|
| `task7_100541060/knn.py` | k-nearest neighbours **from scratch, Python standard library only** (brief requirement), plus the metric functions used for **every** classifier |
| `task7_100541060/training_and_optimisation.py` | split, tuning, default-vs-best comparison, retraining, saving, test evaluation, figures and summary (brief requirement) |
| `task7_100541060/test_task7.py` | 53 unit/integration tests (`unittest`, standard library) |
| `data/training_results/task7_100541060/` | tables, figures and `summary.md` written by the script (kept apart from `data/training_results/`, which `supervised_learning_model/training_and_optimisation.py` writes) |
| `models/task7_100541060/` | trained classifiers (`best_classifier.pkl` is the one selected by this study). Kept apart from `models/*.pkl`, which `supervised_learning_model/training_and_optimisation.py` writes |

## 1. Input data (from Task 6)

`data/landmarks/asl_landmarks_clean.csv`, written by
`supervised_learning_model/clean.py` → `preprocess.py` → `feature_engineering.py`: 1,034 images (after
removing failed detections, duplicates and extreme outliers).

* **Features (72):** every column except `filename`, `student_id`, `label`,
  `label_id` = 60 wrist-centred, size-normalised landmark coordinates
  (`x1 … z20`) + 12 fingertip distances. This is exactly what Task 6's
  `prepare_features()` returns for one camera hand, in the same order.
* **Target:** `label_id` (A = 0 … Z = 25). `LETTERS[label_id]` turns a
  prediction back into a letter, which is also the Hinger move (A–Y = board
  cells, Z = end the game).
* `filename` and `student_id` are never used as features; they are only used
  for the split manifest and the unseen-signer check.

The loader checks the file: missing columns, non-numeric or missing values,
`label_id` outside 0–25 and `label`/`label_id` disagreements stop the program
with a clear message.

## 2. Method

### Split strategy
A **stratified 80/20 train/test split** (seed 42): 827 training and 207 test
images, with the same letter proportions in both (about 8 test images per
letter, see `class_distribution_split.png`). Stratifying matters with 26
classes and roughly 40 images each: a plain random split could leave a letter
with very few test images. The test set is set aside and used **once**, after
every choice has been made. The split is saved in `train_test_split.csv`.

As an extra check, **leave-one-signer-out** trains on three group members and
tests on the fourth. This shows how well each classifier handles a hand it has
never seen. The random split is more optimistic because photos of the same
person appear in both sets.

### Metrics (a)
Every classifier is measured by the same functions in `knn.py`, which the tests
check against `sklearn.metrics`:

| Metric | Why |
|---|---|
| Accuracy | easy to read; fair here because the classes are balanced (38–42 images) |
| Macro sensitivity (recall) | per-letter detection rate, averaged so every letter counts equally; a letter the game cannot recognise is a move the player cannot make |
| Macro precision | how often a predicted letter is right; wrong predictions make wrong moves |
| **Macro F1** (selection metric) | balances precision and sensitivity per letter; used to pick hyperparameters and the best classifier |
| One-vs-rest ROC AUC | uses the predicted probabilities, so it shows how well each classifier ranks the right letter even when the top guess is wrong; relevant if Task 8 uses a confidence threshold |

### Classifiers and hyperparameters (b, c)
The **baseline** is each library's default values for the tuned hyperparameters.
Every configuration (default included) is scored with **5-fold stratified
cross-validation on the training set only**. The **same five folds** are used
for every classifier and configuration, so the comparison is fair.

| Classifier | Tuned hyperparameters (grid) | Default |
|---|---|---|
| k-NN (from scratch) | `n_neighbors` 1, 3, 5, 7, 9, 11, 15 · `weights` uniform/distance · `metric` euclidean/manhattan (28) | 5, uniform, euclidean |
| Decision Tree | `criterion` gini/entropy · `max_depth` 5, 10, 15, 20, None · `min_samples_leaf` 1, 2, 4, 8 (40) | gini, None, 1 |
| Random Forest | `n_estimators` 50, 100, 200, 400 · `max_features` sqrt, log2, 0.5 (12) | 100, sqrt |
| SVM (RBF) | `C` 0.1, 1, 10, 100, 1000 · `gamma` scale, 0.0001, 0.001, 0.01, 0.1 (25) | 1, scale |

* **k-NN:** a lazy learner. It stores the training set, finds the k nearest
  training hands and lets them vote; `distance` weights a vote by 1/distance.
  It accepts lists, tuples, NumPy arrays or DataFrames and has the same
  `fit/predict/predict_proba` interface as scikit-learn, so the same `X_train`
  and `X_test` go to every classifier. Its predictions match scikit-learn's
  `KNeighborsClassifier` exactly on this data (tested).
* **Decision Tree:** splits on one feature at a time, so it is easy to explain;
  `max_depth` and `min_samples_leaf` limit overfitting.
* **Random Forest:** many trees on bootstrap samples with random feature subsets,
  combined by voting, to reduce the variance of a single tree.
* **SVM:** maximum-margin classifier with an RBF kernel. Features are
  standardised in a pipeline, so the scaler is fitted on the training folds only
  and is saved with the model. Probabilities come from sigmoid calibration
  (`CalibratedClassifierCV`, internal 5-fold).
* The SVM grid was **widened** (C up to 1000, gamma down to 0.0001) after the
  first run picked its edge values. After widening, C=100 and C=1000 with
  gamma=0.001 score the same (0.95856 vs 0.95859), so the search has levelled
  off.

The best configuration has the highest mean CV macro F1 (ties: higher
accuracy, then lower spread). It is then **retrained on the whole training
set** (d), **saved** (e) and **evaluated on the test set** (f). The **best
classifier overall** is chosen by cross-validation, never by test score (h).

## 3. Results

Generated by `python training_and_optimisation.py` (seed 42) with Python
3.12.16, NumPy 1.26.4, pandas 3.0.6, scikit-learn 1.9.1. The full tables are in
`data/training_results/task7_100541060/summary.md` and `model_comparison.csv`.

**Cross-validation (training set, mean ± std over 5 folds)**

| Classifier | Default CV macro F1 | Best CV macro F1 | Best configuration |
|---|---|---|---|
| k-NN (from scratch) | 0.8557 ± 0.0347 | 0.8970 ± 0.0225 | k=1, uniform, euclidean |
| Decision Tree | 0.8464 ± 0.0186 | 0.8492 ± 0.0174 | gini, max_depth=15, min_samples_leaf=1 |
| Random Forest | 0.9387 ± 0.0123 | 0.9387 ± 0.0123 | n_estimators=100, sqrt (= default) |
| SVM (RBF) | 0.8807 ± 0.0227 | **0.9586 ± 0.0178** | C=1000, gamma=0.001 |

**Retrained on the whole training set, then tested once**

| Classifier | Train acc. | Test acc. | Test macro precision | Test macro sensitivity | Test macro F1 | Test ROC AUC |
|---|---|---|---|---|---|---|
| k-NN | 1.0000 | 0.8986 | 0.9062 | 0.8990 | 0.8968 | 0.9475 |
| Decision Tree | 0.9988 | 0.8647 | 0.8736 | 0.8633 | 0.8620 | 0.9290 |
| Random Forest | 1.0000 | 0.9469 | 0.9510 | 0.9471 | 0.9454 | 0.9987 |
| **SVM (RBF)** | 0.9964 | **0.9710** | **0.9726** | **0.9712** | **0.9704** | 0.9983 |

**Unseen signer (accuracy when that member's images were not used for training)**

| Classifier | 100423557 | 100429050 | 100440269 | 100541060 | Mean |
|---|---|---|---|---|---|
| k-NN | 0.8467 | 0.8538 | 0.6850 | 0.8301 | 0.8039 |
| Decision Tree | 0.8084 | 0.7615 | 0.6693 | 0.7683 | 0.7519 |
| Random Forest | 0.8621 | 0.9077 | 0.7559 | 0.8687 | 0.8486 |
| SVM (RBF) | 0.9310 | 0.9385 | 0.7874 | 0.8610 | 0.8795 |

**What the tuning showed** (`tuning_*.png`)
* k-NN: distance weighting beats uniform voting for every k > 1 (mean CV F1
  0.873 vs 0.840 across the grid), and scores generally fall as k grows. k = 1 is best:
  the closest training hand is the most reliable vote, and larger k mixes in
  hands of similar letters.
* Decision Tree: depth 5 underfits badly (macro F1 ≈ 0.45 with gini); from
  depth 10 upwards the score levels off (≈ 0.85). Gini beats entropy and larger
  leaves only lower the score, so tuning gains very little (+0.003).
* Random Forest: the default is already best; more trees do not help beyond 100
  (the differences are smaller than the fold-to-fold spread).
* SVM: tuning gives the largest gain (+0.078). Small C underfits, gamma=0.1 is
  too local (score levels off at ≈ 0.84), and large C with small gamma works best.

**Best classifier: SVM (RBF kernel).** It has the highest CV macro F1, and the
gap to the runner-up, Random Forest (0.0199), is larger than one standard
deviation of the fold scores. On the test set it makes 6 mistakes out of 207
(B→E, G→T, J→N, N→M, N→S, Z→P). It is also the most robust to an unseen
signer (mean 0.88). Prediction takes well under 1 ms per image, so it is fast
enough for the Task 8 camera loop. `train_vs_test.png` shows k-NN (k=1), the
tree and the forest fitting the training set perfectly but losing more on the
test set; the SVM has the smallest train–test gap.

## 4. How to run

Run from the project folder (`AI_Assignment`), in the Python environment used
for MediaPipe (Python 3.12):

```powershell
python -m pip install numpy pandas scikit-learn matplotlib   # once, if missing
python task7_100541060/knn.py                                   # k-NN tester (standard library only)
python task7_100541060/training_and_optimisation.py             # full Task 7 run, about 4-6 minutes
python task7_100541060/training_and_optimisation.py --quick     # small grids, about 30 s, a check only (not for reporting)
python task7_100541060/training_and_optimisation.py --help      # options: --data --output --models --classifiers --seed --test-size --skip-signer-check
python -m unittest discover -s task7_100541060 -v               # tests
```

Expected console output of the full run: each configuration's CV macro F1,
then per classifier the best configuration and its train/test scores, a
comparison table, and the justification of the best classifier. It writes:

* `data/training_results/task7_100541060/`: `summary.md`, `summary.json`, `model_comparison.csv`,
  `cv_results_<classifier>.csv`, `per_class_test_<classifier>.csv`,
  `train_test_split.csv`, `unseen_signer.csv`, and figures (g):
  `class_distribution_split.png`, `tuning_<classifier>.png`,
  `cv_default_vs_best.png`, `train_vs_test.png`, `test_metrics_comparison.png`,
  `confusion_matrix_<classifier>.png`, `unseen_signer.png`
* `models/task7_100541060/`: `knn.pkl`, `decision_tree.pkl`, `random_forest.pkl`, `svm.pkl` and
  `best_classifier.pkl` (a copy of the selected one)

The tests need the Task 6 files for the end-to-end and integration tests. If
these are missing, those 8 tests are skipped and the reason is printed.

### Using this study's saved model
Run this in its own process: this folder's `knn` module must not be mixed with
`supervised_learning_model/knn.py`, which `a3_advGame.py` uses.
```python
import sys
sys.path.insert(0, "task7_100541060")
sys.path.append("supervised_learning_model")      # feature_engineering imports preprocess
from training_and_optimisation import load_model, predict_letter
from feature_engineering import prepare_features

bundle = load_model()                       # models/task7_100541060/best_classifier.pkl; load ONCE, keep in memory
features = prepare_features(points)         # points = 21 MediaPipe landmarks as a (21, 3) array
letter = predict_letter(bundle, features)   # 'A'..'Z' = Hinger move
letter, confidence = predict_letter(bundle, features, return_probability=True)
```
Each saved file is a dictionary: `model`, `classifier`, `params`,
`feature_columns`, `label_names`, CV/train/test scores and library versions.

## 5. Dependencies
* `knn.py`: Python standard library only (`math`, `heapq`, `operator`,
  `numbers`); a test checks this.
* `training_and_optimisation.py`: NumPy, pandas, scikit-learn, matplotlib, plus
  `knn.py`.
* `test_task7.py`: `unittest`; the ML tests skip if those libraries are missing.

## 6. Limitations
* **Small test set:** about 8 images per letter, so one mistake moves that
  letter's sensitivity by 12.5 %, and test differences of 1–2 % between
  classifiers are only 2–4 images. This is why selection uses cross-validation.
* **Optimistic random split:** every member appears in both training and test
  sets. Accuracy on a new signer is lower (SVM mean 0.88, and 0.79 for member
  100440269), which is closer to what Task 8 will see with a new user.
* **k = 1** memorises the training set (training accuracy 1.0 by construction)
  and is sensitive to noisy landmarks.
* **J and Z** involve movement in real ASL but are captured as static poses.
* **Pickle files** depend on library versions: load them with a similar
  scikit-learn/NumPy version (the run above used scikit-learn 1.9.1 with
  NumPy < 2, which matches the lab PCs' MediaPipe setup). If loading fails,
  re-run the script to regenerate them. Only load model files you trust.
* Prediction timings depend on the computer (the pure-Python k-NN measured
  0.7–3.3 ms per image on the same machine across runs).
