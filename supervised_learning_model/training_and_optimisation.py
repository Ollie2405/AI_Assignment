#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes Training & optimsation as well as evaluation for Task 2

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

'''
# train, tune (5-fold CV), evaluate and
# compare kNN (from scratch, knn.py), Decision Tree and Random Forest classifiers
# on the 72 landmark features from Task 6
'''

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from knn import KNN         
from itertools import product         
import pickle                 
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.model_selection import train_test_split, StratifiedKFold, LeaveOneGroupOut

BASE = Path(__file__).resolve().parent.parent                     # the AI_Assignment folder
DATA_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
NOT_FEATURES = ["filename", "student_id", "label", "label_id"]
RANDOM_STATE = 42                                                 # same shuffle every run (reproducible)
MODEL_DIR = BASE / "models"                                       # saved classifiers for Task 8
FIG_DIR = BASE / "data" / "training_figures"                      # charts for the report and poster

def load_data():
    """The clean table from Task 6 -> X (72 features), y (letters), groups (student IDs)."""
    df = pd.read_csv(DATA_PATH)
    feature_names = [c for c in df.columns if c not in NOT_FEATURES]
    X = df[feature_names].to_numpy()
    y = df["label"].to_numpy()
    groups = df["student_id"].to_numpy()
    return X, y, groups, feature_names

def evaluate(y_true, y_pred):
    """The same two metrics for every classifier.
    accuracy : classes are balanced (38-42 images per letter), so accuracy is meaningful
    macro F1 : F1 per letter, then averaged, so one badly recognised letter is not hidden
    """
    return {"accuracy": accuracy_score(y_true, y_pred),
            "macro_f1": f1_score(y_true, y_pred, average="macro")}

def cross_validate(make_model, X, y, folds=5):
    """5-fold stratified cross-validation on the TRAINING data only.
    make_model: a function that returns a NEW, untrained model (so every fold starts fresh).
    Returns the mean and standard deviation of each metric over the folds.
    """
    splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    scores = {"accuracy": [], "macro_f1": []}
    for train_idx, valid_idx in splitter.split(X, y):
        model = make_model()
        model.fit(X[train_idx], y[train_idx])
        result = evaluate(y[valid_idx], model.predict(X[valid_idx]))
        for name in scores:
            scores[name].append(result[name])
    return {name: (np.mean(values), np.std(values)) for name, values in scores.items()}

def tune(make_model, grid, X, y):
    """Grid search: try every combination of the hyperparameter values in `grid`
    with 5-fold CV on the training data. The best one has the highest macro F1.
    make_model: a function that takes the hyperparameters and returns a new model.
    """
    names = list(grid)
    results = []
    for values in product(*grid.values()):            # every combination
        params = dict(zip(names, values))
        cv = cross_validate(lambda: make_model(**params), X, y)
        results.append({**params, "accuracy": cv["accuracy"][0], "macro_f1": cv["macro_f1"][0]})
    results = pd.DataFrame(results)
    best = results.loc[results["macro_f1"].idxmax()]
    return results, {name: best[name].item() if hasattr(best[name], "item") else best[name]
                     for name in names}
 



def main():
    # ---- Step 1: load the data and split it into training and test sets ----
    X, y, groups, feature_names = load_data()
    print(f"Loaded {X.shape[0]} hands, {X.shape[1]} features, {len(set(y))} letters, "
          f"{len(set(groups))} people")

    # Stratified 80/20 split: every letter keeps the same share in both sets.
    # The test set is put aside now and only used once, at the very end (step f).
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    test_counts = pd.Series(y_test).value_counts()
    print(f"Training set: {X_train.shape[0]} hands")
    print(f"Test set: {X_test.shape[0]} hands "
          f"({test_counts.min()} to {test_counts.max()} per letter)")
    
            # ---- Step 2: metrics (checked on a tiny example with a known answer) ----
    """example = evaluate(["A", "A", "B", "B"], ["A", "A", "B", "A"])
    print(f"\nMetric check: accuracy {example['accuracy']:.2f} (expected 0.75)")"""

        # ---- Step 3: baseline = default hyperparameters, scored with 5-fold CV ----
    baselines = {
        "kNN": lambda: KNN(),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    }
    print("\nBaseline (default settings), 5-fold CV on the training set:")
    for name, make_model in baselines.items():
        cv = cross_validate(make_model, X_train, y_train)
        acc, f1 = cv["accuracy"], cv["macro_f1"]
        print(f"  {name:14s} accuracy {acc[0]:.3f} ± {acc[1]:.3f}   macro F1 {f1[0]:.3f} ± {f1[1]:.3f}")

        # ---- Step 4: tune two hyperparameters per classifier (grid search, 5-fold CV) ----
    knn_grid = {"k": [1, 3, 5, 7, 9, 11, 15, 21], "metric": ["euclidean", "manhattan"]}
    knn_results, knn_best = tune(lambda k, metric: KNN(k=int(k), metric=metric), knn_grid, X_train, y_train)
    print("\nkNN tuning (5-fold CV, macro F1):")
    print(knn_results.pivot(index="k", columns="metric", values="macro_f1").round(3).to_string())
    print("Best kNN settings:", knn_best)

    dt_grid = {"max_depth": [5, 10, 15, 20, 30], "min_samples_leaf": [1, 2, 4, 8]}
    dt_results, dt_best = tune(
        lambda max_depth, min_samples_leaf: DecisionTreeClassifier(
            max_depth=int(max_depth), min_samples_leaf=int(min_samples_leaf), random_state=RANDOM_STATE),
        dt_grid, X_train, y_train)
    print("\nDecision Tree tuning (5-fold CV, macro F1):")
    print(dt_results.pivot(index="max_depth", columns="min_samples_leaf", values="macro_f1").round(3).to_string())
    print("Best Decision Tree settings:", dt_best)

    rf_grid = {"n_estimators": [50, 100, 200, 300], "max_depth": [10, 20, 30]}
    rf_results, rf_best = tune(
        lambda n_estimators, max_depth: RandomForestClassifier(
            n_estimators=int(n_estimators), max_depth=int(max_depth), random_state=RANDOM_STATE),
        rf_grid, X_train, y_train)
    print("\nRandom Forest tuning (5-fold CV, macro F1):")
    print(rf_results.pivot(index="n_estimators", columns="max_depth", values="macro_f1").round(3).to_string())
    print("Best Random Forest settings:", rf_best)

        # ---- Step 5: retrain each classifier on the WHOLE training set with its best settings, then save it ----
    MODEL_DIR.mkdir(exist_ok=True)
    final_models = {
        "kNN": KNN(k=int(knn_best["k"]), metric=knn_best["metric"]),
        "Decision Tree": DecisionTreeClassifier(max_depth=int(dt_best["max_depth"]),
                                                min_samples_leaf=int(dt_best["min_samples_leaf"]),
                                                random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=int(rf_best["n_estimators"]),
                                                max_depth=int(rf_best["max_depth"]),
                                                random_state=RANDOM_STATE),
    }
    print("\nRetrained on the whole training set (performance on the training data itself):")
    for name, model in final_models.items():
        model.fit(X_train, y_train)
        train_scores = evaluate(y_train, model.predict(X_train))
        print(f"  {name:14s} accuracy {train_scores['accuracy']:.3f}   macro F1 {train_scores['macro_f1']:.3f}")
        file_name = name.lower().replace(" ", "_") + ".pkl"
        with open(MODEL_DIR / file_name, "wb") as f:
            pickle.dump(model, f)
    print("Saved models to", MODEL_DIR.relative_to(BASE))

        # ---- Step 6: evaluate each retrained model ONCE on the untouched test set ----
    print("\nTest set (207 hands never used for training or tuning):")
    test_predictions = {}
    for name, model in final_models.items():
        test_predictions[name] = model.predict(X_test)
        test_scores = evaluate(y_test, test_predictions[name])
        print(f"  {name:14s} accuracy {test_scores['accuracy']:.3f}   macro F1 {test_scores['macro_f1']:.3f}")

    # ---- Step 7a: confusion matrices on the test set (which letters get mixed up?) ----
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    letters = sorted(set(y))
    for name, predictions in test_predictions.items():
        matrix = confusion_matrix(y_test, predictions, labels=letters)
        fig, ax = plt.subplots(figsize=(10, 9))
        ConfusionMatrixDisplay(matrix, display_labels=letters).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}: confusion matrix on the test set (rows = true letter)")
        fig.tight_layout()
        fig.savefig(FIG_DIR / f"confusion_{name.lower().replace(' ', '_')}.png", dpi=120)
        plt.close(fig)

    # List the mistakes of the best model as "true -> predicted"
    best_name = "Random Forest"
    mistakes = pd.Series([f"{true} -> {pred}" for true, pred in zip(y_test, test_predictions[best_name])
                          if true != pred]).value_counts()
    print(f"\nMistakes of {best_name} on the test set ({mistakes.sum()} of {len(y_test)}):")
    print(mistakes.to_string())


    # ---- Step 7b: tuning curves and the overall comparison chart ----
    def tuning_plot(results, x, line, title, file_name):
        fig, ax = plt.subplots(figsize=(7, 4))
        for value, group in results.groupby(line):
            ax.plot(group[x], group["macro_f1"], marker="o", label=f"{line} = {value}")
        ax.set_xlabel(x)
        ax.set_ylabel("macro F1 (5-fold CV)")
        ax.set_title(title)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4)
        fig.tight_layout()
        fig.savefig(FIG_DIR / file_name, dpi=120)
        plt.close(fig)

    tuning_plot(knn_results, "k", "metric", "kNN: effect of k and the distance metric", "tuning_knn.png")
    tuning_plot(dt_results, "max_depth", "min_samples_leaf", "Decision Tree: effect of depth and leaf size",
                "tuning_decision_tree.png")
    tuning_plot(rf_results, "n_estimators", "max_depth", "Random Forest: effect of number of trees and depth",
                "tuning_random_forest.png")

    names = list(final_models)
    baseline_f1 = [cross_validate(baselines[n], X_train, y_train)["macro_f1"][0] for n in names]
    tuned_f1 = [knn_results["macro_f1"].max(), dt_results["macro_f1"].max(), rf_results["macro_f1"].max()]
    train_f1 = [evaluate(y_train, final_models[n].predict(X_train))["macro_f1"] for n in names]
    test_f1 = [evaluate(y_test, test_predictions[n])["macro_f1"] for n in names]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    width = 0.2
    positions = np.arange(len(names))
    for i, (label, values) in enumerate([("baseline (CV)", baseline_f1), ("tuned (CV)", tuned_f1),
                                         ("training set", train_f1), ("test set", test_f1)]):
        bars = ax.bar(positions + (i - 1.5) * width, values, width, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=7)
    ax.set_xticks(positions, names)
    ax.set_ylabel("macro F1")
    ax.set_ylim(0.6, 1.05)
    ax.set_title("Classifier comparison: default vs tuned (5-fold CV), training and test")
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "comparison.png", dpi=120)
    plt.close(fig)
    print("\nSaved charts to", FIG_DIR.relative_to(BASE))

        # ---- Step 8: "new person" test: train on 3 people, test on the 4th (Leave-One-Person-Out) ----
    # This estimates accuracy for someone the model has never seen, like a new player in Task 8.
    candidates = {
        "kNN (k=1)": lambda: KNN(k=1),
        "kNN (k=5)": lambda: KNN(k=5),
        "kNN (k=9)": lambda: KNN(k=9),
        "Decision Tree": lambda: DecisionTreeClassifier(max_depth=int(dt_best["max_depth"]),
                                                        min_samples_leaf=int(dt_best["min_samples_leaf"]),
                                                        random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(n_estimators=int(rf_best["n_estimators"]),
                                                        max_depth=int(rf_best["max_depth"]),
                                                        random_state=RANDOM_STATE),
    }
    people = [groups[test_idx][0] for _, test_idx in LeaveOneGroupOut().split(X, y, groups)]
    print("\nNew-person test (macro F1 for each held-out person, then the mean):")
    print(f"  {'held-out person':14s} " + "  ".join(str(p)[-4:] for p in people))
    for name, make_model in candidates.items():
        per_person = []
        for train_idx, test_idx in LeaveOneGroupOut().split(X, y, groups):
            model = make_model()
            model.fit(X[train_idx], y[train_idx])
            per_person.append(evaluate(y[test_idx], model.predict(X[test_idx]))["macro_f1"])
        scores = "  ".join(f"{s:.2f}" for s in per_person)
        print(f"  {name:14s} {scores}   mean {np.mean(per_person):.3f}")


if __name__ == "__main__":
    main()
