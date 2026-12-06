#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes Training & optimisation as well as evaluation for Task 7

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   06/12/2026
"""

'''
# train, tune (5-fold CV), evaluate and
# compare kNN (from scratch, knn.py), Decision Tree and Random Forest classifiers
# on the 72 landmark features from Task 6
#
# Task 7(g)/(h): the tables, figures and the optimisation summary are saved in
# data/training_results/ (see summary.md there).
#
# Run from the project folder:
#     python supervised_learning_model/training_and_optimisation.py
#     python supervised_learning_model/training_and_optimisation.py --no-save-models
#         (re-creates the results without overwriting the models in models/)
'''

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from matplotlib.figure import Figure          # figures are saved to files, no window needed
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from knn import KNN         
from itertools import product         
import pickle                 


BASE = Path(__file__).resolve().parent.parent                     # the AI_Assignment folder
DATA_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
NOT_FEATURES = ["filename", "student_id", "label", "label_id"]
RANDOM_STATE = 42                                                 # same shuffle every run (reproducible)
MODEL_DIR = BASE / "models"                                       # saved classifiers for Task 8
RESULTS_DIR = BASE / "data" / "training_results"                  # Task 7(g)/(h) tables and figures
COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]             # fixed colour order for the figures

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
        results.append({**params, "accuracy": cv["accuracy"][0], "macro_f1": cv["macro_f1"][0],
                        "accuracy_std": cv["accuracy"][1], "macro_f1_std": cv["macro_f1"][1]})
    results = pd.DataFrame(results)
    best = results.loc[results["macro_f1"].idxmax()]
    return results, {name: best[name].item() if hasattr(best[name], "item") else best[name]
                     for name in names}
 



# ---------------------------------------------------------------------------
# Task 7(g)/(h): tables, figures and the optimisation summary
# ---------------------------------------------------------------------------

def _figure(width=8, height=4.5, ncols=1):
    """A figure with quiet axes (recessive grid, no top/right lines)."""
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, ncols))
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e3e3e3", linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, (axes[0] if ncols == 1 else axes)


def _bar_labels(ax, bars, tops=None):
    """Write each bar's value above it (above its error bar when tops is given)."""
    tops = [bar.get_height() for bar in bars] if tops is None else list(tops)
    for bar, top in zip(bars, tops):
        ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, top),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7)


def plot_class_split(y_train, y_test, path):
    """Images per letter in the training and test sets."""
    letters = sorted(set(y_train) | set(y_test))
    train = pd.Series(y_train).value_counts().reindex(letters, fill_value=0)
    test = pd.Series(y_test).value_counts().reindex(letters, fill_value=0)
    fig, ax = _figure(12, 4)
    x = np.arange(len(letters))
    ax.bar(x - 0.2, train.values, 0.38, color=COLOURS[0], label=f"Training set ({len(y_train)})")
    ax.bar(x + 0.2, test.values, 0.38, color=COLOURS[1], label=f"Test set ({len(y_test)})")
    ax.set_xticks(x, letters)
    ax.set_xlabel("Letter")
    ax.set_ylabel("Images")
    ax.set_title("Class distribution after the stratified 80/20 split")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(path, dpi=150)
    return pd.DataFrame({"letter": letters, "train": train.values, "test": test.values})


def plot_knn_tuning(results, default_f1, path):
    """kNN: CV macro F1 against k, one line per distance metric."""
    fig, ax = _figure()
    for colour, metric in zip(COLOURS, sorted(results["metric"].unique())):
        rows = results[results["metric"] == metric].sort_values("k")
        ax.errorbar(rows["k"], rows["macro_f1"], yerr=rows["macro_f1_std"], marker="o", markersize=6,
                    capsize=3, linewidth=2, color=colour, label=metric)
    ax.axhline(default_f1, color="#666666", linestyle="--", linewidth=1.2,
               label=f"default (k=5, euclidean) = {default_f1:.3f}")
    ax.set_xticks(sorted(results["k"].unique()))
    ax.set_xlabel("k (number of neighbours)")
    ax.set_ylabel("Mean 5-fold CV macro F1 (line = 1 std)")
    ax.set_title("kNN tuning: k and distance metric")
    ax.legend(frameon=False)
    fig.savefig(path, dpi=150)


def plot_tuning_heatmap(results, index, columns, title, path):
    """Two-hyperparameter grid as a heatmap of CV macro F1 (best cell marked *)."""
    table = results.pivot(index=index, columns=columns, values="macro_f1")
    fig, ax = _figure(7, 4.5)
    ax.grid(False)
    image = ax.imshow(table.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_xlabel(columns)
    ax.set_ylabel(index)
    best = np.unravel_index(np.nanargmax(table.values), table.shape)
    middle = (np.nanmin(table.values) + np.nanmax(table.values)) / 2
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            value = table.values[i, j]
            ax.text(j, i, f"{value:.3f}" + (" *" if (i, j) == best else ""), ha="center", va="center",
                    fontsize=8, color="white" if value > middle else "#191919")
    ax.set_title(f"{title}\n(mean 5-fold CV macro F1 on the training set; * = best)")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.savefig(path, dpi=150)


def plot_default_vs_best(comparison, path):
    """CV macro F1 with the default and with the best hyperparameters."""
    fig, ax = _figure()
    x = np.arange(len(comparison))
    width = 0.38
    for offset, prefix, label, colour in ((-width / 2, "default", "Default hyperparameters", COLOURS[0]),
                                          (width / 2, "best", "Best configuration", COLOURS[1])):
        means = comparison[f"{prefix}_cv_macro_f1"].to_numpy()
        stds = comparison[f"{prefix}_cv_macro_f1_std"].to_numpy()
        bars = ax.bar(x + offset, means, width * 0.92, yerr=stds, capsize=3, color=colour, label=label,
                      error_kw={"ecolor": "#666666", "elinewidth": 1})
        _bar_labels(ax, bars, means + stds)
    ax.set_xticks(x, comparison["classifier"])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean 5-fold CV macro F1 (line = 1 std)")
    ax.set_title("Cross-validation on the training set: default vs tuned")
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.savefig(path, dpi=150)


def plot_train_vs_test(comparison, path):
    """Accuracy and macro F1 of the retrained models on the training and test sets."""
    fig, axes = _figure(12, 4.5, ncols=2)
    x = np.arange(len(comparison))
    width = 0.38
    for ax, metric, label in zip(axes, ("accuracy", "macro_f1"), ("Accuracy", "Macro F1")):
        for offset, prefix, name, colour in ((-width / 2, "train", "Training set", COLOURS[0]),
                                             (width / 2, "test", "Test set", COLOURS[1])):
            bars = ax.bar(x + offset, comparison[f"{prefix}_{metric}"], width * 0.92, color=colour, label=name)
            _bar_labels(ax, bars)
        ax.set_xticks(x, comparison["classifier"])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(label)
        ax.set_title(f"{label}: best configuration retrained on the whole training set")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=2, loc="outside lower center")
    fig.savefig(path, dpi=150)


def plot_confusion(y_true, y_pred, labels, title, path):
    """Test-set confusion matrix (rows = true letter, columns = predicted)."""
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap="Blues", vmin=0)
    ax.set_xticks(range(len(labels)), labels, fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > matrix.max() / 2 else "#191919")
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("True letter")
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Test images")
    fig.savefig(path, dpi=150)
    return matrix


def write_summary(comparison, best, path):
    """Task 7(h): optimisation approach, comparison and justification of the best classifier,
    written from the measured numbers."""
    ranked = comparison.sort_values("best_cv_macro_f1", ascending=False).reset_index(drop=True)
    winner = ranked.iloc[0]
    runner = ranked.iloc[1]
    gap = winner["best_cv_macro_f1"] - runner["best_cv_macro_f1"]
    lines = [
        "# Task 7 results (generated by supervised_learning_model/training_and_optimisation.py)", "",
        "## Optimisation approach", "",
        "1. Stratified 80/20 train/test split (seed 42); the test set is used once, at the end.",
        "2. Baseline: each classifier with its default hyperparameters, 5-fold stratified "
        "cross-validation (CV) on the training set.",
        "3. Grid search over two hyperparameters per classifier, every combination scored with the same "
        "5-fold CV; the best combination has the highest mean macro F1.",
        "4. The best configuration is retrained on the whole training set, saved to models/, and "
        "evaluated once on the test set.",
        "5. The best classifier overall is chosen by its CV macro F1 (training data only), not by the "
        "test score, so the test result stays an unbiased estimate.", "",
        "Metrics: accuracy (classes are balanced, 38-42 images per letter) and macro F1 (F1 per letter, "
        "averaged, so a badly recognised letter is not hidden).", "",
        "## Cross-validation and test results", "",
        "| Classifier | Default settings | Default CV macro F1 | Best settings | Best CV macro F1 "
        "| Train accuracy | Test accuracy | Test macro F1 |",
        "|---|---|---|---|---|---|---|---|"]
    for row in comparison.itertuples():
        lines.append(f"| {row.classifier} | {row.default_params} | {row.default_cv_macro_f1:.3f} ± "
                     f"{row.default_cv_macro_f1_std:.3f} | {row.best_params} | {row.best_cv_macro_f1:.3f} ± "
                     f"{row.best_cv_macro_f1_std:.3f} | {row.train_accuracy:.3f} | {row.test_accuracy:.3f} "
                     f"| {row.test_macro_f1:.3f} |")
    effect = ", ".join(f"{row.classifier} {row.best_cv_macro_f1 - row.default_cv_macro_f1:+.3f}"
                       for row in comparison.itertuples())
    note = ""
    forest = comparison[comparison["classifier"] == "Random Forest"]
    if len(forest) and (forest["best_cv_macro_f1"] == forest["default_cv_macro_f1"]).all():
        note = (" For the Random Forest the best setting (max_depth=20) grows the same trees as the "
                "default (no depth limit), so its score does not change.")
    lines += ["", f"Effect of tuning on the mean CV macro F1: {effect}.{note}"]
    lines += ["", "## Best classifier", "",
              f"**{best}** is chosen: its tuned configuration ({winner['best_params']}) has the highest mean "
              f"5-fold CV macro F1 on the training set ({winner['best_cv_macro_f1']:.3f} ± "
              f"{winner['best_cv_macro_f1_std']:.3f}). The runner-up is {runner['classifier']} "
              f"({runner['best_cv_macro_f1']:.3f} ± {runner['best_cv_macro_f1_std']:.3f}); the gap "
              f"({gap:.3f}) is " + ("larger than" if gap > winner["best_cv_macro_f1_std"] else "within")
              + " one standard deviation of the fold scores. "
              f"On the held-out test set it reaches accuracy {winner['test_accuracy']:.3f} and macro F1 "
              f"{winner['test_macro_f1']:.3f}; it is saved as models/"
              f"{best.lower().replace(' ', '_')}.pkl and used by a3_advGame.py (Task 8).", "",
              "Figures: class_distribution_split.png, tuning_knn.png, tuning_decision_tree.png, "
              "tuning_random_forest.png, cv_default_vs_best.png, train_vs_test.png, "
              "confusion_matrix_*.png. Tables: model_comparison.csv, cv_baseline.csv, cv_tuning_*.csv, "
              "classification_report_*.csv, class_split.csv.", ""]
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main(save_models=True):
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

    # Task 7(g): class distribution of the two sets
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plot_class_split(y_train, y_test, RESULTS_DIR / "class_distribution_split.png").to_csv(
        RESULTS_DIR / "class_split.csv", index=False)
    
            # ---- Step 2: metrics (checked on a tiny example with a known answer) ----
    """example = evaluate(["A", "A", "B", "B"], ["A", "A", "B", "A"])
    print(f"\nMetric check: accuracy {example['accuracy']:.2f} (expected 0.75)")"""

        # ---- Step 3: baseline = default hyperparameters, scored with 5-fold CV ----
    baselines = {
        "kNN": lambda: KNN(),
        "Decision Tree": lambda: DecisionTreeClassifier(random_state=RANDOM_STATE),
        "Random Forest": lambda: RandomForestClassifier(random_state=RANDOM_STATE),
    }
    default_params = {"kNN": "k=5, metric=euclidean",
                      "Decision Tree": "max_depth=None, min_samples_leaf=1",
                      "Random Forest": "n_estimators=100, max_depth=None"}
    baseline_cv = {}
    print("\nBaseline (default settings), 5-fold CV on the training set:")
    for name, make_model in baselines.items():
        cv = cross_validate(make_model, X_train, y_train)
        baseline_cv[name] = cv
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

    # Task 7(g): save the CV results of the baseline and of every setting tested
    pd.DataFrame([{"classifier": name, "settings": default_params[name],
                   "accuracy": cv["accuracy"][0], "accuracy_std": cv["accuracy"][1],
                   "macro_f1": cv["macro_f1"][0], "macro_f1_std": cv["macro_f1"][1]}
                  for name, cv in baseline_cv.items()]).to_csv(RESULTS_DIR / "cv_baseline.csv", index=False)
    tuning = {"kNN": (knn_results, knn_best), "Decision Tree": (dt_results, dt_best),
              "Random Forest": (rf_results, rf_best)}
    for name, (results, _) in tuning.items():
        results.to_csv(RESULTS_DIR / f"cv_tuning_{name.lower().replace(' ', '_')}.csv", index=False)
    plot_knn_tuning(knn_results, baseline_cv["kNN"]["macro_f1"][0], RESULTS_DIR / "tuning_knn.png")
    plot_tuning_heatmap(dt_results, "max_depth", "min_samples_leaf", "Decision Tree tuning",
                        RESULTS_DIR / "tuning_decision_tree.png")
    plot_tuning_heatmap(rf_results, "n_estimators", "max_depth", "Random Forest tuning",
                        RESULTS_DIR / "tuning_random_forest.png")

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
    train_results = {}
    for name, model in final_models.items():
        model.fit(X_train, y_train)
        train_scores = evaluate(y_train, model.predict(X_train))
        train_results[name] = train_scores
        print(f"  {name:14s} accuracy {train_scores['accuracy']:.3f}   macro F1 {train_scores['macro_f1']:.3f}")
        file_name = name.lower().replace(" ", "_") + ".pkl"
        if save_models:
            with open(MODEL_DIR / file_name, "wb") as f:
                pickle.dump(model, f)
    if save_models:
        print("Saved models to", MODEL_DIR.relative_to(BASE))
    else:
        print("Models NOT saved (--no-save-models): the files in models/ are unchanged")

        # ---- Step 6: evaluate each retrained model ONCE on the untouched test set ----
    print("\nTest set (207 hands never used for training or tuning):")
    test_predictions = {}
    test_results = {}
    letters = sorted(set(y))
    for name, model in final_models.items():
        test_predictions[name] = model.predict(X_test)
        test_scores = evaluate(y_test, test_predictions[name])
        test_results[name] = test_scores
        print(f"  {name:14s} accuracy {test_scores['accuracy']:.3f}   macro F1 {test_scores['macro_f1']:.3f}")
        # Task 7(g): confusion matrix and per-letter precision / recall (sensitivity) / F1
        slug = name.lower().replace(" ", "_")
        plot_confusion(y_test, test_predictions[name], letters,
                       f"{name}: test-set confusion matrix (accuracy {test_scores['accuracy']:.3f})",
                       RESULTS_DIR / f"confusion_matrix_{slug}.png")
        report = classification_report(y_test, test_predictions[name], labels=letters,
                                       output_dict=True, zero_division=0)
        pd.DataFrame(report).transpose().to_csv(RESULTS_DIR / f"classification_report_{slug}.csv")

        # ---- Step 7 (Task 7(g)/(h)): compare the classifiers and justify the best one ----
    comparison = pd.DataFrame([{
        "classifier": name,
        "default_params": default_params[name],
        "default_cv_accuracy": baseline_cv[name]["accuracy"][0],
        "default_cv_macro_f1": baseline_cv[name]["macro_f1"][0],
        "default_cv_macro_f1_std": baseline_cv[name]["macro_f1"][1],
        "best_params": ", ".join(f"{key}={int(value) if isinstance(value, float) and value.is_integer() else value}"
                                 for key, value in tuning[name][1].items()),
        "best_cv_accuracy": tuning[name][0].loc[tuning[name][0]["macro_f1"].idxmax(), "accuracy"],
        "best_cv_macro_f1": tuning[name][0].loc[tuning[name][0]["macro_f1"].idxmax(), "macro_f1"],
        "best_cv_macro_f1_std": tuning[name][0].loc[tuning[name][0]["macro_f1"].idxmax(), "macro_f1_std"],
        "train_accuracy": train_results[name]["accuracy"], "train_macro_f1": train_results[name]["macro_f1"],
        "test_accuracy": test_results[name]["accuracy"], "test_macro_f1": test_results[name]["macro_f1"],
    } for name in final_models])
    best = comparison.loc[comparison["best_cv_macro_f1"].idxmax(), "classifier"]
    comparison["selected_as_best"] = comparison["classifier"] == best
    comparison.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    plot_default_vs_best(comparison, RESULTS_DIR / "cv_default_vs_best.png")
    plot_train_vs_test(comparison, RESULTS_DIR / "train_vs_test.png")
    write_summary(comparison, best, RESULTS_DIR / "summary.md")
    print(f"\nBest classifier by 5-fold CV macro F1 (training data only): {best}")
    print("Tables, figures and summary.md saved to", RESULTS_DIR.relative_to(BASE))
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Task 7: train, tune, evaluate and compare the classifiers.")
    parser.add_argument("--no-save-models", action="store_true",
                        help="re-create the results without overwriting the models in models/")
    main(save_models=not parser.parse_args().no_save_models)
