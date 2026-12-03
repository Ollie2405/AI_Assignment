#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   01/12/2026

Task 7: train, improve (tune), evaluate, compare and save supervised
classifiers that recognise the static ASL letters A-Z from the Task 6
landmark features (data/landmarks/asl_landmarks_clean.csv).

Classifiers: k-NN (from scratch, knn.py), Decision Tree, Random Forest and
Support Vector Machine (scikit-learn).

Steps (brief, Task 7 a-h):
  1. Load the Task 6 clean table: 72 features (60 normalised landmark
     coordinates + 12 fingertip distances) and the encoded label label_id.
  2. Stratified 80/20 train/test split (same split for every classifier).
  3. For each classifier, 5-fold stratified cross-validation on the TRAINING
     set only: the library-default hyperparameters (baseline) and every
     configuration in a grid of at least two hyperparameters.
  4. Pick the configuration with the highest mean CV macro F1.
  5. Retrain it on the whole training set, report its training performance
     and save it (models/task7_100541060/<classifier>.pkl).
  6. Evaluate it once on the held-out test set.
  7. Choose the best classifier overall by cross-validation (never by test
     score) and save it as models/task7_100541060/best_classifier.pkl for Task 8.
  8. Tables and figures in data/training_results/task7_100541060/, plus an extra check of how
     well each tuned classifier recognises a signer it has never seen.

Run from the project folder:
    python task7_100541060/training_and_optimisation.py            # full run
    python task7_100541060/training_and_optimisation.py --quick    # small grids, fast check
    python task7_100541060/training_and_optimisation.py --help
"""

import argparse
import itertools
import json
import math
import pickle
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import sklearn
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure        # object-oriented API: no GUI backend needed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from knn import (KNNClassifier, METRIC_NAMES, classification_metrics,
                 confusion_matrix, precision_recall_f1)

# ----------------------------------------------------------------------------
# Paths and settings (all relative to the project folder)
# ----------------------------------------------------------------------------
BASE = Path(__file__).resolve().parent.parent             # the project folder (this file is in task7_100541060/)
DATA_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
RESULTS_DIR = BASE / "data" / "training_results" / "task7_100541060"   # own folder: data/training_results/ belongs to the other Task 7 script
MODELS_DIR = BASE / "models" / "task7_100541060"   # own folder: models/*.pkl belong to the other Task 7 script
BEST_MODEL_FILE = "best_classifier.pkl"

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"                   # label_id 0..25 -> letter
NON_FEATURE_COLUMNS = ("filename", "student_id", "label", "label_id")
TEST_SIZE = 0.2
N_FOLDS = 5
RANDOM_STATE = 42
SELECTION_METRIC = "f1"                                   # macro F1

METRIC_LABELS = {"accuracy": "Accuracy", "precision": "Macro precision",
                 "sensitivity": "Macro sensitivity", "f1": "Macro F1",
                 "roc_auc": "ROC AUC (OvR)"}

# Chart colours: fixed categorical order (never cycled), quiet text and grid
SERIES_COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600",
                  "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT_COLOUR, MUTED_COLOUR, GRID_COLOUR = "#191919", "#666666", "#e3e3e3"
CONFUSION_CMAP = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])


# ----------------------------------------------------------------------------
# Classifiers: how to build each one, its defaults and its tuning grid
# ----------------------------------------------------------------------------

def _build_knn(params, seed):
    return KNNClassifier(**params)


def _build_decision_tree(params, seed):
    return DecisionTreeClassifier(random_state=seed, **params)


def _build_random_forest(params, seed):
    return RandomForestClassifier(random_state=seed, **params)


def _build_svm(params, seed):
    # The RBF kernel depends on distances, so features are standardised first.
    # The scaler is inside the pipeline: it is fitted on training folds only
    # and is saved with the model, so Task 8 can pass the raw 72 features.
    # An SVM gives margins, not probabilities; CalibratedClassifierCV turns the
    # margins into probabilities (Platt/sigmoid scaling, internal 5-fold CV),
    # which ROC AUC and the Task 8 confidence need. With ensemble=False the
    # prediction is always the most probable class. (This replaces
    # SVC(probability=True), deprecated in scikit-learn 1.9.)
    svm = SVC(kernel="rbf", **params)
    return Pipeline([("scaler", StandardScaler()),
                     ("svc", CalibratedClassifierCV(svm, method="sigmoid", cv=5, ensemble=False))])


# "default" = the library default values of the tuned hyperparameters (baseline).
# "plot"    = which hyperparameter goes on the x-axis of the tuning figure and
#             which ones become separate lines (other ones: best value is used).
CLASSIFIERS = {
    "knn": {
        "label": "k-NN (from scratch)",
        "build": _build_knn,
        "default": {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"},
        "grid": {"n_neighbors": [1, 3, 5, 7, 9, 11, 15],
                 "weights": ["uniform", "distance"],
                 "metric": ["euclidean", "manhattan"]},
        "quick_grid": {"n_neighbors": [1, 5], "weights": ["uniform", "distance"],
                       "metric": ["euclidean"]},
        "plot": {"x": "n_neighbors", "series": ["weights", "metric"]},
    },
    "decision_tree": {
        "label": "Decision Tree",
        "build": _build_decision_tree,
        "default": {"criterion": "gini", "max_depth": None, "min_samples_leaf": 1},
        "grid": {"criterion": ["gini", "entropy"],
                 "max_depth": [5, 10, 15, 20, None],
                 "min_samples_leaf": [1, 2, 4, 8]},
        "quick_grid": {"criterion": ["gini", "entropy"], "max_depth": [10, None],
                       "min_samples_leaf": [1]},
        "plot": {"x": "max_depth", "series": ["criterion"]},
    },
    "random_forest": {
        "label": "Random Forest",
        "build": _build_random_forest,
        "default": {"n_estimators": 100, "max_features": "sqrt"},
        "grid": {"n_estimators": [50, 100, 200, 400],
                 "max_features": ["sqrt", "log2", 0.5]},
        "quick_grid": {"n_estimators": [20, 50], "max_features": ["sqrt"]},
        "plot": {"x": "n_estimators", "series": ["max_features"]},
    },
    "svm": {
        "label": "SVM (RBF kernel)",
        "build": _build_svm,
        "default": {"C": 1.0, "gamma": "scale"},
        # C and gamma span 4-5 orders of magnitude; the grid was widened to
        # C=1000 and gamma=0.0001 after the first run picked its edge values.
        "grid": {"C": [0.1, 1.0, 10.0, 100.0, 1000.0],
                 "gamma": ["scale", 0.0001, 0.001, 0.01, 0.1]},
        "quick_grid": {"C": [1.0, 10.0], "gamma": ["scale"]},
        "plot": {"x": "C", "series": ["gamma"]},
    },
}


def build_classifier(name, params, seed=RANDOM_STATE):
    """Create an untrained classifier `name` with hyperparameters `params`."""
    if name not in CLASSIFIERS:
        raise ValueError(f"Unknown classifier {name!r}; choose from {list(CLASSIFIERS)}")
    return CLASSIFIERS[name]["build"](dict(params), seed)


def grid_configurations(grid):
    """All combinations of a {hyperparameter: [values]} grid, as dicts."""
    names = list(grid)
    return [dict(zip(names, values)) for values in itertools.product(*grid.values())]


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------

def load_dataset(path=DATA_PATH):
    """Load the Task 6 clean landmark table.

    Returns (X, y, feature_columns, meta):
      X  float array (n_samples, n_features) - every column except
         filename, student_id, label and label_id (72 for the Task 6 file)
      y  int array of label_id values (A=0 ... Z=25)
      meta  DataFrame with the non-feature columns (for the split manifest)
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Clean landmark file not found: {path}\n"
            "It is produced by Task 6 (supervised_learning_model/clean.py, preprocess.py, feature_engineering.py). "
            "Pull the latest main branch or run Task 6 first.")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"{path} contains no rows")
    missing = [c for c in ("label", "label_id") if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing column(s) {missing}; is it the Task 6 clean file?")

    feature_columns = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    if not feature_columns:
        raise ValueError(f"{path} has no feature columns")
    features = df[feature_columns].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
    bad_rows = np.where(~np.isfinite(features).all(axis=1))[0]
    if len(bad_rows):
        raise ValueError(f"{len(bad_rows)} row(s) have missing or non-numeric feature values "
                         f"(first: data row {bad_rows[0] + 1})")

    label_id = pd.to_numeric(df["label_id"], errors="coerce")
    valid_id = label_id.notna() & (label_id % 1 == 0) & label_id.between(0, len(LETTERS) - 1)
    if not valid_id.all():
        raise ValueError(f"label_id must be a whole number 0-25; bad value in data row "
                         f"{int(np.where(~valid_id)[0][0]) + 1}")
    y = label_id.to_numpy(dtype=int)
    expected = np.array([LETTERS[i] for i in y])
    mismatch = np.where(df["label"].astype(str).str.upper().to_numpy() != expected)[0]
    if len(mismatch):
        raise ValueError(f"label and label_id disagree in {len(mismatch)} row(s) "
                         f"(first: data row {mismatch[0] + 1})")

    meta = df[[c for c in NON_FEATURE_COLUMNS if c in df.columns]].copy()
    return features, y, feature_columns, meta


def split_indices(y, test_size=TEST_SIZE, seed=RANDOM_STATE):
    """Stratified train/test split of row indices (same letter mix in both)."""
    if not 0 < test_size < 1:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}")
    counts = np.bincount(y)
    present = counts[counts > 0]
    if present.min() < 2:
        raise ValueError("Every letter needs at least 2 rows for a stratified split")
    try:
        return train_test_split(np.arange(len(y)), test_size=test_size,
                                random_state=seed, stratify=y)
    except ValueError as error:
        raise ValueError(f"Cannot make a stratified split with test_size={test_size}: {error}") from None


def make_folds(y_train, n_folds=N_FOLDS, seed=RANDOM_STATE):
    """Stratified k-fold indices (positions inside the training set).

    Made once and reused for EVERY classifier and configuration, so all of
    them are compared on exactly the same folds.
    """
    smallest = np.bincount(y_train)[np.bincount(y_train) > 0].min()
    if smallest < n_folds:
        raise ValueError(f"The smallest letter has {smallest} training rows; "
                         f"{n_folds}-fold cross-validation needs at least {n_folds}")
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(folds.split(np.zeros(len(y_train)), y_train))


# ----------------------------------------------------------------------------
# Training, cross-validation and evaluation
# ----------------------------------------------------------------------------

def predict_with_scores(model, X):
    """Predicted labels and class probabilities for any of the classifiers."""
    if hasattr(model, "predict_with_proba"):                # from-scratch kNN: one pass
        return model.predict_with_proba(X)
    return model.predict(X), model.predict_proba(X)


def evaluate_model(model, X, y):
    """The Task 7 metric set (knn.classification_metrics) for a trained model."""
    predictions, scores = predict_with_scores(model, X)
    return classification_metrics(y, predictions, scores, model.classes_)


def cross_validate(name, params, X, y, folds, seed=RANDOM_STATE):
    """Mean and standard deviation of every metric over the given folds."""
    per_fold = {m: [] for m in METRIC_NAMES}
    fit_seconds = []
    for train_idx, val_idx in folds:
        model = build_classifier(name, params, seed)
        start = time.perf_counter()
        model.fit(X[train_idx], y[train_idx])
        fit_seconds.append(time.perf_counter() - start)
        metrics = evaluate_model(model, X[val_idx], y[val_idx])
        for m in METRIC_NAMES:
            per_fold[m].append(metrics[m])

    result = {}
    for m in METRIC_NAMES:
        values = [v for v in per_fold[m] if v is not None]
        result[f"cv_{m}_mean"] = float(np.mean(values)) if values else math.nan
        result[f"cv_{m}_std"] = float(np.std(values)) if values else math.nan
    result["fit_seconds"] = float(np.mean(fit_seconds))
    return result


def tune_classifier(name, X_train, y_train, folds, seed=RANDOM_STATE, quick=False):
    """Cross-validate the default configuration and every grid configuration.

    Returns (results, best): results is a list of dicts (one per
    configuration, default first); best is the one with the highest mean CV
    macro F1 (ties: higher accuracy, then lower F1 spread, then earlier).
    """
    spec = CLASSIFIERS[name]
    grid = spec["quick_grid"] if quick else spec["grid"]
    candidates = [("default", spec["default"])]
    candidates += [("grid", params) for params in grid_configurations(grid)]

    results = []
    for number, (kind, params) in enumerate(candidates, start=1):
        scores = cross_validate(name, params, X_train, y_train, folds, seed)
        results.append({"classifier": name, "configuration": kind,
                        "params": dict(params), **scores})
        print(f"    [{number:>2}/{len(candidates)}] {kind:<7} {_params_text(params):<55} "
              f"CV macro F1 {scores['cv_f1_mean']:.4f} +/- {scores['cv_f1_std']:.4f}", flush=True)

    best = max(results, key=lambda r: (r[f"cv_{SELECTION_METRIC}_mean"],
                                       r["cv_accuracy_mean"], -r[f"cv_{SELECTION_METRIC}_std"]))
    return results, best


def train_and_test(name, params, X_train, y_train, X_test, y_test, seed=RANDOM_STATE):
    """Retrain on the whole training set, then evaluate on train and test."""
    model = build_classifier(name, params, seed)
    start = time.perf_counter()
    model.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    train_metrics = evaluate_model(model, X_train, y_train)
    start = time.perf_counter()
    test_predictions, test_scores = predict_with_scores(model, X_test)
    seconds_per_image = (time.perf_counter() - start) / len(X_test)
    test_metrics = classification_metrics(y_test, test_predictions, test_scores, model.classes_)

    classes = [int(c) for c in model.classes_]
    return {"model": model,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "test_predictions": [int(p) for p in test_predictions],
            "confusion_matrix": confusion_matrix(y_test, test_predictions, labels=classes),
            "per_class": precision_recall_f1(y_test, test_predictions, labels=classes),
            "classes": classes,
            "fit_seconds": fit_seconds,
            "predict_seconds_per_image": seconds_per_image}


def unseen_signer_evaluation(X, y, groups, best_params, seed=RANDOM_STATE):
    """Extra generalisation check: train on three group members, test on the
    fourth (leave-one-signer-out), using each classifier's tuned settings."""
    rows = []
    for name, params in best_params.items():
        for signer in sorted(set(groups)):
            held_out = groups == signer
            model = build_classifier(name, params, seed).fit(X[~held_out], y[~held_out])
            metrics = evaluate_model(model, X[held_out], y[held_out])
            rows.append({"classifier": name, "held_out_student": signer,
                         "n_test": int(held_out.sum()), **metrics})
        print(f"    {CLASSIFIERS[name]['label']}: done", flush=True)
    return rows


# ----------------------------------------------------------------------------
# Saving and loading models (used by Task 8)
# ----------------------------------------------------------------------------

def save_model(path, model, name, params, feature_columns, extra=None):
    """Pickle a trained model together with what is needed to use it later."""
    bundle = {
        "model": model,
        "classifier": name,
        "display_name": CLASSIFIERS[name]["label"],
        "params": dict(params),
        "feature_columns": list(feature_columns),
        "label_names": list(LETTERS),             # model output label_id -> letter
        "created": datetime.now().isoformat(timespec="seconds"),
        "versions": _versions(),
    }
    bundle.update(extra or {})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as handle:
        pickle.dump(bundle, handle)
    return bundle


def load_model(path=MODELS_DIR / BEST_MODEL_FILE):
    """Load a model bundle saved by this script (only load files you trust:
    pickle can run code). Raises FileNotFoundError / ValueError."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Model file not found: {path}. Run training_and_optimisation.py first.")
    with open(path, "rb") as handle:
        bundle = pickle.load(handle)
    required = {"model", "feature_columns", "label_names"}
    if not isinstance(bundle, dict) or not required <= set(bundle):
        raise ValueError(f"{path} is not a model saved by training_and_optimisation.py")
    return bundle


def predict_letter(bundle, features, return_probability=False):
    """Predict the ASL letter for ONE hand.

    features: the 72 values from Task 6 prepare_features() (shape (72,) or
    (1, 72)), in the order of bundle["feature_columns"]. Returns the letter
    ('A'-'Z'), or (letter, probability) if return_probability is True.
    """
    values = np.asarray(features, dtype=float).reshape(-1)
    expected = len(bundle["feature_columns"])
    if values.size != expected:
        raise ValueError(f"Expected {expected} feature values, got {values.size}")
    if not np.all(np.isfinite(values)):
        raise ValueError("Feature values must be finite numbers")
    model = bundle["model"]
    predictions, probabilities = predict_with_scores(model, values.reshape(1, -1))
    label_id = int(predictions[0])
    letter = bundle["label_names"][label_id]
    if not return_probability:
        return letter
    column = [int(c) for c in model.classes_].index(label_id)
    return letter, float(np.asarray(probabilities)[0][column])


# ----------------------------------------------------------------------------
# Figures (matplotlib, saved as PNG)
# ----------------------------------------------------------------------------

def _new_axes(width, height, ncols=1):
    fig = Figure(figsize=(width, height), layout="constrained")
    axes = fig.subplots(1, ncols)
    for ax in np.atleast_1d(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color(MUTED_COLOUR)
        ax.tick_params(colors=MUTED_COLOUR, labelcolor=TEXT_COLOUR)
        ax.grid(axis="y", color=GRID_COLOUR, linewidth=0.8)
        ax.set_axisbelow(True)
    return fig, axes


def _save(fig, path):
    fig.savefig(path, dpi=150, facecolor="white")
    return path


def _bar_labels(ax, bars, tops=None, fmt="{:.3f}"):
    """Write each bar's value above it (above its error bar when tops is given)."""
    tops = [bar.get_height() for bar in bars] if tops is None else tops
    for bar, top in zip(bars, tops):
        ax.annotate(fmt.format(bar.get_height()), (bar.get_x() + bar.get_width() / 2, top),
                    xytext=(0, 2), textcoords="offset points", ha="center", va="bottom",
                    fontsize=7, color=TEXT_COLOUR)


def plot_class_distribution(y_train, y_test, path):
    """Images per letter in the training and test sets."""
    fig, ax = _new_axes(12, 4)
    x = np.arange(len(LETTERS))
    width = 0.4
    train_counts = np.bincount(y_train, minlength=len(LETTERS))
    test_counts = np.bincount(y_test, minlength=len(LETTERS))
    ax.bar(x - width / 2, train_counts, width * 0.92, color=SERIES_COLOURS[0], label=f"Training ({len(y_train)})")
    ax.bar(x + width / 2, test_counts, width * 0.92, color=SERIES_COLOURS[1], label=f"Test ({len(y_test)})")
    ax.set_xticks(x, list(LETTERS))
    ax.set_xlabel("Letter")
    ax.set_ylabel("Images")
    ax.set_title("Class distribution after the stratified 80/20 split", color=TEXT_COLOUR)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    return _save(fig, path)


def plot_tuning(name, results, path):
    """Mean CV macro F1 against one hyperparameter, one line per setting of
    the others (best value used for any remaining hyperparameter)."""
    spec = CLASSIFIERS[name]
    x_param, series_params = spec["plot"]["x"], spec["plot"]["series"]
    grid_rows = [r for r in results if r["configuration"] == "grid"]
    default = next(r for r in results if r["configuration"] == "default")
    x_values = list(dict.fromkeys(r["params"][x_param] for r in grid_rows))
    series_keys = list(dict.fromkeys(tuple(r["params"][p] for p in series_params) for r in grid_rows))
    if len(series_keys) > len(SERIES_COLOURS):
        raise ValueError("Too many lines for the colour palette")

    fig, ax = _new_axes(8, 4.5)
    best_overall = (None, -1.0)
    for colour, key in zip(SERIES_COLOURS, series_keys):
        ys = []
        for x_value in x_values:
            matching = [r["cv_f1_mean"] for r in grid_rows
                        if r["params"][x_param] == x_value
                        and tuple(r["params"][p] for p in series_params) == key]
            ys.append(max(matching) if matching else math.nan)
        label = ", ".join(f"{p}={v}" for p, v in zip(series_params, key))
        ax.plot(range(len(x_values)), ys, marker="o", markersize=6, linewidth=2, color=colour, label=label)
        for i, value in enumerate(ys):
            if not math.isnan(value) and value > best_overall[1]:
                best_overall = (i, value)
    ax.axhline(default["cv_f1_mean"], color=MUTED_COLOUR, linestyle="--", linewidth=1.2,
               label=f"default ({_params_text(default['params'])}) = {default['cv_f1_mean']:.3f}")
    if best_overall[0] is not None:
        ax.annotate(f"best {best_overall[1]:.3f}", (best_overall[0], best_overall[1]),
                    xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8, color=TEXT_COLOUR)
    ax.set_xticks(range(len(x_values)), [str(v) for v in x_values])
    ax.set_xlabel(x_param)
    ax.set_ylabel("Mean 5-fold CV macro F1")
    ax.set_title(f"{spec['label']}: hyperparameter tuning", color=TEXT_COLOUR)
    ax.legend(frameon=False, fontsize=8, loc="best")
    return _save(fig, path)


def plot_default_vs_best(summaries, path):
    """Cross-validation macro F1 of the default and the best configuration."""
    fig, ax = _new_axes(8, 4.5)
    x = np.arange(len(summaries))
    width = 0.38
    for offset, key, label, colour in ((-width / 2, "default_cv", "Default hyperparameters", SERIES_COLOURS[0]),
                                       (width / 2, "best_cv", "Best configuration", SERIES_COLOURS[1])):
        means = [s[key]["cv_f1_mean"] for s in summaries]
        stds = [s[key]["cv_f1_std"] for s in summaries]
        bars = ax.bar(x + offset, means, width * 0.92, yerr=stds, capsize=3, color=colour, label=label,
                      error_kw={"ecolor": MUTED_COLOUR, "elinewidth": 1})
        _bar_labels(ax, bars, tops=[m + s for m, s in zip(means, stds)])
    ax.set_xticks(x, [CLASSIFIERS[s["classifier"]]["label"] for s in summaries])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean 5-fold CV macro F1 (bar = mean, line = 1 std)")
    ax.set_title("Cross-validation: default vs tuned hyperparameters", color=TEXT_COLOUR)
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _save(fig, path)


def plot_train_vs_test(summaries, path):
    """Accuracy and macro F1 on the whole training set and on the test set."""
    fig, axes = _new_axes(12, 4.5, ncols=2)
    x = np.arange(len(summaries))
    width = 0.38
    for ax, metric in zip(axes, ("accuracy", "f1")):
        for offset, key, label, colour in ((-width / 2, "train_metrics", "Training set", SERIES_COLOURS[0]),
                                           (width / 2, "test_metrics", "Test set", SERIES_COLOURS[1])):
            bars = ax.bar(x + offset, [s[key][metric] for s in summaries], width * 0.92,
                          color=colour, label=label)
            _bar_labels(ax, bars)
        ax.set_xticks(x, [CLASSIFIERS[s["classifier"]]["label"] for s in summaries], fontsize=8)
        ax.set_ylim(0, 1.08)
        ax.set_ylabel(METRIC_LABELS[metric])
        ax.set_title(f"{METRIC_LABELS[metric]}: retrained best configuration", color=TEXT_COLOUR)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncols=2, loc="outside lower center")
    return _save(fig, path)


def plot_test_comparison(summaries, path):
    """Dot plot of every test metric for every classifier."""
    fig, ax = _new_axes(8, 4.5)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID_COLOUR, linewidth=0.8)
    offsets = np.linspace(-0.24, 0.24, len(summaries)) if len(summaries) > 1 else [0.0]
    for colour, offset, summary in zip(SERIES_COLOURS, offsets, summaries):
        values = [summary["test_metrics"][m] for m in METRIC_NAMES]
        ax.scatter([v if v is not None else math.nan for v in values],
                   np.arange(len(METRIC_NAMES)) + offset, s=50, color=colour,
                   edgecolors="white", linewidths=1.5, zorder=3,
                   label=CLASSIFIERS[summary["classifier"]]["label"])
    ax.set_yticks(range(len(METRIC_NAMES)), [METRIC_LABELS[m] for m in METRIC_NAMES])
    ax.invert_yaxis()
    ax.set_xlabel("Score on the held-out test set")
    ax.set_title("Test-set performance of the tuned classifiers", color=TEXT_COLOUR)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    return _save(fig, path)


def plot_confusion_matrix(matrix, classes, title, path):
    """Test-set confusion matrix (rows = true letter, columns = predicted)."""
    matrix = np.asarray(matrix)
    fig = Figure(figsize=(9, 8), layout="constrained")
    ax = fig.subplots()
    image = ax.imshow(matrix, cmap=CONFUSION_CMAP, vmin=0)
    letters = [LETTERS[c] for c in classes]
    ax.set_xticks(range(len(classes)), letters, fontsize=8)
    ax.set_yticks(range(len(classes)), letters, fontsize=8)
    threshold = matrix.max() / 2 if matrix.max() else 1
    for i in range(len(classes)):
        for j in range(len(classes)):
            if matrix[i, j]:
                ax.text(j, i, int(matrix[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if matrix[i, j] > threshold else TEXT_COLOUR)
    ax.set_xlabel("Predicted letter")
    ax.set_ylabel("True letter")
    ax.set_title(title, color=TEXT_COLOUR)
    fig.colorbar(image, ax=ax, shrink=0.8, label="Test images")
    return _save(fig, path)


def plot_unseen_signer(summaries, signer_rows, path):
    """Random-split test accuracy vs accuracy on a signer never seen in training."""
    fig, ax = _new_axes(8, 4.5)
    x = np.arange(len(summaries))
    width = 0.38
    random_split = [s["test_metrics"]["accuracy"] for s in summaries]
    per_signer = [[r["accuracy"] for r in signer_rows if r["classifier"] == s["classifier"]] for s in summaries]
    means = [float(np.mean(v)) for v in per_signer]
    low = [m - min(v) for m, v in zip(means, per_signer)]
    high = [max(v) - m for m, v in zip(means, per_signer)]
    bars = ax.bar(x - width / 2, random_split, width * 0.92, color=SERIES_COLOURS[0], label="Stratified random test set")
    _bar_labels(ax, bars)
    bars = ax.bar(x + width / 2, means, width * 0.92, color=SERIES_COLOURS[1], yerr=[low, high], capsize=3,
                  error_kw={"ecolor": MUTED_COLOUR, "elinewidth": 1},
                  label="Unseen signer (mean; line = worst to best signer)")
    _bar_labels(ax, bars, tops=[m + h for m, h in zip(means, high)])
    ax.set_xticks(x, [CLASSIFIERS[s["classifier"]]["label"] for s in summaries])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("Generalisation to a group member not seen in training", color=TEXT_COLOUR)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    return _save(fig, path)


# ----------------------------------------------------------------------------
# Reporting helpers
# ----------------------------------------------------------------------------

def _params_text(params):
    return ", ".join(f"{k}={v}" for k, v in params.items()) or "(library defaults)"


def _versions():
    return {"python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "matplotlib": matplotlib.__version__}


def _fmt(value, digits=4):
    return "n/a" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def _relative(path):
    try:
        return Path(path).resolve().relative_to(BASE).as_posix()
    except ValueError:
        return str(path)


def _results_frame(results):
    """CV results as a table: one row per configuration, one column per
    hyperparameter plus the metrics."""
    rows = []
    for r in results:
        row = {"configuration": r["configuration"], "params": json.dumps(r["params"])}
        row.update({f"param_{k}": ("None" if v is None else v) for k, v in r["params"].items()})
        row.update({k: v for k, v in r.items() if k.startswith("cv_") or k == "fit_seconds"})
        rows.append(row)
    return pd.DataFrame(rows)


def choose_best_classifier(summaries):
    """Best overall = highest mean CV macro F1 of the tuned configuration
    (ties: higher CV accuracy). The test set is NOT used for this choice."""
    return max(summaries, key=lambda s: (s["best_cv"][f"cv_{SELECTION_METRIC}_mean"],
                                         s["best_cv"]["cv_accuracy_mean"]))


def justification_text(summaries, best):
    """Plain-English justification built only from the measured numbers."""
    ranked = sorted(summaries, key=lambda s: s["best_cv"]["cv_f1_mean"], reverse=True)
    cv = best["best_cv"]
    test = best["test_metrics"]
    lines = [f"**{CLASSIFIERS[best['classifier']]['label']}** is chosen as the best classifier overall: "
             f"its tuned configuration ({_params_text(best['best_params'])}) has the highest mean "
             f"5-fold cross-validation macro F1 on the training set "
             f"({_fmt(cv['cv_f1_mean'])} ± {_fmt(cv['cv_f1_std'])})."]
    if len(ranked) > 1:
        runner = ranked[1] if ranked[0] is best else ranked[0]
        gap = cv["cv_f1_mean"] - runner["best_cv"]["cv_f1_mean"]
        close = gap <= cv["cv_f1_std"]
        lines.append(f"The runner-up is {CLASSIFIERS[runner['classifier']]['label']} "
                     f"({_fmt(runner['best_cv']['cv_f1_mean'])} ± {_fmt(runner['best_cv']['cv_f1_std'])}). "
                     f"The gap ({_fmt(gap)}) is "
                     + ("within one standard deviation of the fold scores, so the two are close."
                        if close else "larger than one standard deviation of the fold scores."))
    lines.append(f"On the held-out test set, used only once after all choices were made, it reaches "
                 f"accuracy {_fmt(test['accuracy'])}, macro sensitivity {_fmt(test['sensitivity'])}, "
                 f"macro F1 {_fmt(test['f1'])} and ROC AUC {_fmt(test['roc_auc'])}, "
                 f"taking {best['predict_seconds_per_image'] * 1000:.3f} ms per image to predict.")
    top_test = max(summaries, key=lambda s: s["test_metrics"]["f1"])
    if top_test is not best:
        lines.append(f"{CLASSIFIERS[top_test['classifier']]['label']} has a higher test macro F1 "
                     f"({_fmt(top_test['test_metrics']['f1'])}), but the choice still follows "
                     "cross-validation: choosing by test score would make the test result optimistic.")
    return " ".join(lines)


def write_summary_markdown(summary, path):
    """Human-readable report of the run, generated from the actual results."""
    s = summary
    out = ["# Task 7 results (generated by training_and_optimisation.py)", "",
           f"Run: {s['created']} | data: `{s['data_file']}` | seed {s['seed']} | "
           f"{'QUICK grids' if s['quick'] else 'full grids'}",
           f"Environment: Python {s['versions']['python']}, NumPy {s['versions']['numpy']}, "
           f"pandas {s['versions']['pandas']}, scikit-learn {s['versions']['scikit-learn']}", "",
           "## Data and split", "",
           f"- {s['n_samples']} images, {s['n_features']} features, {s['n_classes']} letters.",
           f"- Stratified split: {s['n_train']} training / {s['n_test']} test "
           f"(test size {s['test_size']}).",
           f"- Tuning: {s['n_folds']}-fold stratified cross-validation on the training set only, "
           "the same folds for every classifier; selection metric: mean macro F1.", "",
           "## Cross-validation: default vs best configuration", "",
           "| Classifier | Default CV macro F1 | Best CV macro F1 | Best CV accuracy | Best configuration | Configurations tried |",
           "|---|---|---|---|---|---|"]
    for c in s["classifiers"]:
        out.append(f"| {CLASSIFIERS[c['classifier']]['label']} "
                   f"| {_fmt(c['default_cv']['cv_f1_mean'])} ± {_fmt(c['default_cv']['cv_f1_std'])} "
                   f"| {_fmt(c['best_cv']['cv_f1_mean'])} ± {_fmt(c['best_cv']['cv_f1_std'])} "
                   f"| {_fmt(c['best_cv']['cv_accuracy_mean'])} "
                   f"| {_params_text(c['best_params'])} | {c['n_configurations']} |")
    out += ["", "## Retrained on the whole training set, then tested", "",
            "| Classifier | Train accuracy | Train macro F1 | Test accuracy | Test macro precision "
            "| Test macro sensitivity | Test macro F1 | Test ROC AUC | ms per image |",
            "|---|---|---|---|---|---|---|---|---|"]
    for c in s["classifiers"]:
        tr, te = c["train_metrics"], c["test_metrics"]
        out.append(f"| {CLASSIFIERS[c['classifier']]['label']} | {_fmt(tr['accuracy'])} | {_fmt(tr['f1'])} "
                   f"| {_fmt(te['accuracy'])} | {_fmt(te['precision'])} | {_fmt(te['sensitivity'])} "
                   f"| {_fmt(te['f1'])} | {_fmt(te['roc_auc'])} | {c['predict_seconds_per_image'] * 1000:.3f} |")
    if s.get("unseen_signer"):
        out += ["", "## Extra check: a signer not seen in training (leave-one-signer-out)", "",
                "| Classifier | " + " | ".join(f"Student {g}" for g in s["signers"]) + " | Mean accuracy |",
                "|---|" + "---|" * (len(s["signers"]) + 1)]
        for c in s["classifiers"]:
            rows = [r for r in s["unseen_signer"] if r["classifier"] == c["classifier"]]
            accs = [r["accuracy"] for r in rows]
            out.append(f"| {CLASSIFIERS[c['classifier']]['label']} | "
                       + " | ".join(_fmt(a) for a in accs) + f" | {_fmt(float(np.mean(accs)))} |")
    out += ["", "## Best classifier", "", s["justification"], "",
            f"Saved as `{s['best_model_file']}` for Task 8.", ""]
    Path(path).write_text("\n".join(out), encoding="utf-8")
    return path


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


# ----------------------------------------------------------------------------
# Whole pipeline
# ----------------------------------------------------------------------------

def run_pipeline(data_path=DATA_PATH, results_dir=RESULTS_DIR, models_dir=MODELS_DIR,
                 classifiers=None, quick=False, seed=RANDOM_STATE, test_size=TEST_SIZE,
                 signer_check=True):
    """Run Task 7 end to end and return the summary dictionary."""
    classifiers = list(CLASSIFIERS) if classifiers is None else list(classifiers)
    unknown = [c for c in classifiers if c not in CLASSIFIERS]
    if unknown or not classifiers:
        raise ValueError(f"Unknown or empty classifier list {unknown or classifiers}; "
                         f"choose from {list(CLASSIFIERS)}")
    results_dir, models_dir = Path(results_dir), Path(models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    # ---- 1-2: data and split ----
    X, y, feature_columns, meta = load_dataset(data_path)
    train_idx, test_idx = split_indices(y, test_size, seed)
    X_train, y_train, X_test, y_test = X[train_idx], y[train_idx], X[test_idx], y[test_idx]
    folds = make_folds(y_train, N_FOLDS, seed)
    print(f"Loaded {len(y)} images x {len(feature_columns)} features from {_relative(data_path)}")
    print(f"Stratified split: {len(train_idx)} training / {len(test_idx)} test; "
          f"{N_FOLDS}-fold CV on the training set")

    manifest = meta.copy()
    manifest["split"] = "train"
    manifest.loc[test_idx, "split"] = "test"
    manifest.to_csv(results_dir / "train_test_split.csv", index=False)
    plot_class_distribution(y_train, y_test, results_dir / "class_distribution_split.png")

    # ---- 3-6: tune, retrain, save, test ----
    summaries = []
    for name in classifiers:
        label = CLASSIFIERS[name]["label"]
        print(f"\n== {label} ==")
        results, best = tune_classifier(name, X_train, y_train, folds, seed, quick)
        _results_frame(results).to_csv(results_dir / f"cv_results_{name}.csv", index=False)
        plot_tuning(name, results, results_dir / f"tuning_{name}.png")

        trained = train_and_test(name, best["params"], X_train, y_train, X_test, y_test, seed)
        default_cv = next(r for r in results if r["configuration"] == "default")
        best_cv = {k: v for k, v in best.items() if k.startswith("cv_")}
        summary = {"classifier": name, "best_params": best["params"],
                   "default_params": dict(CLASSIFIERS[name]["default"]),
                   "default_cv": {k: v for k, v in default_cv.items() if k.startswith("cv_")},
                   "best_cv": best_cv, "n_configurations": len(results),
                   **{k: v for k, v in trained.items() if k != "model"}}
        summaries.append(summary)

        model_path = models_dir / f"{name}.pkl"
        save_model(model_path, trained["model"], name, best["params"], feature_columns,
                   extra={"cv": best_cv, "train_metrics": trained["train_metrics"],
                          "test_metrics": trained["test_metrics"], "seed": seed})
        per_class = trained["per_class"]
        pd.DataFrame({"letter": [LETTERS[c] for c in per_class["labels"]],
                      "precision": per_class["precision"], "sensitivity": per_class["recall"],
                      "f1": per_class["f1"]}).to_csv(results_dir / f"per_class_test_{name}.csv", index=False)
        plot_confusion_matrix(trained["confusion_matrix"], trained["classes"],
                              f"{label}: test-set confusion matrix "
                              f"(accuracy {trained['test_metrics']['accuracy']:.3f})",
                              results_dir / f"confusion_matrix_{name}.png")
        print(f"  best: {_params_text(best['params'])}")
        print(f"  CV macro F1 default {default_cv['cv_f1_mean']:.4f} -> best {best['cv_f1_mean']:.4f}; "
              f"train acc {trained['train_metrics']['accuracy']:.4f}; "
              f"test acc {trained['test_metrics']['accuracy']:.4f}, "
              f"test macro F1 {trained['test_metrics']['f1']:.4f}; saved {_relative(model_path)}")

    # ---- 7: best overall (chosen by cross-validation, not by the test set) ----
    best = choose_best_classifier(summaries)
    best_path = models_dir / BEST_MODEL_FILE
    with open(models_dir / f"{best['classifier']}.pkl", "rb") as handle:
        best_bundle = pickle.load(handle)
    best_bundle["selected_as_best"] = True
    with open(best_path, "wb") as handle:
        pickle.dump(best_bundle, handle)

    # ---- 8: comparison figures, extra signer check, tables and summary ----
    plot_default_vs_best(summaries, results_dir / "cv_default_vs_best.png")
    plot_train_vs_test(summaries, results_dir / "train_vs_test.png")
    plot_test_comparison(summaries, results_dir / "test_metrics_comparison.png")

    signer_rows, signers = [], []
    if signer_check and "student_id" in meta.columns:
        groups = meta["student_id"].astype(str).to_numpy()
        signers = sorted(set(groups))
        if len(signers) > 1:
            print("\nExtra check: leave-one-signer-out with the tuned settings")
            signer_rows = unseen_signer_evaluation(X, y, groups, {s["classifier"]: s["best_params"]
                                                                  for s in summaries}, seed)
            pd.DataFrame(signer_rows).to_csv(results_dir / "unseen_signer.csv", index=False)
            plot_unseen_signer(summaries, signer_rows, results_dir / "unseen_signer.png")

    comparison = pd.DataFrame([{
        "classifier": s["classifier"], "label": CLASSIFIERS[s["classifier"]]["label"],
        "default_params": json.dumps(s["default_params"]), "best_params": json.dumps(s["best_params"]),
        **{f"default_{k}": v for k, v in s["default_cv"].items()},
        **{f"best_{k}": v for k, v in s["best_cv"].items()},
        **{f"train_{k}": v for k, v in s["train_metrics"].items()},
        **{f"test_{k}": v for k, v in s["test_metrics"].items()},
        "fit_seconds": s["fit_seconds"], "predict_ms_per_image": s["predict_seconds_per_image"] * 1000,
        "selected_as_best": s is best} for s in summaries])
    comparison.to_csv(results_dir / "model_comparison.csv", index=False)

    summary = {"created": datetime.now().isoformat(timespec="seconds"),
               "data_file": _relative(data_path), "seed": seed, "quick": quick,
               "test_size": test_size, "n_folds": N_FOLDS,
               "n_samples": int(len(y)), "n_features": len(feature_columns),
               "n_classes": int(len(np.unique(y))),
               "n_train": int(len(train_idx)), "n_test": int(len(test_idx)),
               "feature_columns": feature_columns, "versions": _versions(),
               "classifiers": summaries, "best_classifier": best["classifier"],
               "best_model_file": _relative(best_path),
               "signers": signers, "unseen_signer": signer_rows,
               "runtime_seconds": time.perf_counter() - started}
    summary["justification"] = justification_text(summaries, best)
    with open(results_dir / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=_json_default)
    write_summary_markdown(summary, results_dir / "summary.md")

    print("\n=== Comparison (selection by CV macro F1; test set used once) ===")
    print(comparison[["label", "best_cv_f1_mean", "train_accuracy", "test_accuracy", "test_f1",
                      "test_roc_auc", "predict_ms_per_image"]].round(4).to_string(index=False))
    print("\n" + summary["justification"].replace("**", ""))
    print(f"\nResults: {_relative(results_dir)}   Models: {_relative(models_dir)}   "
          f"({summary['runtime_seconds']:.0f} s)")
    return summary


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Task 7: train, tune (5-fold CV), evaluate and save the ASL classifiers.")
    parser.add_argument("--data", default=str(DATA_PATH),
                        help="Task 6 clean CSV (default: data/landmarks/asl_landmarks_clean.csv)")
    parser.add_argument("--output", default=str(RESULTS_DIR),
                        help="folder for tables and figures (default: data/training_results/task7_100541060)")
    parser.add_argument("--models", default=str(MODELS_DIR), help="folder for saved models (default: models/task7_100541060)")
    parser.add_argument("--classifiers", nargs="+", choices=list(CLASSIFIERS), default=list(CLASSIFIERS),
                        help="which classifiers to run (default: all)")
    parser.add_argument("--quick", action="store_true", help="use small grids (fast check, not for reporting)")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE, help="random seed (default 42)")
    parser.add_argument("--test-size", type=float, default=TEST_SIZE, help="test fraction (default 0.2)")
    parser.add_argument("--skip-signer-check", action="store_true",
                        help="skip the leave-one-signer-out check")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    return run_pipeline(args.data, args.output, args.models, args.classifiers, args.quick,
                        args.seed, args.test_size, not args.skip_signer_check)


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
