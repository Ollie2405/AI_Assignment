#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   01/12/2026

Task 7: k-nearest neighbours (kNN) classifier implemented from scratch using
ONLY the Python standard library (no NumPy, pandas or scikit-learn), as the
brief requires. The same file also holds the performance metrics (accuracy,
macro precision, macro sensitivity, macro F1 and one-vs-rest ROC AUC) that
training_and_optimisation.py uses for EVERY classifier, so the kNN and the
scikit-learn classifiers are measured in exactly the same way.

Design (brief, Task 7):
  * KNNClassifier has the same interface as a scikit-learn classifier:
    fit(X, y), predict(X), predict_proba(X), get_params(), set_params().
    X can be a list of lists, a tuple of tuples, a NumPy array or a pandas
    DataFrame, so the SAME training and test data is passed to all classifiers.
  * Hyperparameters: n_neighbors (k), weights ("uniform" or "distance") and
    metric ("euclidean" or "manhattan").
"""

import heapq
import math
import operator
from numbers import Integral, Real

VALID_WEIGHTS = ("uniform", "distance")
VALID_METRICS = ("euclidean", "manhattan")

# Names of the metrics returned by classification_metrics(), in report order
METRIC_NAMES = ("accuracy", "precision", "sensitivity", "f1", "roc_auc")


# ----------------------------------------------------------------------------
# Input helpers (shared by the classifier and the metric functions)
# ----------------------------------------------------------------------------

def _to_list(values, name):
    """Return values as a plain Python list.

    NumPy arrays and pandas objects are converted with their own tolist() /
    to_numpy() methods (duck typing, so this file never imports NumPy).
    """
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence, not a string")
    if hasattr(values, "to_numpy"):                 # pandas DataFrame / Series
        values = values.to_numpy()
    if hasattr(values, "tolist"):                   # NumPy array
        values = values.tolist()
    try:
        return list(values)
    except TypeError:
        raise TypeError(f"{name} must be a sequence") from None


def _to_rows(X, name="X"):
    """Validate a 2-D feature matrix and return it as a list of float tuples.

    Raises ValueError for empty input, ragged rows or non-finite values and
    TypeError for values that are not real numbers.
    """
    rows = _to_list(X, name)
    if not rows:
        raise ValueError(f"{name} is empty: at least one sample is needed")

    clean_rows = []
    n_features = None
    for r, row in enumerate(rows):
        if isinstance(row, (str, bytes)) or not hasattr(row, "__iter__"):
            raise ValueError(
                f"{name} must be 2-D (one row per sample); row {r} is a single "
                f"value. For one sample, pass [features]."
            )
        values = []
        for value in row:
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(
                    f"{name} row {r} contains {value!r}; features must be numbers"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} row {r} contains a non-finite value ({value})")
            values.append(value)
        if not values:
            raise ValueError(f"{name} row {r} has no features")
        if n_features is None:
            n_features = len(values)
        elif len(values) != n_features:
            raise ValueError(
                f"{name} rows have different lengths ({n_features} and {len(values)})"
            )
        clean_rows.append(tuple(values))
    return clean_rows


def _to_labels(y, name="y"):
    """Validate a 1-D list of class labels (any hashable, sortable values)."""
    labels = _to_list(y, name)
    if not labels:
        raise ValueError(f"{name} is empty")
    for label in labels:
        try:
            hash(label)
        except TypeError:
            raise TypeError(f"{name} contains an unhashable label: {label!r}") from None
    return labels


# ----------------------------------------------------------------------------
# kNN classifier
# ----------------------------------------------------------------------------

def _manhattan(a, b):
    """Manhattan (city-block) distance: sum of absolute coordinate differences."""
    return sum(map(abs, map(operator.sub, a, b)))


class KNNClassifier:
    """k-nearest neighbours classifier using only the Python standard library.

    Parameters
    ----------
    n_neighbors : int, default 5
        Number of nearest training samples that vote (k >= 1).
    weights : "uniform" or "distance", default "uniform"
        "uniform": every neighbour has one vote.
        "distance": a neighbour's vote is 1 / distance, so closer neighbours
        count more. If a query is at distance 0 from some training samples,
        only those samples vote (same rule as scikit-learn).
    metric : "euclidean" or "manhattan", default "euclidean"
        Distance used to find the neighbours.

    The defaults (5, "uniform", "euclidean") are the same as scikit-learn's
    KNeighborsClassifier and are used as the Task 7 baseline.
    """

    def __init__(self, n_neighbors=5, weights="uniform", metric="euclidean"):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.metric = metric
        self._validate_params()

        # Set by fit()
        self._X = None
        self._y = None
        self._class_index = None
        self.classes_ = None
        self.n_features_in_ = None

    def __repr__(self):
        return (f"KNNClassifier(n_neighbors={self.n_neighbors}, "
                f"weights={self.weights!r}, metric={self.metric!r})")

    # ---- hyperparameters --------------------------------------------------

    def _validate_params(self):
        """Check the hyperparameters and raise ValueError if any is invalid."""
        k = self.n_neighbors
        if isinstance(k, bool) or not isinstance(k, Integral) or k < 1:
            raise ValueError(f"n_neighbors must be a positive integer, got {k!r}")
        self.n_neighbors = int(k)
        if self.weights not in VALID_WEIGHTS:
            raise ValueError(f"weights must be one of {VALID_WEIGHTS}, got {self.weights!r}")
        if self.metric not in VALID_METRICS:
            raise ValueError(f"metric must be one of {VALID_METRICS}, got {self.metric!r}")

    def get_params(self, deep=True):
        """Return the hyperparameters as a dictionary (scikit-learn style)."""
        return {"n_neighbors": self.n_neighbors,
                "weights": self.weights,
                "metric": self.metric}

    def set_params(self, **params):
        """Change hyperparameters, e.g. set_params(n_neighbors=7). Returns self."""
        valid = self.get_params()
        for key in params:
            if key not in valid:
                raise ValueError(f"Unknown hyperparameter {key!r}; valid: {sorted(valid)}")
        old = self.get_params()
        for key, value in params.items():
            setattr(self, key, value)
        try:
            self._validate_params()
        except ValueError:
            for key, value in old.items():          # leave the object unchanged
                setattr(self, key, value)
            raise
        return self

    # ---- training ---------------------------------------------------------

    def fit(self, X, y):
        """Store the training data (kNN is a 'lazy' learner). Returns self."""
        self._validate_params()
        rows = _to_rows(X, "X")
        labels = _to_labels(y, "y")
        if len(rows) != len(labels):
            raise ValueError(f"X has {len(rows)} samples but y has {len(labels)} labels")
        if self.n_neighbors > len(rows):
            raise ValueError(
                f"n_neighbors={self.n_neighbors} is larger than the number of "
                f"training samples ({len(rows)})"
            )
        try:
            classes = sorted(set(labels))
        except TypeError:
            raise TypeError("y labels must all be of comparable types") from None

        self._X = rows
        self._y = labels
        self.classes_ = classes
        self._class_index = {label: i for i, label in enumerate(classes)}
        self.n_features_in_ = len(rows[0])
        return self

    def _check_fitted(self):
        if self._X is None:
            raise RuntimeError("KNNClassifier is not fitted yet: call fit(X, y) first")

    # ---- prediction -------------------------------------------------------

    def kneighbors(self, X):
        """For each query row, return its k nearest training samples.

        Returns a list (one entry per query) of k (distance, training_index)
        pairs sorted from nearest to furthest. Equal distances are broken by
        the lower training index, so results are deterministic.
        """
        self._check_fitted()
        queries = _to_rows(X, "X")
        if len(queries[0]) != self.n_features_in_:
            raise ValueError(
                f"X has {len(queries[0])} features, but the classifier was "
                f"trained with {self.n_features_in_}"
            )
        distance = math.dist if self.metric == "euclidean" else _manhattan
        train = self._X
        k = self.n_neighbors
        return [heapq.nsmallest(k, ((distance(query, row), i) for i, row in enumerate(train)))
                for query in queries]

    def _votes_to_probabilities(self, neighbours):
        """Turn one query's neighbour list into class probabilities."""
        votes = [0.0] * len(self.classes_)
        if self.weights == "distance":
            exact = [i for d, i in neighbours if d == 0.0]
            if exact:                                   # identical training sample(s)
                for i in exact:
                    votes[self._class_index[self._y[i]]] += 1.0
            else:
                for d, i in neighbours:
                    votes[self._class_index[self._y[i]]] += 1.0 / d
        else:
            for _, i in neighbours:
                votes[self._class_index[self._y[i]]] += 1.0
        total = sum(votes)
        return [v / total for v in votes]

    def predict_proba(self, X):
        """Class probabilities, one row per query; columns follow classes_."""
        return [self._votes_to_probabilities(n) for n in self.kneighbors(X)]

    def predict_with_proba(self, X):
        """Return (predictions, probabilities) while finding neighbours once.

        Equivalent to (predict(X), predict_proba(X)) but twice as fast, which
        matters for a pure-Python kNN inside 5-fold cross-validation.
        """
        probabilities = self.predict_proba(X)
        predictions = [self.classes_[_argmax(p)] for p in probabilities]
        return predictions, probabilities

    def predict(self, X):
        """Predicted class for each query row (ties -> the smallest class)."""
        return self.predict_with_proba(X)[0]

    # ---- evaluation -------------------------------------------------------

    def score(self, X, y):
        """Accuracy on (X, y), like scikit-learn's score()."""
        return accuracy_score(y, self.predict(X))

    def evaluate(self, X, y):
        """Return the same metric dictionary that Task 7 reports for every
        classifier (see classification_metrics)."""
        predictions, probabilities = self.predict_with_proba(X)
        return classification_metrics(y, predictions, probabilities, self.classes_)


def _argmax(values):
    """Index of the largest value (first one wins on ties)."""
    best = 0
    for i in range(1, len(values)):
        if values[i] > values[best]:
            best = i
    return best


# ----------------------------------------------------------------------------
# Performance metrics (standard library only, used for ALL classifiers)
# ----------------------------------------------------------------------------

def _check_pair(y_true, y_pred):
    y_true = _to_labels(y_true, "y_true")
    y_pred = _to_labels(y_pred, "y_pred")
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}")
    return y_true, y_pred


def accuracy_score(y_true, y_pred):
    """Fraction of predictions that are correct."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true)


def confusion_matrix(y_true, y_pred, labels=None):
    """Confusion matrix as a list of lists: rows = true class, columns =
    predicted class (scikit-learn convention), in the order of labels."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else _to_labels(labels, "labels")
    index = {label: i for i, label in enumerate(labels)}
    if len(index) != len(labels):
        raise ValueError("labels contains duplicates")
    matrix = [[0] * len(labels) for _ in labels]
    for t, p in zip(y_true, y_pred):
        if t not in index or p not in index:
            raise ValueError(f"label {t if t not in index else p!r} is not in labels")
        matrix[index[t]][index[p]] += 1
    return matrix


def precision_recall_f1(y_true, y_pred, labels=None):
    """Per-class and macro-averaged precision, recall (sensitivity) and F1.

    Macro average = plain mean over the classes, so every letter counts the
    same. A class with no predictions (or no true samples) scores 0 for the
    undefined value, like scikit-learn with zero_division=0.
    """
    y_true, y_pred = _check_pair(y_true, y_pred)
    labels = sorted(set(y_true) | set(y_pred)) if labels is None else _to_labels(labels, "labels")
    matrix = confusion_matrix(y_true, y_pred, labels)
    precision, recall, f1 = [], [], []
    for i in range(len(labels)):
        tp = matrix[i][i]
        predicted = sum(row[i] for row in matrix)       # column total
        actual = sum(matrix[i])                         # row total
        fp, fn = predicted - tp, actual - tp
        precision.append(tp / predicted if predicted else 0.0)
        recall.append(tp / actual if actual else 0.0)
        f1.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    n = len(labels)
    return {"labels": labels,
            "precision": precision, "recall": recall, "f1": f1,
            "precision_macro": sum(precision) / n,
            "recall_macro": sum(recall) / n,
            "f1_macro": sum(f1) / n}


def _binary_auc(positive_scores, negative_scores):
    """Area under the ROC curve for one class (Mann-Whitney U statistic).

    = probability that a random positive sample gets a higher score than a
    random negative one (ties count one half). Uses average ranks for ties.
    """
    scores = [(s, 1) for s in positive_scores] + [(s, 0) for s in negative_scores]
    scores.sort(key=lambda pair: pair[0])
    rank_sum_positive = 0.0
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and scores[j + 1][0] == scores[i][0]:
            j += 1
        average_rank = (i + j) / 2 + 1                  # ranks start at 1
        rank_sum_positive += average_rank * sum(flag for _, flag in scores[i:j + 1])
        i = j + 1
    n_pos, n_neg = len(positive_scores), len(negative_scores)
    return (rank_sum_positive - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def roc_auc_ovr(y_true, y_score, classes):
    """Macro-averaged one-vs-rest ROC AUC.

    y_score: one row per sample with one score (e.g. probability) per class,
    columns in the order of classes. Each class is treated as 'positive'
    against all other classes; the per-class AUCs are averaged. Classes with
    no positive or no negative samples in y_true are skipped. Returns None if
    no class can be scored.
    """
    y_true = _to_labels(y_true, "y_true")
    classes = _to_labels(classes, "classes")
    scores = _to_rows(y_score, "y_score")
    if len(scores) != len(y_true):
        raise ValueError(f"y_score has {len(scores)} rows but y_true has {len(y_true)}")
    if len(scores[0]) != len(classes):
        raise ValueError(f"y_score has {len(scores[0])} columns but there are "
                         f"{len(classes)} classes")
    aucs = []
    for j, label in enumerate(classes):
        positive = [row[j] for t, row in zip(y_true, scores) if t == label]
        negative = [row[j] for t, row in zip(y_true, scores) if t != label]
        if positive and negative:
            aucs.append(_binary_auc(positive, negative))
    return sum(aucs) / len(aucs) if aucs else None


def classification_metrics(y_true, y_pred, y_score, classes):
    """The Task 7 metric set, computed the same way for every classifier.

    Returns a dict with keys METRIC_NAMES:
      accuracy    - fraction of correct predictions
      precision   - macro-averaged precision
      sensitivity - macro-averaged recall (true-positive rate)
      f1          - macro-averaged F1 (main selection metric)
      roc_auc     - macro one-vs-rest ROC AUC from y_score (None if undefined)
    """
    classes = _to_labels(classes, "classes")
    prf = precision_recall_f1(y_true, y_pred, labels=classes)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision": prf["precision_macro"],
            "sensitivity": prf["recall_macro"],
            "f1": prf["f1_macro"],
            "roc_auc": roc_auc_ovr(y_true, y_score, classes)}


# ----------------------------------------------------------------------------
# Tester (runs only when this file is executed directly)
# ----------------------------------------------------------------------------

def tester():
    """Demonstrate and check KNNClassifier on a small hand-made data set."""
    # Two clusters: class "A" near (0, 0) and class "B" near (5, 5)
    X_train = [[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]]
    y_train = ["A", "A", "A", "B", "B", "B"]
    X_test = [[0.5, 0.5], [5.5, 5.5], [2, 2], [4, 4]]
    y_test = ["A", "B", "A", "B"]

    for params in ({}, {"n_neighbors": 3, "weights": "distance"},
                   {"n_neighbors": 1, "metric": "manhattan"}):
        knn = KNNClassifier(**params).fit(X_train, y_train)
        predictions = knn.predict(X_test)
        print(f"{knn}: predictions {predictions}")
        assert predictions == y_test, "unexpected prediction on the toy data"

    knn = KNNClassifier(n_neighbors=3).fit(X_train, y_train)
    print("Probabilities for [2, 2]:", dict(zip(knn.classes_, knn.predict_proba([[2, 2]])[0])))
    print("Metrics on the toy test set:", knn.evaluate(X_test, y_test))
    print("Same model, training accuracy:", knn.score(X_train, y_train))

    # Invalid inputs are rejected with a clear message
    for description, action in (
            ("k = 0", lambda: KNNClassifier(n_neighbors=0)),
            ("unknown metric", lambda: KNNClassifier(metric="cosine")),
            ("predict before fit", lambda: KNNClassifier().predict([[0, 0]])),
            ("k larger than training set", lambda: KNNClassifier(7).fit(X_train, y_train)),
            ("wrong number of features", lambda: knn.predict([[1, 2, 3]])),
            ("missing value", lambda: knn.predict([[float("nan"), 1]]))):
        try:
            action()
        except (ValueError, TypeError, RuntimeError) as error:
            print(f"Rejected {description}: {type(error).__name__}: {error}")
        else:
            raise AssertionError(f"{description} was not rejected")
    print("knn.py tester passed.")


if __name__ == "__main__":
    tester()
