#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   01/12/2026

Tests for Task 7: knn.py (k-NN from scratch + shared metrics) and
training_and_optimisation.py (tuning, evaluation, saving, loading).
Uses unittest from the Python standard library.

Run from the project folder:
    python -m unittest test_task7 -v

Tests that need the Task 6 files (data/landmarks/asl_landmarks_clean.csv,
supervised_learning_model/feature_engineering.py) or scikit-learn are
skipped, with the reason shown, when those are not available.
"""

import ast
import contextlib
import importlib.util
import io
import math
import pickle
import random
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent          # task7_100541060/: knn.py, training_and_optimisation.py
BASE = HERE.parent                                # the project folder: data/, a1_state.py, supervised_learning_model/
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))                 # first, so "knn" is this folder's knn.py
if str(BASE) not in sys.path:
    sys.path.append(str(BASE))

import knn                                                     # noqa: E402
from knn import (KNNClassifier, accuracy_score, classification_metrics,  # noqa: E402
                 confusion_matrix, precision_recall_f1, roc_auc_ovr)

HAS_ML = all(importlib.util.find_spec(m) is not None
             for m in ("numpy", "pandas", "sklearn", "matplotlib"))
if HAS_ML:
    import numpy as np
    import pandas as pd
    import training_and_optimisation as tao

CLEAN_CSV = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
RAW_CSV = BASE / "data" / "landmarks" / "asl_landmarks.csv"
TASK6_MODULE = BASE / "supervised_learning_model" / "feature_engineering.py"
NEEDS_ML = unittest.skipUnless(HAS_ML, "needs numpy, pandas, scikit-learn and matplotlib")
NEEDS_DATA = unittest.skipUnless(CLEAN_CSV.is_file(), "Task 6 file asl_landmarks_clean.csv not present")


def _quiet(function, *args, **kwargs):
    """Call function with its printed output hidden."""
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


# Two well separated clusters used by several tests
TOY_X = [[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]]
TOY_Y = ["A", "A", "A", "B", "B", "B"]


# ============================================================================
# knn.py: brief restriction
# ============================================================================

class TestKnnUsesStandardLibraryOnly(unittest.TestCase):

    def test_knn_imports_only_standard_library_modules(self):
        tree = ast.parse((HERE / "knn.py").read_text(encoding="utf-8"))
        imported = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.add(node.module.split(".")[0])
        not_stdlib = sorted(m for m in imported if m not in sys.stdlib_module_names)
        self.assertEqual(not_stdlib, [], f"knn.py imports non-standard modules: {not_stdlib}")


# ============================================================================
# knn.py: KNNClassifier
# ============================================================================

class TestKNNClassifier(unittest.TestCase):

    # ---- normal operation ----

    def test_defaults_match_scikit_learn_defaults(self):
        self.assertEqual(KNNClassifier().get_params(),
                         {"n_neighbors": 5, "weights": "uniform", "metric": "euclidean"})

    def test_predicts_clear_clusters(self):
        for params in ({"n_neighbors": 3}, {"n_neighbors": 3, "weights": "distance"},
                       {"n_neighbors": 1, "metric": "manhattan"}):
            model = KNNClassifier(**params).fit(TOY_X, TOY_Y)
            self.assertEqual(model.predict([[0.4, 0.4], [5.4, 5.6]]), ["A", "B"], params)

    def test_classes_and_feature_count_are_recorded(self):
        model = KNNClassifier(3).fit(TOY_X, TOY_Y)
        self.assertEqual(model.classes_, ["A", "B"])
        self.assertEqual(model.n_features_in_, 2)

    def test_probabilities_sum_to_one_and_follow_classes(self):
        model = KNNClassifier(3).fit(TOY_X, TOY_Y)
        for row in model.predict_proba([[0, 0], [3, 3], [6, 6]]):
            self.assertEqual(len(row), 2)
            self.assertAlmostEqual(sum(row), 1.0)
        self.assertEqual(model.predict_proba([[0, 0]])[0], [1.0, 0.0])

    def test_predict_with_proba_matches_separate_calls(self):
        model = KNNClassifier(3, weights="distance").fit(TOY_X, TOY_Y)
        queries = [[1, 1], [4, 4], [2.5, 2.5]]
        predictions, probabilities = model.predict_with_proba(queries)
        self.assertEqual(predictions, model.predict(queries))
        self.assertEqual(probabilities, model.predict_proba(queries))

    def test_distance_weighting_changes_the_vote(self):
        X = [[1.0], [3.0], [3.1]]
        y = ["B", "A", "A"]
        self.assertEqual(KNNClassifier(3).fit(X, y).predict([[0.0]]), ["A"])          # 2 votes v 1
        self.assertEqual(KNNClassifier(3, weights="distance").fit(X, y).predict([[0.0]]), ["B"])

    def test_exact_match_gets_all_the_weight(self):
        model = KNNClassifier(3, weights="distance").fit([[0.0], [0.1], [0.2]], ["B", "A", "A"])
        self.assertEqual(model.predict_proba([[0.0]])[0], [0.0, 1.0])                # classes A, B

    def test_manhattan_and_euclidean_can_disagree(self):
        X, y = [[3, 3], [5, 0]], ["A", "B"]
        self.assertEqual(KNNClassifier(1, metric="euclidean").fit(X, y).predict([[0, 0]]), ["A"])
        self.assertEqual(KNNClassifier(1, metric="manhattan").fit(X, y).predict([[0, 0]]), ["B"])

    def test_vote_tie_goes_to_smallest_label(self):
        for X, y in (([[1, 0], [-1, 0]], ["A", "B"]), ([[-1, 0], [1, 0]], ["B", "A"])):
            self.assertEqual(KNNClassifier(2).fit(X, y).predict([[0, 0]]), ["A"])

    def test_integer_labels(self):
        model = KNNClassifier(1).fit(TOY_X, [0, 0, 0, 25, 25, 25])
        self.assertEqual(model.predict([[6, 6]]), [25])

    def test_score_and_evaluate(self):
        model = KNNClassifier(3).fit(TOY_X, TOY_Y)
        self.assertEqual(model.score(TOY_X, TOY_Y), 1.0)
        metrics = model.evaluate(TOY_X, TOY_Y)
        self.assertEqual(set(metrics), set(knn.METRIC_NAMES))
        self.assertTrue(all(value == 1.0 for value in metrics.values()))

    def test_pickle_round_trip_keeps_predictions(self):
        model = KNNClassifier(3, weights="distance", metric="manhattan").fit(TOY_X, TOY_Y)
        copy = pickle.loads(pickle.dumps(model))
        queries = [[1, 2], [4, 4], [2.5, 2.5]]
        self.assertEqual(copy.predict_proba(queries), model.predict_proba(queries))

    @NEEDS_ML
    def test_same_results_for_lists_tuples_and_numpy(self):
        queries = [[1, 2], [4, 4], [2.5, 2.6]]
        expected = KNNClassifier(3).fit(TOY_X, TOY_Y).predict_proba(queries)
        as_tuples = KNNClassifier(3).fit(tuple(map(tuple, TOY_X)), tuple(TOY_Y))
        as_numpy = KNNClassifier(3).fit(np.array(TOY_X), np.array(TOY_Y))
        self.assertEqual(as_tuples.predict_proba(tuple(map(tuple, queries))), expected)
        self.assertEqual(as_numpy.predict_proba(np.array(queries)), expected)
        self.assertEqual(as_numpy.predict(pd.DataFrame(queries)), as_tuples.predict(queries))

    # ---- boundary conditions ----

    def test_k_equal_to_one_memorises_the_training_data(self):
        model = KNNClassifier(1).fit(TOY_X, TOY_Y)
        self.assertEqual(model.predict(TOY_X), TOY_Y)

    def test_k_equal_to_training_size_predicts_majority(self):
        X, y = [[0], [1], [2], [10], [11]], ["A", "A", "A", "B", "B"]
        model = KNNClassifier(5).fit(X, y)
        self.assertEqual(model.predict([[10.5]]), ["A"])
        self.assertEqual([round(p, 6) for p in model.predict_proba([[10.5]])[0]], [0.6, 0.4])

    def test_single_class_training_data(self):
        model = KNNClassifier(1).fit([[0], [1]], ["Q", "Q"])
        self.assertEqual(model.predict([[5]]), ["Q"])
        self.assertEqual(model.predict_proba([[5]]), [[1.0]])

    def test_single_training_sample(self):
        self.assertEqual(KNNClassifier(1).fit([[2, 2]], ["Z"]).predict([[0, 0]]), ["Z"])

    # ---- invalid inputs and error handling ----

    def test_invalid_hyperparameters_are_rejected(self):
        for k in (0, -1, 2.5, "3", True, None):
            with self.assertRaises(ValueError, msg=f"n_neighbors={k!r}"):
                KNNClassifier(n_neighbors=k)
        with self.assertRaises(ValueError):
            KNNClassifier(weights="inverse")
        with self.assertRaises(ValueError):
            KNNClassifier(metric="cosine")

    def test_set_params(self):
        model = KNNClassifier()
        self.assertIs(model.set_params(n_neighbors=3, metric="manhattan"), model)
        self.assertEqual(model.get_params()["n_neighbors"], 3)
        with self.assertRaises(ValueError):
            model.set_params(colour="red")
        with self.assertRaises(ValueError):
            model.set_params(n_neighbors=0, weights="distance")
        self.assertEqual(model.get_params(), {"n_neighbors": 3, "weights": "uniform", "metric": "manhattan"},
                         "a rejected set_params must leave the model unchanged")

    def test_predict_before_fit(self):
        with self.assertRaises(RuntimeError):
            KNNClassifier().predict([[0, 0]])

    def test_k_larger_than_training_set(self):
        with self.assertRaises(ValueError):
            KNNClassifier(7).fit(TOY_X, TOY_Y)

    def test_invalid_training_data(self):
        bad_inputs = [
            ([], [], ValueError),                                  # empty
            (TOY_X, TOY_Y[:-1], ValueError),                       # length mismatch
            ([[0, 0], [1]], ["A", "B"], ValueError),               # ragged rows
            ([[0, float("nan")]], ["A"], ValueError),              # missing value
            ([[0, float("inf")]], ["A"], ValueError),              # infinite value
            ([[0, "1"]], ["A"], TypeError),                        # text feature
            ([[0, True]], ["A"], TypeError),                       # boolean feature
            ([1, 2, 3], ["A", "B", "C"], ValueError),              # 1-D X
            ([[]], ["A"], ValueError),                             # no features
            ("abc", ["A"], TypeError),                             # string X
            ([[0, 0]], [], ValueError),                            # empty y
            ([[0], [1]], [[1], [2]], TypeError),                   # unhashable labels
            ([[0], [1]], [1, "B"], TypeError),                     # mixed label types
        ]
        for X, y, error in bad_inputs:
            with self.assertRaises(error, msg=f"X={X!r}, y={y!r}"):
                KNNClassifier(1).fit(X, y)

    def test_invalid_query_data(self):
        model = KNNClassifier(3).fit(TOY_X, TOY_Y)
        with self.assertRaises(ValueError):
            model.predict([[1, 2, 3]])                             # wrong feature count
        with self.assertRaises(ValueError):
            model.predict([1, 2])                                  # one sample must be [[...]]
        with self.assertRaises(ValueError):
            model.predict([])
        with self.assertRaises(ValueError):
            model.predict([[float("nan"), 0]])


# ============================================================================
# knn.py: metrics shared by all classifiers
# ============================================================================

class TestMetrics(unittest.TestCase):
    Y_TRUE = ["A", "A", "B", "B", "C"]
    Y_PRED = ["A", "B", "B", "B", "A"]

    def test_perfect_predictions(self):
        metrics = classification_metrics(["A", "B", "C"], ["A", "B", "C"],
                                          [[1, 0, 0], [0, 1, 0], [0, 0, 1]], ["A", "B", "C"])
        self.assertEqual(metrics, {"accuracy": 1.0, "precision": 1.0, "sensitivity": 1.0,
                                   "f1": 1.0, "roc_auc": 1.0})

    def test_confusion_matrix_by_hand(self):
        self.assertEqual(confusion_matrix(self.Y_TRUE, self.Y_PRED, ["A", "B", "C"]),
                         [[1, 1, 0], [0, 2, 0], [1, 0, 0]])

    def test_macro_scores_by_hand(self):
        # precision A=1/2, B=2/3, C=0 (never predicted); recall A=1/2, B=1, C=0
        # F1 A=2/4, B=4/5, C=0
        scores = precision_recall_f1(self.Y_TRUE, self.Y_PRED, ["A", "B", "C"])
        self.assertAlmostEqual(scores["precision_macro"], (1 / 2 + 2 / 3 + 0) / 3)
        self.assertAlmostEqual(scores["recall_macro"], (1 / 2 + 1 + 0) / 3)
        self.assertAlmostEqual(scores["f1_macro"], (2 / 4 + 4 / 5 + 0) / 3)
        self.assertAlmostEqual(accuracy_score(self.Y_TRUE, self.Y_PRED), 3 / 5)

    def test_roc_auc_boundaries(self):
        classes = ["A", "B"]
        y = ["A", "A", "B", "B"]
        self.assertEqual(roc_auc_ovr(y, [[0.9, 0.1], [0.8, 0.2], [0.3, 0.7], [0.1, 0.9]], classes), 1.0)
        self.assertEqual(roc_auc_ovr(y, [[0.1, 0.9], [0.2, 0.8], [0.7, 0.3], [0.9, 0.1]], classes), 0.0)
        self.assertEqual(roc_auc_ovr(y, [[0.5, 0.5]] * 4, classes), 0.5)             # all tied

    def test_roc_auc_skips_classes_without_positives(self):
        auc = roc_auc_ovr(["A", "B"], [[0.9, 0.1, 0.0], [0.2, 0.8, 0.0]], ["A", "B", "C"])
        self.assertEqual(auc, 1.0)
        self.assertIsNone(roc_auc_ovr(["A", "A"], [[1.0], [1.0]], ["A"]))           # no negatives

    def test_invalid_metric_inputs(self):
        with self.assertRaises(ValueError):
            accuracy_score(["A"], ["A", "B"])
        with self.assertRaises(ValueError):
            accuracy_score([], [])
        with self.assertRaises(ValueError):
            confusion_matrix(["A"], ["D"], ["A", "B"])                              # unknown label
        with self.assertRaises(ValueError):
            confusion_matrix(["A"], ["A"], ["A", "A"])                              # duplicate labels
        with self.assertRaises(ValueError):
            roc_auc_ovr(["A", "B"], [[1.0], [0.0]], ["A", "B"])                     # columns != classes
        with self.assertRaises(ValueError):
            roc_auc_ovr(["A", "B"], [[1.0, 0.0]], ["A", "B"])                       # rows != labels

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "needs scikit-learn")
    def test_match_scikit_learn_metrics(self):
        from sklearn import metrics as sk
        rng = random.Random(7)
        classes = list(range(6))
        for _ in range(5):
            y_true = [rng.choice(classes) for _ in range(150)]
            y_pred = [rng.choice(classes) for _ in range(150)]
            raw = [[round(rng.random(), 1) + 1e-9 for _ in classes] for _ in y_true]       # ties
            scores = [[v / sum(row) for v in row] for row in raw]
            ours = classification_metrics(y_true, y_pred, scores, classes)
            self.assertAlmostEqual(ours["accuracy"], sk.accuracy_score(y_true, y_pred))
            for key, function in (("precision", sk.precision_score), ("sensitivity", sk.recall_score),
                                  ("f1", sk.f1_score)):
                self.assertAlmostEqual(ours[key], function(y_true, y_pred, labels=classes,
                                                           average="macro", zero_division=0))
            self.assertAlmostEqual(ours["roc_auc"], sk.roc_auc_score(y_true, scores, labels=classes,
                                                                    multi_class="ovr", average="macro"))
            self.assertEqual(confusion_matrix(y_true, y_pred, classes),
                             sk.confusion_matrix(y_true, y_pred, labels=classes).tolist())


# ============================================================================
# knn.py against scikit-learn on the real Task 6 data
# ============================================================================

@NEEDS_ML
@NEEDS_DATA
class TestKnnMatchesScikitLearnOnRealData(unittest.TestCase):

    def test_same_predictions_as_kneighborsclassifier(self):
        from sklearn.neighbors import KNeighborsClassifier
        X, y, _, _ = tao.load_dataset(CLEAN_CSV)
        train, test = tao.split_indices(y)
        for k, weights, metric in ((1, "uniform", "euclidean"), (5, "uniform", "euclidean"),
                                   (7, "distance", "manhattan"), (15, "distance", "euclidean")):
            ours = KNNClassifier(k, weights, metric).fit(X[train], y[train])
            reference = KNeighborsClassifier(k, weights=weights, metric=metric,
                                             algorithm="brute").fit(X[train], y[train])
            predictions, probabilities = ours.predict_with_proba(X[test])
            np.testing.assert_array_equal(predictions, reference.predict(X[test]))
            np.testing.assert_allclose(probabilities, reference.predict_proba(X[test]), atol=1e-12)


# ============================================================================
# training_and_optimisation.py: data, split, folds, classifiers
# ============================================================================

@NEEDS_ML
class TestTrainingFunctions(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _small_table(self, rows_per_letter=6):
        """A synthetic table with the same columns as the Task 6 clean file."""
        rng = np.random.default_rng(0)
        rows = []
        for label_id, letter in enumerate(tao.LETTERS):
            for n in range(rows_per_letter):
                rows.append({"filename": f"x_{letter}_{n}.jpg", "student_id": 100000000 + n % 4,
                             "f1": label_id + rng.normal(0, 0.1), "f2": rng.normal(),
                             "label": letter, "label_id": label_id})
        return pd.DataFrame(rows)

    def _write(self, df, name="table.csv"):
        path = self.tmp / name
        df.to_csv(path, index=False)
        return path

    @NEEDS_DATA
    def test_load_real_task6_file(self):
        X, y, feature_columns, meta = tao.load_dataset(CLEAN_CSV)
        self.assertEqual(X.shape, (len(meta), 72))
        self.assertEqual(len(feature_columns), 72)
        self.assertEqual(sorted(set(y)), list(range(26)))
        self.assertTrue(np.isfinite(X).all())
        self.assertNotIn("label_id", feature_columns)
        self.assertNotIn("student_id", feature_columns)

    def test_load_synthetic_table(self):
        X, y, columns, meta = tao.load_dataset(self._write(self._small_table()))
        self.assertEqual(columns, ["f1", "f2"])
        self.assertEqual(X.shape, (26 * 6, 2))
        self.assertEqual(list(meta.columns), ["filename", "student_id", "label", "label_id"])

    def test_load_rejects_bad_files(self):
        with self.assertRaises(FileNotFoundError):
            tao.load_dataset(self.tmp / "missing.csv")
        good = self._small_table()
        broken = {
            "no label_id": good.drop(columns="label_id"),
            "no features": good[["filename", "label", "label_id"]],
            "empty": good.iloc[0:0],
            "missing value": good.assign(f1=[math.nan] + list(good["f1"][1:])),
            "text value": good.assign(f2=["abc"] + list(good["f2"][1:])),
            "label_id 26": good.assign(label_id=[26] + list(good["label_id"][1:])),
            "label_id 2.5": good.assign(label_id=[2.5] + list(good["label_id"][1:])),
            "label mismatch": good.assign(label=["B"] + list(good["label"][1:])),
        }
        for description, df in broken.items():
            with self.assertRaises(ValueError, msg=description):
                tao.load_dataset(self._write(df, f"{description}.csv"))

    @unittest.skipUnless(RAW_CSV.is_file(), "raw asl_landmarks.csv not present")
    def test_load_rejects_raw_task5_file(self):
        with self.assertRaises(ValueError):
            tao.load_dataset(RAW_CSV)

    def test_split_is_stratified_disjoint_and_repeatable(self):
        y = np.repeat(np.arange(26), 10)
        train, test = tao.split_indices(y, 0.2, 42)
        self.assertEqual(len(train) + len(test), len(y))
        self.assertEqual(set(train) & set(test), set())
        self.assertEqual(len(test), 52)
        self.assertTrue((np.bincount(y[test], minlength=26) == 2).all())
        again = tao.split_indices(y, 0.2, 42)
        np.testing.assert_array_equal(train, again[0])
        self.assertFalse(np.array_equal(test, tao.split_indices(y, 0.2, 7)[1]))

    def test_split_rejects_invalid_settings(self):
        y = np.repeat(np.arange(26), 10)
        for test_size in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError, msg=test_size):
                tao.split_indices(y, test_size)
        with self.assertRaises(ValueError):
            tao.split_indices(np.array([0, 0, 1]))                 # letter with one row
        with self.assertRaises(ValueError):
            tao.split_indices(y, 0.01)                              # fewer test rows than letters

    def test_folds_cover_training_set_once(self):
        y_train = np.repeat(np.arange(26), 8)
        folds = tao.make_folds(y_train)
        self.assertEqual(len(folds), 5)
        validation = np.concatenate([val for _, val in folds])
        self.assertEqual(sorted(validation), list(range(len(y_train))))
        for train, val in folds:
            self.assertEqual(set(train) & set(val), set())
        with self.assertRaises(ValueError):
            tao.make_folds(np.repeat(np.arange(26), 4))            # < 5 rows per letter

    def test_every_configuration_builds(self):
        for name, spec in tao.CLASSIFIERS.items():
            configs = [spec["default"]] + tao.grid_configurations(spec["grid"])
            self.assertGreaterEqual(len(spec["grid"]), 2, f"{name} must tune at least two hyperparameters")
            for params in configs:
                model = tao.build_classifier(name, params)
                self.assertTrue(hasattr(model, "fit") and hasattr(model, "predict_proba"))
        with self.assertRaises(ValueError):
            tao.build_classifier("naive_bayes", {})

    def test_grid_configurations(self):
        configs = tao.grid_configurations({"a": [1, 2, 3], "b": ["x", "y"]})
        self.assertEqual(len(configs), 6)
        self.assertEqual(configs[0], {"a": 1, "b": "x"})

    def test_cross_validation_scores_are_valid(self):
        X, y, _, _ = tao.load_dataset(self._write(self._small_table(10)))
        folds = tao.make_folds(y)
        for name in tao.CLASSIFIERS:
            scores = tao.cross_validate(name, tao.CLASSIFIERS[name]["default"], X, y, folds)
            for metric in knn.METRIC_NAMES:
                self.assertTrue(0.0 <= scores[f"cv_{metric}_mean"] <= 1.0, (name, metric))
                self.assertGreaterEqual(scores[f"cv_{metric}_std"], 0.0)

    def test_best_classifier_is_chosen_by_cross_validation_not_test(self):
        def fake(name, cv_f1, test_f1):
            return {"classifier": name, "best_cv": {"cv_f1_mean": cv_f1, "cv_accuracy_mean": cv_f1},
                    "test_metrics": {"f1": test_f1}}
        summaries = [fake("knn", 0.90, 0.99), fake("svm", 0.95, 0.80)]
        self.assertEqual(tao.choose_best_classifier(summaries)["classifier"], "svm")

    def test_predict_letter_validates_input(self):
        model = KNNClassifier(1).fit([[0.0, 0.0], [1.0, 1.0]], [0, 25])
        bundle = {"model": model, "feature_columns": ["a", "b"], "label_names": list(tao.LETTERS)}
        self.assertEqual(tao.predict_letter(bundle, [0.9, 0.9]), "Z")
        self.assertEqual(tao.predict_letter(bundle, np.array([[0.1, 0.0]]), return_probability=True), ("A", 1.0))
        with self.assertRaises(ValueError):
            tao.predict_letter(bundle, [1.0, 2.0, 3.0])
        with self.assertRaises(ValueError):
            tao.predict_letter(bundle, [math.nan, 0.0])

    def test_load_model_errors(self):
        with self.assertRaises(FileNotFoundError):
            tao.load_model(self.tmp / "none.pkl")
        not_a_bundle = self.tmp / "other.pkl"
        not_a_bundle.write_bytes(pickle.dumps([1, 2, 3]))
        with self.assertRaises(ValueError):
            tao.load_model(not_a_bundle)

    def test_unknown_classifier_names_are_rejected(self):
        with self.assertRaises(ValueError):
            tao.run_pipeline(classifiers=["knn", "perceptron"], results_dir=self.tmp, models_dir=self.tmp)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            tao.parse_args(["--classifiers", "perceptron"])


# ============================================================================
# training_and_optimisation.py: whole pipeline on the real data (quick grids)
# ============================================================================

@NEEDS_ML
@NEEDS_DATA
class TestPipelineEndToEnd(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.results = cls.tmp / "results"
        cls.models = cls.tmp / "models"
        cls.summary = _quiet(tao.run_pipeline, CLEAN_CSV, cls.results, cls.models, quick=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_expected_outputs_are_written(self):
        expected = ["train_test_split.csv", "class_distribution_split.png", "cv_default_vs_best.png",
                    "train_vs_test.png", "test_metrics_comparison.png", "model_comparison.csv",
                    "unseen_signer.csv", "unseen_signer.png", "summary.json", "summary.md"]
        for name in tao.CLASSIFIERS:
            expected += [f"cv_results_{name}.csv", f"tuning_{name}.png",
                         f"confusion_matrix_{name}.png", f"per_class_test_{name}.csv"]
            self.assertTrue((self.models / f"{name}.pkl").is_file(), name)
        for file_name in expected:
            self.assertTrue((self.results / file_name).is_file(), file_name)
        self.assertTrue((self.models / tao.BEST_MODEL_FILE).is_file())

    def test_test_set_is_never_used_for_tuning(self):
        split = pd.read_csv(self.results / "train_test_split.csv")
        self.assertEqual((split["split"] == "test").sum(), self.summary["n_test"])
        self.assertEqual(set(split.loc[split.split == "train", "filename"])
                         & set(split.loc[split.split == "test", "filename"]), set())
        for name in tao.CLASSIFIERS:
            cv = pd.read_csv(self.results / f"cv_results_{name}.csv")
            spec = tao.CLASSIFIERS[name]
            self.assertEqual(len(cv), 1 + len(tao.grid_configurations(spec["quick_grid"])))
            self.assertEqual(cv["configuration"].iloc[0], "default")

    def test_metrics_are_valid_and_best_is_highest_cv_f1(self):
        for c in self.summary["classifiers"]:
            for group in ("train_metrics", "test_metrics"):
                for metric, value in c[group].items():
                    self.assertTrue(0.0 <= value <= 1.0, (c["classifier"], group, metric))
            self.assertGreaterEqual(c["best_cv"]["cv_f1_mean"], c["default_cv"]["cv_f1_mean"])
        best = max(self.summary["classifiers"], key=lambda c: c["best_cv"]["cv_f1_mean"])
        self.assertEqual(self.summary["best_classifier"], best["classifier"])

    def test_saved_models_reload_and_reproduce_test_results(self):
        X, y, _, _ = tao.load_dataset(CLEAN_CSV)
        split = pd.read_csv(self.results / "train_test_split.csv")
        test = (split["split"] == "test").to_numpy()
        for c in self.summary["classifiers"]:
            bundle = tao.load_model(self.models / f"{c['classifier']}.pkl")
            self.assertEqual(len(bundle["feature_columns"]), 72)
            metrics = tao.evaluate_model(bundle["model"], X[test], y[test])
            for metric in knn.METRIC_NAMES:
                self.assertAlmostEqual(metrics[metric], c["test_metrics"][metric], places=10)
        best = tao.load_model(self.models / tao.BEST_MODEL_FILE)
        self.assertEqual(best["classifier"], self.summary["best_classifier"])
        self.assertTrue(best["selected_as_best"])

    def test_best_model_predicts_letters(self):
        X, y, _, _ = tao.load_dataset(CLEAN_CSV)
        bundle = tao.load_model(self.models / tao.BEST_MODEL_FILE)
        letter, probability = tao.predict_letter(bundle, X[0], return_probability=True)
        self.assertIn(letter, tao.LETTERS)
        self.assertTrue(0.0 <= probability <= 1.0)


# ============================================================================
# Integration with Tasks 1-6
# ============================================================================

class TestIntegrationWithEarlierTasks(unittest.TestCase):

    @NEEDS_ML
    def test_label_encoding_matches_hinger_moves(self):
        # Task 1 maps board cells to letters A-Y; 'Z' is the special end-game action.
        import a1_state
        board_letters = "".join(letter for row in a1_state.State.ref for letter in row)
        self.assertEqual(tao.LETTERS[:25], board_letters)
        self.assertEqual(tao.LETTERS[25], "Z")

    @NEEDS_ML
    @NEEDS_DATA
    @unittest.skipUnless(TASK6_MODULE.is_file() and RAW_CSV.is_file(),
                         "Task 6 feature_engineering.py or raw asl_landmarks.csv not present")
    def test_task6_prepare_features_feeds_the_saved_model(self):
        spec = importlib.util.spec_from_file_location("feature_engineering", TASK6_MODULE)
        task6 = importlib.util.module_from_spec(spec)
        # prepare_features() does "from preprocess import ...", so its folder must be importable
        sys.path.insert(0, str(TASK6_MODULE.parent))
        self.addCleanup(sys.path.remove, str(TASK6_MODULE.parent))
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(task6)

        X, y, feature_columns, meta = tao.load_dataset(CLEAN_CSV)
        coordinates = [f"{axis}{i}" for i in range(1, 21) for axis in "xyz"]
        self.assertEqual(feature_columns, coordinates + list(task6.FEATURE_PAIRS),
                         "Task 7 feature order must match Task 6 prepare_features()")

        with tempfile.TemporaryDirectory() as tmp:
            model = tao.build_classifier("knn", tao.CLASSIFIERS["knn"]["default"]).fit(X, y)
            tao.save_model(Path(tmp) / "m.pkl", model, "knn", {}, feature_columns)
            bundle = tao.load_model(Path(tmp) / "m.pkl")

        raw = pd.read_csv(RAW_CSV).set_index("filename")
        raw_columns = [f"{axis}{i}" for i in range(21) for axis in "xyz"]
        for row in random.Random(1).sample(range(len(meta)), 25):
            points = raw.loc[meta["filename"].iloc[row], raw_columns].to_numpy(dtype=float).reshape(21, 3)
            features = task6.prepare_features(points)                  # what Task 8 will do
            np.testing.assert_allclose(features, X[row], atol=1e-9)
            self.assertEqual(tao.predict_letter(bundle, features),
                             tao.LETTERS[int(model.predict([X[row]])[0])])


if __name__ == "__main__":
    unittest.main(verbosity=2)
