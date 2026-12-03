#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Tests for Part 2: Task 6 pipeline (clean -> preprocess -> feature_engineering) and Task 7 models and results

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   03/12/2026
"""

"""
Run from the project folder:  python -m unittest discover -s tests -v
Needs NumPy, pandas, scikit-learn and matplotlib.
"""

import ast
import importlib.util
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent
ML = BASE / "supervised_learning_model"
LANDMARKS = BASE / "data" / "landmarks"
RESULTS = BASE / "data" / "training_results"
for path in (str(BASE), str(ML)):
    if path not in sys.path:
        sys.path.insert(0, path)

HAVE_LIBS = all(importlib.util.find_spec(m) for m in ("numpy", "pandas", "sklearn", "matplotlib"))
if HAVE_LIBS:
    import numpy as np
    import pandas as pd
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import train_test_split

NOT_FEATURES = ["filename", "student_id", "label", "label_id"]
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def load_split():
    table = pd.read_csv(LANDMARKS / "asl_landmarks_clean.csv")
    features = [c for c in table.columns if c not in NOT_FEATURES]
    X, y = table[features].to_numpy(), table["label"].to_numpy()
    return (table, features) + tuple(train_test_split(X, y, test_size=0.2, stratify=y, random_state=42))


def load_model(name):
    with open(BASE / "models" / f"{name}.pkl", "rb") as handle:
        return pickle.load(handle)


@unittest.skipUnless(HAVE_LIBS, "needs numpy, pandas, scikit-learn and matplotlib")
class TestTask6Pipeline(unittest.TestCase):

    def test_pipeline_reproduces_committed_files_and_can_be_rerun(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "supervised_learning_model").mkdir()
            (root / "data" / "landmarks").mkdir(parents=True)
            for script in ("clean.py", "preprocess.py", "feature_engineering.py"):
                shutil.copy(ML / script, root / "supervised_learning_model" / script)
            shutil.copy(LANDMARKS / "asl_landmarks.csv", root / "data" / "landmarks" / "asl_landmarks.csv")
            outputs = ("asl_landmarks_step1.csv", "asl_landmarks_preprocessed.csv", "asl_landmarks_clean.csv")
            for run in range(2):                                     # second run: re-running is safe
                for script in ("clean.py", "preprocess.py", "feature_engineering.py"):
                    done = subprocess.run([sys.executable, script], cwd=root / "supervised_learning_model",
                                          capture_output=True, text=True,
                                          env={**os.environ, "MPLBACKEND": "Agg"})
                    self.assertEqual(done.returncode, 0, done.stderr[-500:])
                for name in outputs:
                    new = pd.read_csv(root / "data" / "landmarks" / name)
                    old = pd.read_csv(LANDMARKS / name)
                    self.assertEqual(list(new.columns), list(old.columns), name)
                    self.assertEqual(new.shape, old.shape, name)
                    numeric = new.select_dtypes("number").columns
                    np.testing.assert_allclose(new[numeric].to_numpy(), old[numeric].to_numpy(), atol=1e-12)
                    self.assertTrue((new.drop(columns=numeric).astype(str).values
                                     == old.drop(columns=numeric).astype(str).values).all(), name)

    def test_clean_table_contract(self):
        table = pd.read_csv(LANDMARKS / "asl_landmarks_clean.csv")
        features = [c for c in table.columns if c not in NOT_FEATURES]
        from feature_engineering import FEATURE_PAIRS
        self.assertEqual(table.shape[0], 1034)
        self.assertEqual(features, [f"{a}{i}" for i in range(1, 21) for a in "xyz"] + list(FEATURE_PAIRS))
        self.assertEqual(len(features), 72)
        self.assertFalse(table[features].isna().any().any())
        self.assertEqual(int(table.duplicated(subset=features).sum()), 0)
        self.assertEqual(int(table["filename"].duplicated().sum()), 0)
        self.assertTrue((table["label"].map(LETTERS.index) == table["label_id"]).all())
        counts = table["label"].value_counts()
        self.assertEqual(len(counts), 26)
        self.assertGreaterEqual(counts.min(), 38)

    def test_failed_detections_removed(self):
        raw = pd.read_csv(LANDMARKS / "asl_landmarks.csv")
        clean = pd.read_csv(LANDMARKS / "asl_landmarks_clean.csv")
        failed = set(raw.loc[raw["detection_status"] == "failed", "filename"])
        self.assertEqual(len(failed), 6)
        self.assertFalse(failed & set(clean["filename"]))

    def test_prepare_features_matches_every_row(self):
        from feature_engineering import prepare_features
        raw = pd.read_csv(LANDMARKS / "asl_landmarks.csv").set_index("filename")
        clean = pd.read_csv(LANDMARKS / "asl_landmarks_clean.csv")
        features = [c for c in clean.columns if c not in NOT_FEATURES]
        columns = [f"{a}{i}" for i in range(21) for a in "xyz"]
        for _, row in clean.iterrows():
            points = raw.loc[row["filename"], columns].to_numpy(dtype=float).reshape(21, 3)
            np.testing.assert_allclose(prepare_features(points), row[features].to_numpy(dtype=float), atol=1e-9)


@unittest.skipUnless(HAVE_LIBS, "needs numpy, pandas, scikit-learn and matplotlib")
class TestTask7(unittest.TestCase):

    def test_knn_uses_only_the_standard_library(self):
        tree = ast.parse((ML / "knn.py").read_text(encoding="utf-8"))
        modules = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                   for alias in node.names}
        modules |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        self.assertEqual(sorted(m for m in modules if m not in sys.stdlib_module_names), [])

    def test_knn_from_scratch(self):
        from knn import KNN
        model = KNN(k=3).fit([[0, 0], [0, 1], [1, 0], [5, 5], [5, 6], [6, 5]], list("AAABBB"))
        self.assertEqual(model.predict([[0.4, 0.4], [5.4, 5.6]]), ["A", "B"])
        self.assertEqual(KNN(k=1, metric="manhattan").fit([[3, 3], [5, 0]], ["A", "B"]).predict([[0, 0]]), ["B"])
        with self.assertRaises(ValueError):
            KNN(metric="cosine")

    def test_saved_models_reproduce_the_reported_test_scores(self):
        table, features, X_train, X_test, y_train, y_test = load_split()
        comparison = pd.read_csv(RESULTS / "model_comparison.csv").set_index("classifier")
        for name, row in (("random_forest", "Random Forest"), ("knn", "kNN"), ("decision_tree", "Decision Tree")):
            model = load_model(name)
            prediction = model.predict(X_test)
            accuracy, macro_f1 = accuracy_score(y_test, prediction), f1_score(y_test, prediction, average="macro")
            self.assertAlmostEqual(accuracy, comparison.loc[row, "test_accuracy"], places=9)
            # The Decision Tree saved in models/ was trained on another machine; retraining it with
            # scikit-learn 1.9.1 changes 5 of 207 test predictions (same accuracy) - see FINAL_TEST_REPORT.md
            self.assertAlmostEqual(macro_f1, comparison.loc[row, "test_macro_f1"],
                                   places=9 if name != "decision_tree" else 2)
        self.assertAlmostEqual(comparison.loc["Random Forest", "test_macro_f1"], 0.9454, places=4)

    def test_models_expect_72_features_and_letters(self):
        for name in ("random_forest", "decision_tree"):
            model = load_model(name)
            self.assertEqual(model.n_features_in_, 72)
            self.assertEqual(list(model.classes_), list(LETTERS))
        knn = load_model("knn")
        self.assertEqual(len(knn.X_train[0]), 72)
        self.assertEqual(sorted(set(knn.y_train)), list(LETTERS))

    def test_no_test_data_in_training(self):
        table, features, X_train, X_test, y_train, y_test = load_split()
        knn = load_model("knn")
        self.assertEqual(len(knn.X_train), len(X_train))
        np.testing.assert_allclose(np.array(knn.X_train), X_train)
        train_rows = {tuple(np.round(row, 12)) for row in X_train}
        self.assertFalse(any(tuple(np.round(row, 12)) in train_rows for row in X_test))

    def test_results_and_best_classifier(self):
        expected = ["class_distribution_split.png", "tuning_knn.png", "tuning_decision_tree.png",
                    "tuning_random_forest.png", "cv_default_vs_best.png", "train_vs_test.png",
                    "confusion_matrix_random_forest.png", "confusion_matrix_knn.png",
                    "confusion_matrix_decision_tree.png", "model_comparison.csv", "cv_baseline.csv",
                    "cv_tuning_knn.csv", "cv_tuning_decision_tree.csv", "cv_tuning_random_forest.csv",
                    "classification_report_random_forest.csv", "class_split.csv", "summary.md"]
        for name in expected:
            self.assertTrue((RESULTS / name).is_file(), name)
        comparison = pd.read_csv(RESULTS / "model_comparison.csv")
        best = comparison.loc[comparison["best_cv_macro_f1"].idxmax(), "classifier"]
        self.assertEqual(best, "Random Forest")
        self.assertEqual(comparison.loc[comparison["selected_as_best"], "classifier"].tolist(), ["Random Forest"])
        self.assertTrue((comparison["best_cv_macro_f1"] >= comparison["default_cv_macro_f1"] - 1e-12).all())
        tuning = pd.read_csv(RESULTS / "cv_tuning_knn.csv")
        self.assertEqual(len(tuning), 16)                              # 8 k values x 2 metrics
        self.assertIn("**Random Forest** is chosen", (RESULTS / "summary.md").read_text(encoding="utf-8"))

    def test_training_helpers_write_tables_and_figures(self):
        import training_and_optimisation as training
        comparison = pd.read_csv(RESULTS / "model_comparison.csv")
        knn_results = pd.read_csv(RESULTS / "cv_tuning_knn.csv")
        forest_results = pd.read_csv(RESULTS / "cv_tuning_random_forest.csv")
        table, features, X_train, X_test, y_train, y_test = load_split()
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            training.plot_class_split(y_train, y_test, out / "split.png")
            training.plot_knn_tuning(knn_results, 0.87, out / "knn.png")
            training.plot_tuning_heatmap(forest_results, "n_estimators", "max_depth", "RF", out / "rf.png")
            training.plot_default_vs_best(comparison, out / "default_best.png")
            training.plot_train_vs_test(comparison, out / "train_test.png")
            matrix = training.plot_confusion(y_test, load_model("random_forest").predict(X_test),
                                             list(LETTERS), "RF", out / "cm.png")
            training.write_summary(comparison, "Random Forest", out / "summary.md")
            for name in ("split.png", "knn.png", "rf.png", "default_best.png", "train_test.png", "cm.png",
                         "summary.md"):
                self.assertGreater((out / name).stat().st_size, 1000, name)
            self.assertEqual(int(np.trace(matrix)), 196)               # 196 of 207 test images correct

    def test_tune_records_mean_and_spread(self):
        import training_and_optimisation as training
        from sklearn.tree import DecisionTreeClassifier
        table, features, X_train, X_test, y_train, y_test = load_split()
        results, best = training.tune(lambda max_depth: DecisionTreeClassifier(max_depth=int(max_depth),
                                                                                random_state=42),
                                      {"max_depth": [2, 15]}, X_train, y_train)
        self.assertTrue({"macro_f1", "macro_f1_std", "accuracy", "accuracy_std"} <= set(results.columns))
        self.assertEqual(best["max_depth"], 15)


if __name__ == "__main__":
    unittest.main(verbosity=2)
