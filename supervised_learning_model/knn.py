# ------------------------------------------------------------
# knn.py - Task 7: k-Nearest Neighbours classifier written from scratch,
# using only the Python standard library (no numpy, no scikit-learn)
# ------------------------------------------------------------

import math
from collections import Counter
import csv
import random
import time
from pathlib import Path


def euclidean_distance(a, b):
    """square root of the sum of squared differences."""
    total = 0.0
    for x, y in zip(a, b):
        total += (x - y) ** 2
    return math.sqrt(total)


def manhattan_distance(a, b):
    """sum of the absolute differences."""
    total = 0.0
    for x, y in zip(a, b):
        total += abs(x - y)
    return total
DISTANCES = {"euclidean": euclidean_distance, "manhattan": manhattan_distance}


class KNN:

    def __init__(self, k=5, metric="euclidean"):
        if metric not in DISTANCES:
            raise ValueError(f"metric must be one of {list(DISTANCES)}")
        self.k = k
        self.metric = metric

    def fit(self, X, y):
        
        self.X_train = [[float(v) for v in row] for row in X]
        self.y_train = list(y)
        return self

    def predict_one(self, hand):
        distance = DISTANCES[self.metric]
        # 1. distance from the new hand to EVERY training hand
        pairs = [(distance(hand, train_hand), label)
                 for train_hand, label in zip(self.X_train, self.y_train)]
        # 2. sort from nearest to furthest
        pairs.sort(key=lambda pair: pair[0])
        # 3. the letters of the k nearest hands
        nearest = [label for _, label in pairs[:self.k]]
        # 4. vote: the most common letter wins (a tie goes to the letter seen first = nearer)
        return Counter(nearest).most_common(1)[0][0]

    def predict(self, X):
        return [self.predict_one([float(v) for v in row]) for row in X]
    def score(self, X, y):
        """Accuracy: the fraction of hands whose letter is predicted correctly."""
        predictions = self.predict(X)
        correct = sum(1 for p, true in zip(predictions, y) if p == true)
        return correct / len(y)   

if __name__ == "__main__":
    # Quick check with two 2-D points: (0, 0) and (3, 4)
    print("euclidean:", euclidean_distance([0, 0], [3, 4]))   # expected 5.0
    print("manhattan:", manhattan_distance([0, 0], [3, 4]))   # expected 7.0

    # Tiny example like the drawing: V hands around (5, 5), U hands around (1, 1)
    X_train = [[5, 5], [5, 6], [6, 5], [1, 1], [1, 2], [2, 1]]
    y_train = ["V", "V", "V", "U", "U", "U"]
    model = KNN(k=3).fit(X_train, y_train)
    print("predictions:", model.predict([[4, 4], [0, 1]]))   # expected ['V', 'U']
        # Real data: the clean table from Task 6
    csv_path = Path(__file__).resolve().parent.parent / "data" / "landmarks" / "asl_landmarks_clean.csv"
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    not_features = {"filename", "student_id", "label", "label_id"}
    feature_names = [c for c in rows[0] if c not in not_features]
    X = [[float(row[c]) for c in feature_names] for row in rows]
    y = [row["label"] for row in rows]
    print(f"\nLoaded {len(X)} hands with {len(feature_names)} features")

    # Quick check only (the real split and tuning are in training_and_optimisation.py):
    # shuffle, then 80% to remember, 20% to test
    random.seed(42)
    order = list(range(len(X)))
    random.shuffle(order)
    cut = int(0.8 * len(order))
    train, test = order[:cut], order[cut:]

    start = time.time()
    model = KNN(k=5).fit([X[i] for i in train], [y[i] for i in train])
    accuracy = model.score([X[i] for i in test], [y[i] for i in test])
    print(f"k=5, euclidean: accuracy {accuracy:.3f} on {len(test)} test hands "
          f"({time.time() - start:.1f} s)")