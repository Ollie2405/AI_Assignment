# ------------------------------------------------------------
# landmark_preprocessing.py - Task 6: clean, normalise and encode the MediaPipe
# landmark data (asl_landmarks.csv) for the classifiers in Task 7.
# normalise_landmarks() is also imported by Task 8, so live camera landmarks get
# exactly the same preprocessing as the training data.
# ------------------------------------------------------------

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent.parent                      # the AI_Assignment folder
CSV_PATH = BASE / "data" / "landmarks" / "asl_landmarks.csv"
OUTPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
FIG_DIR = BASE / "data" / "preprocessing_figures"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# Manual review: flagged as extreme by the IQR rule, but the sign and the landmarks
# look correct in the overlay images, so they are kept
KEEP_AFTER_REVIEW = {
    "100423557_L_2.jpg",
    "100423557_L_5.jpg",
    "100440269_I_9.jpg",
    "100429050_O_7.jpg",
    "100423557_V_3.jpg",
}


def normalise_landmarks(points):
    """Make landmarks independent of where the hand is and how big it appears.

    points: raw MediaPipe landmarks, shape (21, 3) for one hand or (n, 21, 3) for many.
    1. Position: subtract the wrist (landmark 0), so every hand starts at (0, 0, 0).
    2. Size: divide by the distance from the wrist to the furthest landmark (x, y),
       so every hand has size 1. (Palm length was not used: palms seen edge-on
       look very short in the image.)
    """
    points = np.asarray(points, dtype=float)
    one_hand = points.ndim == 2
    if one_hand:
        points = points[None]                                       # (21, 3) -> (1, 21, 3)
    points = points - points[:, 0:1, :]
    hand_size = np.linalg.norm(points[:, :, :2], axis=2).max(axis=1)
    points = points / hand_size[:, None, None]
    return points[0] if one_hand else points

# Extra features: distances between fingertips, which separate similar signs
FEATURE_PAIRS = {
    # (a) thumb tip -> other fingertips: where is the thumb? (A, S, T, M, N, O)
    "thumb_index": (4, 8), "thumb_middle": (4, 12), "thumb_ring": (4, 16), "thumb_little": (4, 20),
    # (b) neighbouring fingertips: together or apart? (U vs V, B)
    "index_middle": (8, 12), "middle_ring": (12, 16), "ring_little": (16, 20),
    # (c) wrist -> fingertips: is each finger extended or folded?
    "wrist_thumb": (0, 4), "wrist_index": (0, 8), "wrist_middle": (0, 12),
    "wrist_ring": (0, 16), "wrist_little": (0, 20),
}


def add_features(points):
    """Distances between landmark pairs (x, y only), for NORMALISED landmarks.

    points: shape (21, 3) for one hand or (n, 21, 3) for many.
    Returns 12 values per hand, in the order of FEATURE_PAIRS.
    """
    points = np.asarray(points, dtype=float)
    one_hand = points.ndim == 2
    if one_hand:
        points = points[None]
    features = [np.linalg.norm(points[:, a, :2] - points[:, b, :2], axis=1)
                for a, b in FEATURE_PAIRS.values()]
    features = np.stack(features, axis=1)                           # (n, 12)
    return features[0] if one_hand else features


def prepare_features(raw_points):
    """Raw MediaPipe landmarks for ONE hand, shape (21, 3) -> the 72 values the
    classifiers use, in the same order as the columns of asl_landmarks_clean.csv.
    Task 8 calls this on the live camera landmarks.
    """
    points = normalise_landmarks(raw_points)                        # (21, 3), wrist at 0, size 1
    coordinates = points.reshape(-1)[3:]                            # drop x0, y0, z0 (always 0)
    return np.concatenate([coordinates, add_features(points)])      # 60 + 12 = 72

def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: load the landmark table ----
    df = pd.read_csv(CSV_PATH)
    print("Loaded table (rows, columns):", df.shape)

    # ---- Step 2: remove noise (images where MediaPipe found no hand) ----
    failed = df[df["detection_status"] == "failed"]
    print("\nFailed detections removed:", len(failed))
    for name in failed["filename"]:
        print("   ", name)
    df = df[df["detection_status"] == "success"].reset_index(drop=True)
    print("After removing noise (rows, columns):", df.shape)

    # ---- Step 3: describe the data (class distribution and feature ranges) ----
    feature_cols = [c for c in df.columns if c[0] in "xyz" and c[1:].isdigit()]
    print("\nNumber of landmark features:", len(feature_cols))

    counts = df["label"].value_counts().sort_index()
    print("\nImages per letter:")
    print(counts.to_string())
    print("Smallest class:", counts.min(), "  Largest class:", counts.max())

    plt.figure(figsize=(12, 4))
    plt.bar(counts.index, counts.values)
    plt.title("Images per ASL letter (after removing failed detections)")
    plt.xlabel("Letter")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=120)
    plt.close()

    print("\nRange of the raw landmark values:")
    for axis in "xyz":
        cols = [c for c in feature_cols if c[0] == axis]
        values = df[cols].values
        print(f"  {axis}: min {values.min():.3f}   max {values.max():.3f}   mean {values.mean():.3f}")

    # ---- Step 4: remove duplicates (identical landmark rows = the same photo saved twice) ----
    duplicates = df[df.duplicated(subset=feature_cols, keep="first")]
    print("\nDuplicate rows removed:", len(duplicates))
    for name in duplicates["filename"]:
        print("   ", name)
    df = df.drop_duplicates(subset=feature_cols, keep="first").reset_index(drop=True)
    print("After removing duplicates (rows, columns):", df.shape)

    # ---- Step 5: normalise position and size ----
    raw = df[feature_cols].values.reshape(-1, 21, 3)               # each row -> 21 landmarks x (x, y, z)

    centred = raw - raw[:, 0:1, :]                                  # why palm length was not used:
    palm = np.linalg.norm(centred[:, 9, :2], axis=1)
    print("\nShortest palms in the image (seen edge-on):")
    for i in np.argsort(palm)[:5]:
        print("   ", df.loc[i, "filename"], "palm length", round(palm[i], 3))
    hand_size = np.linalg.norm(centred[:, :, :2], axis=2).max(axis=1)
    print("Hand size before scaling: min", round(hand_size.min(), 3), " max", round(hand_size.max(), 3))

    points = normalise_landmarks(raw)
    df[feature_cols] = points.reshape(-1, 63)

    print("\nRange after normalisation:")
    for axis in "xyz":
        cols = [c for c in feature_cols if c[0] == axis]
        values = df[cols].values
        print(f"  {axis}: min {values.min():.3f}   max {values.max():.3f}")
    check = np.linalg.norm(points[:, :, :2], axis=2).max(axis=1)
    print("Check - wrist is (0,0,0) for every hand:", np.allclose(points[:, 0, :], 0))
    print("Check - hand size is now 1 for every hand:", np.allclose(check, 1))

    # ---- Step 6: outliers (hands far from the average hand of their own letter) ----
    X = df[feature_cols].values
    distance = np.zeros(len(df))
    for letter in sorted(df["label"].unique()):
        rows = (df["label"] == letter).values
        mean_hand = X[rows].mean(axis=0)                            # the average hand for this letter
        distance[rows] = np.linalg.norm(X[rows] - mean_hand, axis=1)

    to_review, to_remove = [], []
    for letter in sorted(df["label"].unique()):
        rows = (df["label"] == letter).values
        q1, q3 = np.percentile(distance[rows], [25, 75])
        iqr = q3 - q1
        for i in np.where(rows)[0]:
            if distance[i] > q3 + 3 * iqr:
                to_remove.append(i)                                 # extreme: remove
            elif distance[i] > q3 + 1.5 * iqr:
                to_review.append(i)                                 # unusual: keep, but look at it

    print(f"\nOutliers to review (kept): {len(to_review)}")
    for i in to_review:
        print(f"    {df.loc[i, 'filename']}  distance {distance[i]:.2f}")

    kept_after_review = [i for i in to_remove if df.loc[i, "filename"] in KEEP_AFTER_REVIEW]
    to_remove = [i for i in to_remove if df.loc[i, "filename"] not in KEEP_AFTER_REVIEW]
    print(f"\nKept after manual review: {len(kept_after_review)}")
    for i in kept_after_review:
        print(f"    {df.loc[i, 'filename']}")
    print(f"Extreme outliers removed: {len(to_remove)}")
    for i in to_remove:
        print(f"    {df.loc[i, 'filename']}  distance {distance[i]:.2f}")
    df = df.drop(index=to_remove).reset_index(drop=True)
    print("After removing extreme outliers (rows, columns):", df.shape)

        # ---- Step 6b: feature engineering (12 fingertip distances) ----
    extra = add_features(df[feature_cols].values.reshape(-1, 21, 3))
    for i, name in enumerate(FEATURE_PAIRS):
        df[name] = extra[:, i]
    print("\nAdded", len(FEATURE_PAIRS), "distance features:", ", ".join(FEATURE_PAIRS))

    # Do they separate similar signs? (U = fingers together, V = fingers apart)
    for letter in ["U", "V"]:
        mean_gap = df.loc[df["label"] == letter, "index_middle"].mean()
        print(f"  mean index-middle distance for {letter}: {mean_gap:.3f}")



        # ---- Step 6c: feature importance (Fisher score: between-letter / within-letter spread) ----
    all_features = feature_cols + list(FEATURE_PAIRS)
    overall_mean = df[all_features].mean()
    between = pd.Series(0.0, index=all_features)
    within = pd.Series(0.0, index=all_features)
    for letter, group in df.groupby("label"):
        letter_mean = group[all_features].mean()
        between += len(group) * (letter_mean - overall_mean) ** 2   # how far each letter is from the rest
        within += ((group[all_features] - letter_mean) ** 2).sum()   # how spread out each letter is
    score = (between / within.replace(0, np.nan)).fillna(0).sort_values(ascending=False)

    print("\nMost useful features (Fisher score):")
    print(score.head(10).round(2).to_string())
    print("\nLeast useful features:")
    print(score.tail(5).round(2).to_string())

    top = score.head(20)
    colours = ["tab:orange" if name in FEATURE_PAIRS else "tab:blue" for name in top.index]
    plt.figure(figsize=(12, 4))
    plt.bar(top.index, top.values, color=colours)
    plt.title("Top 20 features by Fisher score (orange = engineered distance features)")
    plt.ylabel("Fisher score")
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=120)
    plt.close()

        # ---- Step 6d: drop the wrist coordinates (always 0 after normalisation, score 0) ----
    df = df.drop(columns=["x0", "y0", "z0"])
    final_features = [c for c in df.columns if c[0] in "xyz" and c[1:].isdigit()] + list(FEATURE_PAIRS)
    print("\nFinal number of features:", len(final_features))

    # Check: prepare_features() on the RAW landmarks gives exactly the same row as the table
    raw_table = pd.read_csv(CSV_PATH).set_index("filename")
    name = df.loc[0, "filename"]
    raw_hand = raw_table.loc[name, feature_cols].values.astype(float).reshape(21, 3)
    same = np.allclose(prepare_features(raw_hand), df.loc[0, final_features].values.astype(float))
    print(f"Check - prepare_features() matches the table for {name}: {same}")
    
    # ---- Step 7: encode the labels (A -> 0, ..., Z -> 25) ----
    df["label_id"] = df["label"].map({letter: i for i, letter in enumerate(LETTERS)})
    print("\nLabel encoding: A ->", df.loc[df["label"] == "A", "label_id"].iloc[0],
          "  Z ->", df.loc[df["label"] == "Z", "label_id"].iloc[0])

    # ---- Step 8: save the clean table for feature engineering and Task 7 ----
    df = df.drop(columns=["detection_status"])                     # every row is "success" now
    df.to_csv(OUTPUT_PATH, index=False)
    print("\nSaved", df.shape[0], "rows to", OUTPUT_PATH.relative_to(BASE))


if __name__ == "__main__":
    main()