# Task 6: clean and prepare the MediaPipe
# landmark data (asl_landmarks.csv) for the classifiers in Task 7
# ------------------------------------------------------------

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

BASE = Path(__file__).resolve().parent.parent          # the AI_Assignment folder
CSV_PATH = BASE / "data" / "landmarks" / "asl_landmarks.csv"
FIG_DIR = BASE / "data" / "preprocessing_figures"      # where the charts are saved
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
print("\nAfter removing noise (rows, columns):", df.shape)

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
points = df[feature_cols].values.reshape(-1, 21, 3)     # each row -> 21 landmarks x (x, y, z)

# 5a. Position: move every hand so its wrist (landmark 0) is at (0, 0, 0)
wrist = points[:, 0:1, :]
points = points - wrist

# 5b. Size: which hands have the shortest palm? (why palm length is not a reliable ruler)
palm = np.linalg.norm(points[:, 9, :2], axis=1)
print("\nShortest palms in the image (seen edge-on):")
for i in np.argsort(palm)[:5]:
    print("   ", df.loc[i, "filename"], "palm length", round(palm[i], 3))

# Use the whole hand's size instead: distance from the wrist to the furthest landmark
hand_size = np.linalg.norm(points[:, :, :2], axis=2).max(axis=1)
print("Hand size before scaling: min", round(hand_size.min(), 3), " max", round(hand_size.max(), 3))
points = points / hand_size[:, None, None]

# Put the normalised values back into the table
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
    mean_hand = X[rows].mean(axis=0)                         # the average hand for this letter
    distance[rows] = np.linalg.norm(X[rows] - mean_hand, axis=1)

to_review, to_remove = [], []
for letter in sorted(df["label"].unique()):
    rows = (df["label"] == letter).values
    q1, q3 = np.percentile(distance[rows], [25, 75])
    iqr = q3 - q1
    for i in np.where(rows)[0]:
        if distance[i] > q3 + 3 * iqr:
            to_remove.append(i)                              # extreme: remove
        elif distance[i] > q3 + 1.5 * iqr:
            to_review.append(i)                              # unusual: keep, but look at it

print(f"\nOutliers to review (kept): {len(to_review)}")
for i in to_review:
    print(f"    {df.loc[i, 'filename']}  distance {distance[i]:.2f}")
print(f"Extreme outliers removed: {len(to_remove)}")
for i in to_remove:
    print(f"    {df.loc[i, 'filename']}  distance {distance[i]:.2f}")

df = df.drop(index=to_remove).reset_index(drop=True)
print("After removing extreme outliers (rows, columns):", df.shape)


# Manual review: flagged as extreme by the IQR rule, but the sign and the landmarks
# look correct when checked in the overlay images, so they are kept
KEEP_AFTER_REVIEW = {
    "100423557_L_2.jpg",       # replace with the files you checked and found correct
    "100440269_I_9.jpg",
    "100423557_L_5.jpg ",
    "100429050_O_7.jpg ",
    "100423557_V_3.jpg",
}
kept_after_review = [i for i in to_remove if df.loc[i, "filename"] in KEEP_AFTER_REVIEW]
to_remove = [i for i in to_remove if df.loc[i, "filename"] not in KEEP_AFTER_REVIEW]
print(f"\nKept after manual review: {len(kept_after_review)}")
for i in kept_after_review:
    print(f"    {df.loc[i, 'filename']}")


