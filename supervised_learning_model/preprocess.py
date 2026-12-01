"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes data preprocessing for Task 2

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

"""
Normalise hand position and size, remove extreme within-letter outliers,
encode labels, and save the preprocessed landmark table.

The normalise_landmarks() function is also used for live camera landmarks.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Directories
BASE = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
OUTPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_preprocessed.csv"
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

# These samples were flagged by the IQR rule but retained after visual review.
KEEP_AFTER_REVIEW = {
    "100423557_L_2.jpg",
    "100423557_L_5.jpg",
    "100440269_I_9.jpg",
    "100429050_O_7.jpg",
    "100423557_V_3.jpg",
}


def normalise_landmarks(points):
    """
    Make landmarks independent of hand position and apparent hand size.

    Accepts (21, 3) for one hand or (n, 21, 3) for multiple hands.
    Subtracts the wrist coordinate, then scales by the furthest x/y
    landmark distance from the wrist.
    """
    # Convert points into an array of floats
    points = np.asarray(points, dtype=float)
    # Check dimensions
    one_hand = points.ndim == 2
    if one_hand:
        points = points[None]

    # Center the hand: subtract wrist coordinates (index 0) from all other landmark points
    points = points - points[:, 0:1, :]
    
    # Calculate hand size: maximum Euclidean distance from the wrist using x and y coordinates
    hand_size = np.linalg.norm(points[:, :, :2], axis=2).max(axis=1)

    # Avoid division by zero if an invalid all-zero hand is encountered.
    hand_size = np.where(hand_size == 0, 1.0, hand_size)
    
    # Scale all coordinates by handsize
    points = points / hand_size[:, None, None]
    
    # Return output matching original shape 
    return points[0] if one_hand else points


def main():
    # Get dataset
    df = pd.read_csv(INPUT_PATH)

    # Validate Coords
    feature_cols = [
        column for column in df.columns
        if column[0] in "xyz" and column[1:].isdigit()
    ]

    # Paramters for conversion
    axes=3
    keypoints=21
    samples=-1
    # converts data to array of floats, reshape 2d to 3d    
    raw = df[feature_cols].to_numpy(dtype=float).reshape(samples, keypoints, axes)

    # Report palm lengths and scale before normalisation.
    # np.linalg.norm calculates the magnitude, length, or size of a vector, matrix, or array
    # Shift all coordinate points making landmark index 0 becoming the origin (0, 0, 0) for every hand
    centred = raw - raw[:, 0:1, :]
    # Calculates 2D distance between wrist and landmark index 9
    palm = np.linalg.norm(centred[:, 9, :2], axis=1)
    print("\nShortest palms in the image (seen edge-on):")
    # Sorts results and prints the filenames of the 5 smallest hands
    for i in np.argsort(palm)[:5]:
        print("   ", df.loc[i, "filename"], "palm length", round(palm[i], 3))

    # Find bounding size
    # Calculates distance between of every landmark from the wrist to the maximum
    hand_size = np.linalg.norm(centred[:, :, :2], axis=2).max(axis=1)
    # Print minimum and maximum hand size
    print(
        "Hand size before scaling: min", round(hand_size.min(), 3),
        "max", round(hand_size.max(), 3)
    )

    # Pass points to normalise landmarks
    points = normalise_landmarks(raw)
    
    # Reshape a points into rows of 63 values 
    # Assigns those values into specific columns of df.
    df[feature_cols] = points.reshape(-1, 63)

    # Normalisation check prints
    print("\nNormalisation checks:")
    print("Wrist is (0, 0, 0):", np.allclose(points[:, 0, :], 0))
    scaled_size = np.linalg.norm(points[:, :, :2], axis=2).max(axis=1) # 2D size from origin
    print("Hand size is 1:", np.allclose(scaled_size, 1))

    # Identify unusually distant hands within each letter using the IQR rule
    # Convert feature columns to a NumPy array for vectorized distance calculations
    new_df = df[feature_cols].to_numpy()
    
    # Initialize an array to store the Euclidean distance of each sample from its letter's mean
    distance = np.zeros(len(df))

    # Calculate the mean feature vector for each letter group and compute distances
    for letter in sorted(df["label"].unique()):
        rows = (df["label"] == letter).to_numpy()
        mean_hand = new_df[rows].mean(axis=0)
        distance[rows] = np.linalg.norm(new_df[rows] - mean_hand, axis=1)

    # Initialize collections to track indices for review
    to_review, to_remove = [], []
    for letter in sorted(df["label"].unique()):
        rows = (df["label"] == letter).to_numpy()
        # Calculate Q1, Q3, and the Interquartile Range (IQR) for distances within this letter
        q1, q3 = np.percentile(distance[rows], [25, 75])
        iqr = q3 - q1

        # Classify data points based on their distance relative to the IQR thresholds
        for i in np.where(rows)[0]:
            if distance[i] > q3 + 3 * iqr:
                to_remove.append(i)
            elif distance[i] > q3 + 1.5 * iqr:
                to_review.append(i)

    # Print summary and details of mild outliers flagged for review
    print(f"\nOutliers to review (kept): {len(to_review)}")
    for i in to_review:
        print(f"    {df.loc[i, 'filename']} distance {distance[i]:.2f}")

    # Separate items that were manually approved to be kept despite being flagged
    kept_after_review = [
        i for i in to_remove
        if df.loc[i, "filename"] in KEEP_AFTER_REVIEW
    ]
    
    # Filter out the manually approved items from the removal list
    to_remove = [
        i for i in to_remove
        if df.loc[i, "filename"] not in KEEP_AFTER_REVIEW
    ]

    # Print summary of items that survived manual review
    print(f"\nKept after manual review: {len(kept_after_review)}")
    for i in kept_after_review:
        print("   ", df.loc[i, "filename"])

    # Print summary and details of extreme outliers being dropped
    print("Extreme outliers removed:", len(to_remove))
    for i in to_remove:
        print(f"    {df.loc[i, 'filename']} distance {distance[i]:.2f}")

    # Drop the extreme outlier rows from the dataframe and reset index
    df = df.drop(index=to_remove).reset_index(drop=True)

    # The wrist is always (0, 0, 0) after normalisation, so remove its columns.
    df = df.drop(columns=["x0", "y0", "z0"])

    # Encode A -> 0, ..., Z -> 25.
    df["label_id"] = df["label"].map(
        {letter: i for i, letter in enumerate(LETTERS)}
    )

    # Validate that all labels were successfully mapped and none are missing/unknown
    if df["label_id"].isna().any():
        unknown = sorted(df.loc[df["label_id"].isna(), "label"].unique())
        raise ValueError(f"Labels outside A-Z found: {unknown}")

    # All rows are successful because clean.py removed failed detections.
    if "detection_status" in df.columns:
        df = df.drop(columns=["detection_status"])

    # Export the final preprocessed dataframe to a CSV file
    df.to_csv(OUTPUT_PATH, index=False)
    print("\nFinal preprocessed table:", df.shape)
    print("Saved to", OUTPUT_PATH)


if __name__ == "__main__":
    main()
