#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes feature engineering class for Task 2

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

"""
Create 12 fingertip/wrist distance features, calculate Fisher scores,
and save the final feature table.

For Task 8 live inference, import prepare_features() and pass raw
MediaPipe landmarks with shape (21, 3).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Directories
BASE = Path(__file__).resolve().parent.parent
INPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_preprocessed.csv"
OUTPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_clean.csv"
FIG_DIR = BASE / "data" / "preprocessing_figures"

# The order here determines the order of the 12 engineered features.
FEATURE_PAIRS = {
    "thumb_index": (4, 8),
    "thumb_middle": (4, 12),
    "thumb_ring": (4, 16),
    "thumb_little": (4, 20),
    "index_middle": (8, 12),
    "middle_ring": (12, 16),
    "ring_little": (16, 20),
    "wrist_thumb": (0, 4),
    "wrist_index": (0, 8),
    "wrist_middle": (0, 12),
    "wrist_ring": (0, 16),
    "wrist_little": (0, 20),
}


def add_features(points):
    """
    Calculate 12 x/y distances between landmark pairs.

    Accepts (21, 3) for one hand or (n, 21, 3) for multiple hands.
    Input landmarks must already be normalised.
    """
    # Convert points to an array
    points = np.asarray(points, dtype=float)
    # Validate dimensions
    one_hand = points.ndim == 2
    if one_hand:
        points = points[None] # Temporarily assign none

    
    # Calculate the 2D Euclidean distance for each pair of landmark points specified in FEATURE_PAIRS
    features = [
        np.linalg.norm(points[:, a, :2] - points[:, b, :2], axis=1)
        for a, b in FEATURE_PAIRS.values()
    ]

    # Stack the list of feature arrays into a single 2D NumPy array
    features = np.stack(features, axis=1)

    # Return the features for a single hand if requested, otherwise return features for all hands
    return features[0] if one_hand else features


def prepare_features(raw_points):
    """
    Convert raw MediaPipe landmarks for one hand, shape (21, 3),
    into the 72 model inputs: 60 normalised coordinates + 12 distances.
    """
    # Support both package imports and running this file as a standalone script.
    if __package__:
        from .preprocess import normalise_landmarks
    else:
        from preprocess import normalise_landmarks

    # Normalise landmarks
    points = normalise_landmarks(raw_points)
    # Flatten the array of points
    coordinates = points.reshape(-1)[3:]  # Exclude wrist x, y, z.
    # Return Concatenated flattened coordinate values with additional extracted features into a single array
    return np.concatenate([coordinates, add_features(points)])


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load the dataset 
    df = pd.read_csv(INPUT_PATH)
    # Identify columns that represent coords
    coordinate_cols = [
        column for column in df.columns
        if column[0] in "xyz" and column[1:].isdigit()
    ]

    # Convert coords to numpy array and reshape it
    points = df[coordinate_cols].to_numpy(dtype=float).reshape(-1, 21, 3)

    # Add the 12 engineered distances to columns
    extra = add_features(points)
    for i, name in enumerate(FEATURE_PAIRS):
        df[name] = extra[:, i]

    print(
        "\nAdded", len(FEATURE_PAIRS), "distance features:",
        ", ".join(FEATURE_PAIRS)
    )

    # Compare index-middle distance for U and V (fingers together/apart)
    for letter in ["U", "V"]:
        if (df["label"] == letter).any():
            mean_gap = df.loc[df["label"] == letter, "index_middle"].mean()
            print(f"  Mean index-middle distance for {letter}: {mean_gap:.3f}")

    # Feature importance
    # Fisher score: between-letter spread divided by within-letter spread
    all_features = coordinate_cols + list(FEATURE_PAIRS)
    overall_mean = df[all_features].mean()
    between = pd.Series(0.0, index=all_features)
    within = pd.Series(0.0, index=all_features)

    for letter, group in df.groupby("label"):
        letter_mean = group[all_features].mean()
        between += len(group) * (letter_mean - overall_mean) ** 2
        within += ((group[all_features] - letter_mean) ** 2).sum()

    # Compute the Fisher score ratio, handle potential division by zero, and sort in descending order of usefulness
    score = (
        between / within.replace(0, np.nan)
    ).fillna(0).sort_values(ascending=False)

    print("\nMost useful features (Fisher score):")
    print(score.head(10).round(2).to_string())
    print("\nLeast useful features:")
    print(score.tail(5).round(2).to_string())

    # Select the top 20 features and assign bar colors (orange for engineered distance features, blue for raw coordinates)
    top = score.head(20)
    colours = [
        "tab:orange" if name in FEATURE_PAIRS else "tab:blue"
        for name in top.index
    ]
    
    # Generate and save a bar chart visualizing the top 20 features by Fisher score
    plt.figure(figsize=(12, 4))
    plt.bar(top.index, top.values, color=colours)
    plt.title(
        "Top 20 features by Fisher score "
        "(orange = engineered distance features)"
    )
    plt.ylabel("Fisher score")
    plt.xticks(rotation=60)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "feature_importance.png", dpi=120)
    plt.close()

    # Check that live preprocessing creates the same 72 values as this table
    raw_path = BASE / "data" / "landmarks" / "asl_landmarks.csv"
    raw_table = pd.read_csv(raw_path).set_index("filename")
        # Drop the wrist coordinates: always 0 after normalisation (Fisher score 0)
    df = df.drop(columns=["x0", "y0", "z0"])
    coordinate_cols = [c for c in coordinate_cols if c not in ("x0", "y0", "z0")]
    final_features = coordinate_cols + list(FEATURE_PAIRS)
    sample_name = df.loc[0, "filename"]
    raw_hand = (
        raw_table.loc[sample_name, [
            column for column in raw_table.columns
            if column[0] in "xyz" and column[1:].isdigit()
        ]].to_numpy(dtype=float).reshape(21, 3)
    )

    # Check if the output of prepare_features matches the table row values closely
    same = np.allclose(
        prepare_features(raw_hand),
        df.loc[0, final_features].to_numpy(dtype=float)
    )
    print(f"\nprepare_features() matches the table for {sample_name}: {same}")

    # Save the finalized feature table to the designated output path
    df.to_csv(OUTPUT_PATH, index=False)
    print("\nFinal feature table:", df.shape)
    print("Saved to", OUTPUT_PATH)


if __name__ == "__main__":
    main()
