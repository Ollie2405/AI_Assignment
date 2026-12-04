#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Includes data cleaning for Task 6

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   21/10/2026
"""

"""
Load the raw MediaPipe landmark table and remove failed detections and
duplicate landmark rows. Produces asl_landmarks_step1.csv (input of preprocess.py).
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# File paths
BASE = Path(__file__).resolve().parent.parent
CSV_PATH = BASE / "data" / "landmarks" / "asl_landmarks.csv"
OUTPUT_PATH = BASE / "data" / "landmarks" / "asl_landmarks_step1.csv"
FIG_DIR = BASE / "data" / "preprocessing_figures"

# Main method
def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    df = pd.read_csv(CSV_PATH)
    print("Loaded table (rows, columns):", df.shape)

    # Remove images for which MediaPipe did not detect a hand.
    failed = df[df["detection_status"] == "failed"]
    print("\nFailed detections removed:", len(failed))
    for name in failed["filename"]:
        print("   ", name)
    
    # Set df to detected images, resetting index and discarding old index
    df = df[df["detection_status"] == "success"].reset_index(drop=True)
    print("After removing failed detections:", df.shape)

    # Describe class balance and raw landmark ranges.
    feature_cols = [
        # Iteratre through columns
        # Validates coordinate digits i.e., x1, y12 etc.
        column for column in df.columns
        if column[0] in "xyz" and column[1:].isdigit()
    ]
    # Lists the coordinates
    print("\nNumber of landmark coordinates:", len(feature_cols))

    # Class analysis of dataframe
    counts = df["label"].value_counts().sort_index()
    print("\nImages per letter:")
    print(counts.to_string())
    print("Smallest class:", counts.min(), " Largest class:", counts.max())

    # Class distribution for ASL letters
    plt.figure(figsize=(12, 4))
    plt.bar(counts.index, counts.values)
    plt.title("Images per ASL letter (after removing failed detections)")
    plt.xlabel("Letter")
    plt.ylabel("Images")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "class_distribution.png", dpi=120)
    plt.close()

    print("\nRange of raw landmark values:")
    # Loops through coordinates
    for axis in "xyz":
        # Filter for particular axis
        cols = [column for column in feature_cols if column[0] == axis]
        # Extract to array
        values = df[cols].values
        # Print min coord max coord and the mean
        print(
            f"  {axis}: min {values.min():.3f} "
            f"max {values.max():.3f} mean {values.mean():.3f}"
        )

    # Identical landmark rows represent duplicate photos.
    duplicates = df[df.duplicated(subset=feature_cols, keep="first")]
    print("\nDuplicate rows removed:", len(duplicates))
    for name in duplicates["filename"]:
        print("   ", name)

    # Final dataframe
    df = df.drop_duplicates(
        subset=feature_cols, keep="first"
    ).reset_index(drop=True)

    # Produce cleaned data
    print("After removing duplicates:", df.shape)
    df.to_csv(OUTPUT_PATH, index=False)
    print(f"\nSaved {len(df)} rows to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
