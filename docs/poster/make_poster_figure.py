#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Hinger Project
Coursework 001 for: CMP-7058A Artificial Intelligence

Creates the results figure of the academic poster (Task 9) from the saved Task 7 results

@author: D07 (100440269, 100429050, 100423557, and 100541060)
@date:   03/12/2026
"""

"""
Reads data/training_results/model_comparison.csv (written by
supervised_learning_model/training_and_optimisation.py) and draws Figure 3 of
the poster with poster-sized text. Run from the project folder:
    python docs/poster/make_poster_figure.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

BASE = Path(__file__).resolve().parent.parent.parent
RESULTS = BASE / "data" / "training_results" / "model_comparison.csv"
OUTPUT = Path(__file__).resolve().parent / "fig3_model_comparison.png"
SERIES = [("default_cv_macro_f1", "Default settings (5-fold CV)", "#9dc8f7"),
          ("best_cv_macro_f1", "Tuned settings (5-fold CV)", "#257de0"),
          ("test_macro_f1", "Held-out test set", "#f47230")]


def main():
    table = pd.read_csv(RESULTS)
    fig = Figure(figsize=(11.0, 5.6), layout="constrained")
    ax = fig.subplots()
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e3e3e3", linewidth=1)
    ax.set_axisbelow(True)
    x = np.arange(len(table))
    width = 0.27
    for i, (column, label, colour) in enumerate(SERIES):
        bars = ax.bar(x + (i - 1) * width, table[column], width * 0.92, color=colour, label=label)
        for bar in bars:
            ax.annotate(f"{bar.get_height():.3f}", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                        xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=13)
    ax.set_xticks(x, table["classifier"], fontsize=18)
    ax.tick_params(axis="y", labelsize=15)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Macro F1", fontsize=18)
    ax.legend(frameon=False, fontsize=15, ncols=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.savefig(OUTPUT, dpi=200, facecolor="white")
    print("Saved", OUTPUT.relative_to(BASE))


if __name__ == "__main__":
    main()
