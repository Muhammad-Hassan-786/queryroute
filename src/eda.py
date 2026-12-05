"""Exploratory Data Analysis for BANKING77 processed splits."""

from __future__ import annotations

import json
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
FIGURES_DIR = BASE_DIR / "report" / "figures"
REPORT_DIR = BASE_DIR / "report"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")

    full_train = pd.concat([train_df, val_df], ignore_index=True)

    # Query length statistics
    for name, df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        df["word_count"] = df["text"].str.split().str.len()
        df["char_count"] = df["text"].str.len()

    full_train["word_count"] = full_train["text"].str.split().str.len()
    full_train["char_count"] = full_train["text"].str.len()

    intent_counts_full = full_train["category"].value_counts()
    intent_counts_train = train_df["category"].value_counts()
    intent_counts_val = val_df["category"].value_counts()
    intent_counts_test = test_df["category"].value_counts()

    summary = {
        "split_sizes": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "full_train": int(len(full_train)),
        },
        "num_intents": int(full_train["category"].nunique()),
        "all_intents_sorted": sorted(full_train["category"].unique().tolist()),
        "intent_counts_full_train": {
            "min": int(intent_counts_full.min()),
            "max": int(intent_counts_full.max()),
            "mean": round(float(intent_counts_full.mean()), 2),
            "median": float(intent_counts_full.median()),
            "top_5": intent_counts_full.head(5).to_dict(),
            "bottom_5": intent_counts_full.tail(5).to_dict(),
        },
        "intent_counts_test": {
            "min": int(intent_counts_test.min()),
            "max": int(intent_counts_test.max()),
            "mean": round(float(intent_counts_test.mean()), 2),
        },
        "word_length_full_train": {
            "min": int(full_train["word_count"].min()),
            "max": int(full_train["word_count"].max()),
            "mean": round(float(full_train["word_count"].mean()), 2),
            "median": float(full_train["word_count"].median()),
            "p95": float(full_train["word_count"].quantile(0.95)),
        },
        "char_length_full_train": {
            "min": int(full_train["char_count"].min()),
            "max": int(full_train["char_count"].max()),
            "mean": round(float(full_train["char_count"].mean()), 2),
            "median": float(full_train["char_count"].median()),
            "p95": float(full_train["char_count"].quantile(0.95)),
        },
        "sample_queries": (
            train_df.groupby("category", group_keys=False)
            .apply(lambda g: g.iloc[0]["raw_text"], include_groups=False)
            .head(10)
            .to_dict()
        ),
    }

    (REPORT_DIR / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print key findings
    print("=== BANKING77 EDA SUMMARY ===")
    print(f"Splits: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} | intents={summary['num_intents']}")
    print(
        f"Full-train samples per intent: min={intent_counts_full.min()}, "
        f"max={intent_counts_full.max()}, mean={intent_counts_full.mean():.2f}"
    )
    print(
        f"Split samples per intent -> train: [{intent_counts_train.min()}, {intent_counts_train.max()}], "
        f"val: [{intent_counts_val.min()}, {intent_counts_val.max()}], "
        f"test: [{intent_counts_test.min()}, {intent_counts_test.max()}]"
    )
    print(
        f"Word length (full train): min={summary['word_length_full_train']['min']}, "
        f"median={summary['word_length_full_train']['median']}, "
        f"mean={summary['word_length_full_train']['mean']}, "
        f"p95={summary['word_length_full_train']['p95']}, "
        f"max={summary['word_length_full_train']['max']}"
    )
    print("Top 5 intents:", summary["intent_counts_full_train"]["top_5"])
    print("Bottom 5 intents:", summary["intent_counts_full_train"]["bottom_5"])

    # Plot 1: Class distribution across all 77 intents
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 16))
    ordered_counts = intent_counts_full.sort_values(ascending=True)
    ax.barh(ordered_counts.index, ordered_counts.values, color="#2b6cb0")
    ax.set_title("BANKING77 Full Training Set: Samples per Intent (77 Classes)", fontsize=14, pad=12)
    ax.set_xlabel("Number of Queries", fontsize=11)
    ax.set_ylabel("Intent Label", fontsize=11)
    ax.tick_params(axis="y", labelsize=8)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "class_distribution.png", dpi=180)
    plt.close(fig)

    # Plot 2: Query word-length distribution
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(full_train["word_count"], bins=40, kde=True, color="#2f855a", ax=ax)
    ax.axvline(full_train["word_count"].mean(), color="#c53030", linestyle="--", label=f"Mean ({full_train['word_count'].mean():.1f})")
    ax.axvline(full_train["word_count"].median(), color="#d69e2e", linestyle=":", label=f"Median ({full_train['word_count'].median():.1f})")
    ax.set_title("Query Word Length Distribution (BANKING77 Train+Val)", fontsize=13)
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Number of Queries")
    ax.legend()
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "query_length_distribution.png", dpi=180)
    plt.close(fig)

    print(f"Saved EDA summary to {REPORT_DIR / 'eda_summary.json'} and figures to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
