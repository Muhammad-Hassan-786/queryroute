"""Shared evaluation, confusion-matrix plotting, and results-table helpers."""

from __future__ import annotations

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"


def compute_metrics(y_true: pd.Series | np.ndarray, y_pred: pd.Series | np.ndarray) -> dict[str, float]:
    """Compute standard multi-class classification metrics."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
    }


def save_detailed_evaluation(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    labels: list[str],
    model_slug: str,
    title_prefix: str,
) -> dict[str, float]:
    """Save per-class report, confusion matrix figure, and top confused pairs."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    metrics = compute_metrics(y_true, y_pred)

    # Per-class precision, recall, f1, support
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        output_dict=True,
        zero_division=0,
    )
    per_class_rows = [
        {
            "intent": label,
            "precision": round(report_dict[label]["precision"], 4),
            "recall": round(report_dict[label]["recall"], 4),
            "f1_score": round(report_dict[label]["f1-score"], 4),
            "support": int(report_dict[label]["support"]),
        }
        for label in labels
    ]
    per_class_df = pd.DataFrame(per_class_rows).sort_values("f1_score", ascending=True)
    per_class_df.to_csv(REPORT_DIR / f"{model_slug}_per_class.csv", index=False)

    # Confusion matrix & top confused intent pairs
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_no_diag = cm.copy()
    np.fill_diagonal(cm_no_diag, 0)

    confused_pairs = []
    rows_idx, cols_idx = np.where(cm_no_diag > 0)
    for r, c in zip(rows_idx, cols_idx):
        confused_pairs.append(
            {
                "true_intent": labels[r],
                "predicted_intent": labels[c],
                "count": int(cm_no_diag[r, c]),
            }
        )
    confused_df = (
        pd.DataFrame(confused_pairs)
        .sort_values("count", ascending=False)
        .head(20)
        .reset_index(drop=True)
    )
    confused_df.to_csv(REPORT_DIR / f"{model_slug}_confused_pairs.csv", index=False)

    # Plot 77x77 normalized confusion matrix heatmap
    row_sums = cm.sum(axis=1, keepdims=True)
    cm_norm = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0)

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(cm_norm, cmap="Blues", xticklabels=False, yticklabels=False, cbar=True, ax=ax)
    ax.set_title(
        f"{title_prefix} — Normalized Confusion Matrix (77 Intents)\n"
        f"Accuracy={metrics['accuracy']:.4f}, Macro-F1={metrics['macro_f1']:.4f}",
        fontsize=13,
    )
    ax.set_xlabel("Predicted Intent Index (0-76)")
    ax.set_ylabel("True Intent Index (0-76)")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / f"{model_slug}_confusion_matrix.png", dpi=180)
    plt.close(fig)

    return metrics


def _df_to_markdown(df: pd.DataFrame) -> str:
    """Render a DataFrame as a GitHub-flavored Markdown table without extra deps."""
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def upsert_comparison_row(row: dict[str, object]) -> pd.DataFrame:
    """Insert or update a model row in report/model_comparison.csv and .md."""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = REPORT_DIR / "model_comparison.csv"
    md_path = REPORT_DIR / "model_comparison.md"

    if csv_path.exists():
        df = pd.read_csv(csv_path)
        mask = (df["model"] == row["model"]) & (df["split"] == row["split"])
        df = df[~mask]
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])

    df = df.sort_values(["split", "macro_f1"], ascending=[True, False]).reset_index(drop=True)
    df.to_csv(csv_path, index=False)
    md_path.write_text("# Model Comparison\n\n" + _df_to_markdown(df) + "\n", encoding="utf-8")
    return df
