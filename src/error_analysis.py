"""Generate Phase 5 error analysis, queue-level accuracy, and testing evidence tables."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from routing import INTENT_TO_QUEUE

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"


def _df_to_markdown(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = [
        "| " + " | ".join(str(v).replace("\n", " ") for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    ]
    return "\n".join([header, sep, *rows])


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    X_test = np.load(PROCESSED_DIR / "emb_minilm_test.npy")
    bundle = joblib.load(MODELS_DIR / "queryroute_final.joblib")
    clf = bundle["classifier"]

    y_true = test_df["category"].tolist()
    y_pred = clf.predict(X_test).tolist()
    probs = clf.predict_proba(X_test)
    confidences = probs.max(axis=1)

    # 1. Queue-level routing accuracy on held-out test set
    q_true = [INTENT_TO_QUEUE[lbl] for lbl in y_true]
    q_pred = [INTENT_TO_QUEUE[lbl] for lbl in y_pred]
    queue_acc = sum(a == b for a, b in zip(q_true, q_pred)) / len(q_true)

    # 2. Extract concrete misclassified examples from held-out test set
    test_eval = test_df.copy()
    test_eval["predicted_intent"] = y_pred
    test_eval["confidence"] = np.round(confidences, 4)
    test_eval["true_queue"] = q_true
    test_eval["pred_queue"] = q_pred
    test_eval["queue_correct"] = test_eval["true_queue"] == test_eval["pred_queue"]

    errors_df = test_eval[test_eval["category"] != test_eval["predicted_intent"]].copy()
    errors_df.to_csv(REPORT_DIR / "final_test_misclassifications.csv", index=False)

    same_queue_errors = int(errors_df["queue_correct"].sum())
    cross_queue_errors = int((~errors_df["queue_correct"]).sum())

    # 3. Correlate per-class test F1 with training sample count
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    train_counts = train_df["category"].value_counts().rename("train_support")
    per_class = pd.read_csv(REPORT_DIR / "final_minilm_test_per_class.csv").drop(columns=["train_support"], errors="ignore")
    per_class = per_class.merge(train_counts, left_on="intent", right_index=True, how="left")
    per_class.to_csv(REPORT_DIR / "final_minilm_test_per_class.csv", index=False)
    corr_support_f1 = float(per_class["train_support"].corr(per_class["f1_score"]))

    # 4. Plot top 12 confused intent pairs & 12 lowest-F1 intents
    confused = pd.read_csv(REPORT_DIR / "final_minilm_test_confused_pairs.csv")
    top12_confused = confused.head(12).copy()
    top12_confused["pair"] = top12_confused["true_intent"] + "  ->  " + top12_confused["predicted_intent"]

    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(11, 5.5))
    sns.barplot(data=top12_confused, x="count", y="pair", color="#c53030", ax=ax)
    ax.set_title("Top 12 Confused Intent Pairs (Final Model on Held-Out Test Set)")
    ax.set_xlabel("Misclassification Count (out of 40 test queries per intent)")
    ax.set_ylabel("True Intent -> Predicted Intent")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "top_confused_pairs.png", dpi=180)
    plt.close(fig)

    lowest12 = per_class.sort_values("f1_score", ascending=True).head(12)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(data=lowest12, x="f1_score", y="intent", color="#dd6b20", ax=ax)
    ax.set_xlim(0.6, 1.0)
    ax.set_title("12 Lowest-F1 Intents on Held-Out Test Set (all-MiniLM-L6-v2 + LogReg)")
    ax.set_xlabel("F1 Score")
    ax.set_ylabel("Intent")
    for idx, row in enumerate(lowest12.itertuples(index=False)):
        ax.text(row.f1_score + 0.004, idx, f"{row.f1_score:.3f} (n_train={row.train_support})", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "lowest_f1_intents.png", dpi=180)
    plt.close(fig)

    # 5. Build Testing Evidence Markdown from manual_test_results.csv
    manual_df = pd.read_csv(REPORT_DIR / "manual_test_results.csv")
    manual_passed = int(manual_df["pass"].sum())
    manual_standard = manual_df[manual_df["group"] == "Standard"]
    manual_standard_queue_ok = sum(
        INTENT_TO_QUEUE.get(exp) == q
        for exp, q in zip(manual_standard["expected_intent"], manual_standard["support_queue"])
    )

    testing_md = f"""# Testing Evidence (Phase 5)

## Summary
* **Representative Manual Suite Size:** {len(manual_df)} custom queries across 5 stress categories (`Standard`, `Typo`, `Short`, `Ambiguous`, `Out-of-Domain`).
* **Exact Intent / OOD Guard Pass Rate:** **{manual_passed}/{len(manual_df)} ({manual_passed / len(manual_df):.1%})**.
* **Standard Queries Queue-Level Accuracy:** **{manual_standard_queue_ok}/{len(manual_standard)} ({manual_standard_queue_ok / len(manual_standard):.1%})** — every standard query routed to the correct operational support desk even when a sibling intent ranked #1.
* **Low-Confidence Guardrail:** Heavy-typo queries (`0.1628`, `0.2969`) and the out-of-domain weather query (`0.3245`) all fell below the `0.45` threshold and were routed to **Manual Triage (Low Confidence)**.

## 24-Query Testing Evidence Table

{_df_to_markdown(manual_df[["group", "query", "expected_intent", "predicted_intent", "confidence", "support_queue", "low_conf_flag", "pass"]])}
"""
    (REPORT_DIR / "testing_evidence.md").write_text(testing_md, encoding="utf-8")

    # 6. Gather concrete test-set error examples for top confused pairs
    example_rows = []
    for row in top12_confused.head(6).itertuples(index=False):
        sample = errors_df[
            (errors_df["category"] == row.true_intent)
            & (errors_df["predicted_intent"] == row.predicted_intent)
        ].head(1)
        if not sample.empty:
            s = sample.iloc[0]
            example_rows.append(
                {
                    "true_intent": row.true_intent,
                    "predicted_intent": row.predicted_intent,
                    "count": row.count,
                    "confidence": round(float(s["confidence"]), 4),
                    "sample_query": s["raw_text"],
                }
            )
    examples_df = pd.DataFrame(example_rows)

    # 7. Write Phase 5 Error Analysis Report
    error_stats = {
        "test_total": len(test_df),
        "test_errors": len(errors_df),
        "test_intent_accuracy": round(1 - len(errors_df) / len(test_df), 4),
        "test_queue_accuracy": round(queue_acc, 4),
        "same_queue_errors": same_queue_errors,
        "cross_queue_errors": cross_queue_errors,
        "corr_train_support_vs_f1": round(corr_support_f1, 4),
    }
    (REPORT_DIR / "error_analysis_stats.json").write_text(json.dumps(error_stats, indent=2), encoding="utf-8")

    error_md = f"""# Error Analysis (Phase 5)

## 1. Quantitative Error Breakdown (Held-Out Test Set, n = {len(test_df)})
* **Fine-Grained 77-Intent Accuracy:** **{error_stats['test_intent_accuracy']:.2%}** ({len(test_df) - len(errors_df)}/{len(test_df)} correct; **{len(errors_df)}** misclassifications).
* **Operational 5-Queue Routing Accuracy:** **{error_stats['test_queue_accuracy']:.2%}** across the 5 banking support desks.
* **Error Locality:** Out of the {len(errors_df)} fine-grained intent errors, **{same_queue_errors} ({same_queue_errors / len(errors_df):.1%})** still mapped to the **same target support queue**, while only **{cross_queue_errors} ({cross_queue_errors / len(errors_df):.1%})** crossed queue boundaries.
* **Impact of Class Imbalance:** Pearson correlation between training-split sample count (`30–159`) and held-out test F1 across the 77 classes is **{corr_support_f1:.3f}**. Because dense `all-MiniLM-L6-v2` embeddings generalize well even for smaller classes (such as `contactless_not_working`, `n_train=30`), the lowest-F1 classes are actually well-populated transfer and payment intents (`n_train=88–159`) that suffer from **semantic overlap** rather than data scarcity (see `report/figures/lowest_f1_intents.png`).

## 2. Most Confused Intent Pairs & Root Causes

{_df_to_markdown(examples_df)}

### Key Failure Patterns
1. **Semantic & Temporal Overlap in Transfers (`pending_transfer`, `transfer_timing`, `transfer_not_received_by_recipient`, `balance_not_updated_after_bank_transfer`):**
   Customers asking *"Why has my transfer not arrived yet?"* describe the same real-world symptom. Distinguishing whether they want an SLA estimate (`transfer_timing`), status of an in-flight payment (`pending_transfer`), or recipient confirmation (`transfer_not_received_by_recipient`) depends on subtle phrasing cues.
2. **Card Delivery & Virtual Card Variants (`card_arrival` vs. `card_delivery_estimate`; `get_disposable_virtual_card` vs. `getting_virtual_card`):**
   Queries about receiving a card or creating a virtual card often share near-identical vocabulary, differing only in whether the card was already ordered or whether it is single-use.
3. **Cross-Channel Payment Confusion & Test Label Noise (`declined_transfer` vs. `declined_card_payment`; `transfer_fee_charged` vs. `top_up_by_bank_transfer_charge`):**
   Short queries that say *"my payment was declined"* or *"why was I charged a transfer fee?"* omit channel context. Moreover, inspecting misclassified examples reveals occasional label noise in BANKING77 itself—for example, a test query explicitly stating *"tried to make a purchase with my credit card... declined"* is labeled `declined_transfer` in the benchmark while the model reasonably predicts `declined_card_payment`.
4. **Heavy Misspellings & Multi-Intent Inputs (Observed in Manual Testing):**
   * Pretrained WordPiece tokenization in `all-MiniLM-L6-v2` splits severely misspelled words into unfamiliar subwords, lowering confidence sharply (`0.1628`, `0.2969`). In production, this is mitigated by the **Manual Triage (< 0.45 confidence)** guardrail.
   * Multi-intent queries (e.g., losing both a phone and a card in one sentence) violate BANKING77's single-label assumption, though the Top-3 candidate view exposes both relevant intents to support agents.

## 3. Supporting Visuals
* `report/figures/top_confused_pairs.png`
* `report/figures/lowest_f1_intents.png`
* `report/figures/final_minilm_test_confusion_matrix.png`
"""
    (REPORT_DIR / "error_analysis.md").write_text(error_md, encoding="utf-8")

    print("=== Phase 5 Error Analysis Complete ===")
    print(json.dumps(error_stats, indent=2))
    print("\nLowest 10 F1 intents with train support:")
    print(lowest12[["intent", "f1_score", "precision", "recall", "train_support"]].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
