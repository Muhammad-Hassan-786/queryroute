"""Train and evaluate Phase 3 sentence-embedding classifiers on BANKING77."""

from __future__ import annotations

import json
import time
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from eval_utils import compute_metrics, save_detailed_evaluation, upsert_comparison_row

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def encode_and_cache(
    texts: list[str],
    cache_path: Path,
    encoder: SentenceTransformer,
    split_name: str,
) -> np.ndarray:
    """Encode texts once with L2-normalized MiniLM embeddings and cache as .npy."""
    if cache_path.exists():
        emb = np.load(cache_path)
        if emb.shape[0] == len(texts):
            print(f"[cache] Loaded {split_name} embeddings {emb.shape} from {cache_path.name}", flush=True)
            return emb

    t0 = time.perf_counter()
    print(f"[encode] Encoding {len(texts)} {split_name} queries with {EMBEDDING_MODEL_NAME}...", flush=True)
    emb = encoder.encode(
        texts,
        batch_size=64,
        show_progress_bar=False,
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)
    np.save(cache_path, emb)
    elapsed = round(time.perf_counter() - t0, 2)
    print(f"[saved] {split_name} embeddings {emb.shape} in {elapsed}s -> {cache_path.name}", flush=True)
    return emb


def tune_embedding_models(
    X_train: np.ndarray,
    y_train: pd.Series,
    X_val: np.ndarray,
    y_val: pd.Series,
) -> tuple[pd.DataFrame, LogisticRegression, dict, LinearSVC, dict]:
    """Tune LogisticRegression and LinearSVC on frozen MiniLM embeddings."""
    trials: list[dict] = []

    best_lr = None
    best_lr_cfg: dict = {}
    best_lr_score = (-1.0, -1.0)

    for c_val in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]:
        for cw in [None, "balanced"]:
            t0 = time.perf_counter()
            clf = LogisticRegression(
                C=c_val,
                class_weight=cw,
                max_iter=1000,
                tol=1e-3,
                random_state=42,
            )
            clf.fit(X_train, y_train)
            val_pred = clf.predict(X_val)
            metrics = compute_metrics(y_val, val_pred)
            elapsed = round(time.perf_counter() - t0, 2)

            trial = {
                "family": "MiniLM + LogisticRegression",
                "C": c_val,
                "class_weight": str(cw),
                "fit_time_s": elapsed,
                **metrics,
            }
            trials.append(trial)
            print(f"  MiniLM+LogReg C={c_val}, cw={cw} -> acc={metrics['accuracy']}, f1={metrics['macro_f1']} ({elapsed}s)", flush=True)

            score = (metrics["macro_f1"], metrics["accuracy"])
            if score > best_lr_score:
                best_lr_score = score
                best_lr = clf
                best_lr_cfg = trial

    best_svm = None
    best_svm_cfg: dict = {}
    best_svm_score = (-1.0, -1.0)

    for c_val in [0.25, 0.5, 1.0, 2.0, 5.0]:
        for cw in [None, "balanced"]:
            t0 = time.perf_counter()
            clf = LinearSVC(C=c_val, class_weight=cw, random_state=42)
            clf.fit(X_train, y_train)
            val_pred = clf.predict(X_val)
            metrics = compute_metrics(y_val, val_pred)
            elapsed = round(time.perf_counter() - t0, 2)

            trial = {
                "family": "MiniLM + LinearSVM",
                "C": c_val,
                "class_weight": str(cw),
                "fit_time_s": elapsed,
                **metrics,
            }
            trials.append(trial)
            print(f"  MiniLM+LinearSVM C={c_val}, cw={cw} -> acc={metrics['accuracy']}, f1={metrics['macro_f1']} ({elapsed}s)", flush=True)

            score = (metrics["macro_f1"], metrics["accuracy"])
            if score > best_svm_score:
                best_svm_score = score
                best_svm = clf
                best_svm_cfg = trial

    trials_df = pd.DataFrame(trials).sort_values(["family", "macro_f1", "accuracy"], ascending=[True, False, False])
    return trials_df, best_lr, best_lr_cfg, best_svm, best_svm_cfg


def plot_model_comparison(comp_df: pd.DataFrame) -> None:
    """Save a bar chart comparing validation/test accuracy and macro-F1 across models."""
    val_df = comp_df[comp_df["split"] == "val"].sort_values("macro_f1", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    y_pos = np.arange(len(val_df))
    height = 0.36
    ax.barh(y_pos - height / 2, val_df["accuracy"], height=height, label="Accuracy", color="#2b6cb0")
    ax.barh(y_pos + height / 2, val_df["macro_f1"], height=height, label="Macro-F1", color="#2f855a")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(val_df["model"])
    ax.set_xlim(0.75, 1.0)
    ax.set_title("Validation Performance: TF-IDF Baselines vs. MiniLM Embeddings")
    ax.set_xlabel("Score")
    ax.legend(loc="lower right")
    for idx, row in enumerate(val_df.itertuples(index=False)):
        ax.text(row.accuracy + 0.003, idx - height / 2, f"{row.accuracy:.4f}", va="center", fontsize=8.5)
        ax.text(row.macro_f1 + 0.003, idx + height / 2, f"{row.macro_f1:.4f}", va="center", fontsize=8.5)
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "model_comparison_val.png", dpi=180)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test.csv")
    labels = sorted(train_df["category"].unique().tolist())

    encoder = SentenceTransformer(EMBEDDING_MODEL_NAME)
    X_train = encode_and_cache(train_df["text"].tolist(), PROCESSED_DIR / "emb_minilm_train.npy", encoder, "train")
    X_val = encode_and_cache(val_df["text"].tolist(), PROCESSED_DIR / "emb_minilm_val.npy", encoder, "val")
    X_test = encode_and_cache(test_df["text"].tolist(), PROCESSED_DIR / "emb_minilm_test.npy", encoder, "test")

    trials_df, best_lr, best_lr_cfg, best_svm, best_svm_cfg = tune_embedding_models(
        X_train, train_df["category"], X_val, val_df["category"]
    )
    trials_df.to_csv(REPORT_DIR / "embedding_tuning_results.csv", index=False)

    print("\n=== Best Validation Embedding Models ===")
    print("MiniLM + LogReg:", best_lr_cfg)
    print("MiniLM + LinearSVM:", best_svm_cfg)

    lr_val_pred = best_lr.predict(X_val)
    lr_val_metrics = save_detailed_evaluation(
        val_df["category"],
        lr_val_pred,
        labels,
        model_slug="minilm_logreg_val",
        title_prefix="all-MiniLM-L6-v2 + Logistic Regression (Val)",
    )
    svm_val_pred = best_svm.predict(X_val)
    svm_val_metrics = compute_metrics(val_df["category"], svm_val_pred)

    upsert_comparison_row(
        {
            "model": "all-MiniLM-L6-v2 + LogisticRegression",
            "split": "val",
            "params": f"C={best_lr_cfg['C']}, cw={best_lr_cfg['class_weight']}",
            **lr_val_metrics,
        }
    )
    comp_df = upsert_comparison_row(
        {
            "model": "all-MiniLM-L6-v2 + LinearSVM",
            "split": "val",
            "params": f"C={best_svm_cfg['C']}, cw={best_svm_cfg['class_weight']}",
            **svm_val_metrics,
        }
    )

    # Choose the final model on validation (LogisticRegression provides native probabilities;
    # check whether LinearSVM materially beats it, otherwise prefer LogisticRegression).
    if svm_val_metrics["macro_f1"] > lr_val_metrics["macro_f1"] + 0.005:
        selected_name = "all-MiniLM-L6-v2 + LinearSVM"
        selected_clf = best_svm
        selected_val_metrics = svm_val_metrics
        selected_cfg = best_svm_cfg
    else:
        selected_name = "all-MiniLM-L6-v2 + LogisticRegression"
        selected_clf = best_lr
        selected_val_metrics = lr_val_metrics
        selected_cfg = best_lr_cfg

    print(f"\n[selected] Final model from validation: {selected_name} (val macro_f1={selected_val_metrics['macro_f1']})")

    # Evaluate ONCE on the held-out test set (and compare against best TF-IDF baseline on test)
    test_pred = selected_clf.predict(X_test)
    test_metrics = save_detailed_evaluation(
        test_df["category"],
        test_pred,
        labels,
        model_slug="final_minilm_test",
        title_prefix=f"{selected_name} (Held-Out Test)",
    )

    tfidf_baseline_path = MODELS_DIR / "baseline_tfidf_linearsvm.joblib"
    if tfidf_baseline_path.exists():
        tfidf_svm = joblib.load(tfidf_baseline_path)
        tfidf_test_pred = tfidf_svm.predict(test_df["text"])
        tfidf_test_metrics = compute_metrics(test_df["category"], tfidf_test_pred)
        upsert_comparison_row(
            {
                "model": "TF-IDF (1-2g) + LinearSVM",
                "split": "test",
                "params": "Best Val TF-IDF Baseline",
                **tfidf_test_metrics,
            }
        )

    comp_df = upsert_comparison_row(
        {
            "model": selected_name,
            "split": "test",
            "params": f"C={selected_cfg['C']}, cw={selected_cfg['class_weight']}",
            **test_metrics,
        }
    )

    plot_model_comparison(comp_df)

    # Save final deployable bundle for Streamlit app
    bundle = {
        "model_name": selected_name,
        "embedding_model_name": EMBEDDING_MODEL_NAME,
        "classifier": selected_clf,
        "labels": labels,
        "default_threshold": 0.45,
        "val_metrics": selected_val_metrics,
        "test_metrics": test_metrics,
        "hyperparams": {
            "C": selected_cfg["C"],
            "class_weight": selected_cfg["class_weight"],
        },
    }
    joblib.dump(bundle, MODELS_DIR / "queryroute_final.joblib")
    (REPORT_DIR / "final_model_summary.json").write_text(
        json.dumps(
            {
                "model_name": selected_name,
                "embedding_model_name": EMBEDDING_MODEL_NAME,
                "hyperparams": bundle["hyperparams"],
                "val_metrics": selected_val_metrics,
                "test_metrics": test_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== Full Comparison Table (Val + Test) ===")
    print(comp_df.to_string(index=False))

    confused_test = pd.read_csv(REPORT_DIR / "final_minilm_test_confused_pairs.csv").head(10)
    print("\n=== Top 10 Confused Pairs (Final Model on Test) ===")
    print(confused_test.to_string(index=False))


if __name__ == "__main__":
    main()
