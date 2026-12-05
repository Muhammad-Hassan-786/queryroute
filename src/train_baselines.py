"""Train and tune Phase 2 TF-IDF baseline models on BANKING77."""

from __future__ import annotations

import time
from pathlib import Path
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from eval_utils import compute_metrics, save_detailed_evaluation, upsert_comparison_row

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"


def _build_pipeline(min_df: int, max_features: int | None, clf: object) -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=min_df,
                    max_features=max_features,
                ),
            ),
            ("clf", clf),
        ]
    )


def run_tuning(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
) -> tuple[pd.DataFrame, Pipeline, dict, Pipeline, dict]:
    """Tune TF-IDF + LogisticRegression and TF-IDF + LinearSVC on validation split."""
    trials: list[dict] = []

    best_lr_cfg: dict = {}
    best_lr_score = (-1.0, -1.0)
    best_svm_cfg: dict = {}
    best_svm_score = (-1.0, -1.0)

    # Fit each TF-IDF vectorizer once and reuse sparse matrices across classifier trials.
    for min_df in [1, 2]:
        for max_features in [15000, None]:
            vec = TfidfVectorizer(
                ngram_range=(1, 2),
                sublinear_tf=True,
                min_df=min_df,
                max_features=max_features,
            )
            X_train = vec.fit_transform(train_df["text"])
            X_val = vec.transform(val_df["text"])
            print(f"[vec] min_df={min_df}, max_features={max_features} -> vocab={X_train.shape[1]}", flush=True)

            for c_val in [1.0, 5.0, 10.0]:
                for cw in [None, "balanced"]:
                    t0 = time.perf_counter()
                    clf = LogisticRegression(
                        C=c_val,
                        class_weight=cw,
                        max_iter=500,
                        tol=1e-3,
                        random_state=42,
                    )
                    clf.fit(X_train, train_df["category"])
                    val_pred = clf.predict(X_val)
                    metrics = compute_metrics(val_df["category"], val_pred)
                    elapsed = round(time.perf_counter() - t0, 2)

                    trial = {
                        "family": "TF-IDF + LogisticRegression",
                        "min_df": min_df,
                        "max_features": str(max_features),
                        "C": c_val,
                        "class_weight": str(cw),
                        "fit_time_s": elapsed,
                        **metrics,
                    }
                    trials.append(trial)
                    print(f"  LogReg C={c_val}, cw={cw} -> acc={metrics['accuracy']}, f1={metrics['macro_f1']} ({elapsed}s)", flush=True)

                    score = (metrics["macro_f1"], metrics["accuracy"])
                    if score > best_lr_score:
                        best_lr_score = score
                        best_lr_cfg = trial

            for c_val in [0.25, 0.5, 1.0, 2.0]:
                for cw in [None, "balanced"]:
                    t0 = time.perf_counter()
                    clf = LinearSVC(
                        C=c_val,
                        class_weight=cw,
                        random_state=42,
                    )
                    clf.fit(X_train, train_df["category"])
                    val_pred = clf.predict(X_val)
                    metrics = compute_metrics(val_df["category"], val_pred)
                    elapsed = round(time.perf_counter() - t0, 2)

                    trial = {
                        "family": "TF-IDF + LinearSVM",
                        "min_df": min_df,
                        "max_features": str(max_features),
                        "C": c_val,
                        "class_weight": str(cw),
                        "fit_time_s": elapsed,
                        **metrics,
                    }
                    trials.append(trial)
                    print(f"  LinearSVM C={c_val}, cw={cw} -> acc={metrics['accuracy']}, f1={metrics['macro_f1']} ({elapsed}s)", flush=True)

                    score = (metrics["macro_f1"], metrics["accuracy"])
                    if score > best_svm_score:
                        best_svm_score = score
                        best_svm_cfg = trial

    # Refit end-to-end Pipelines for the best configurations
    best_lr_max_feat = None if best_lr_cfg["max_features"] == "None" else int(best_lr_cfg["max_features"])
    best_lr_cw = None if best_lr_cfg["class_weight"] == "None" else best_lr_cfg["class_weight"]
    best_lr_pipe = _build_pipeline(
        best_lr_cfg["min_df"],
        best_lr_max_feat,
        LogisticRegression(C=best_lr_cfg["C"], class_weight=best_lr_cw, max_iter=500, tol=1e-3, random_state=42),
    )
    best_lr_pipe.fit(train_df["text"], train_df["category"])

    best_svm_max_feat = None if best_svm_cfg["max_features"] == "None" else int(best_svm_cfg["max_features"])
    best_svm_cw = None if best_svm_cfg["class_weight"] == "None" else best_svm_cfg["class_weight"]
    best_svm_pipe = _build_pipeline(
        best_svm_cfg["min_df"],
        best_svm_max_feat,
        LinearSVC(C=best_svm_cfg["C"], class_weight=best_svm_cw, random_state=42),
    )
    best_svm_pipe.fit(train_df["text"], train_df["category"])

    trials_df = pd.DataFrame(trials).sort_values(["family", "macro_f1", "accuracy"], ascending=[True, False, False])
    return trials_df, best_lr_pipe, best_lr_cfg, best_svm_pipe, best_svm_cfg


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    val_df = pd.read_csv(PROCESSED_DIR / "val.csv")
    labels = sorted(train_df["category"].unique().tolist())

    print(f"Loaded train={len(train_df)}, val={len(val_df)}, classes={len(labels)}", flush=True)
    trials_df, best_lr_pipe, best_lr_cfg, best_svm_pipe, best_svm_cfg = run_tuning(train_df, val_df)
    trials_df.to_csv(REPORT_DIR / "baseline_tuning_results.csv", index=False)

    print("\n=== Best Validation Baselines ===")
    print("LogReg:", best_lr_cfg)
    print("LinearSVM:", best_svm_cfg)

    lr_val_pred = best_lr_pipe.predict(val_df["text"])
    lr_metrics = save_detailed_evaluation(
        val_df["category"],
        lr_val_pred,
        labels,
        model_slug="baseline_tfidf_logreg",
        title_prefix="TF-IDF + Logistic Regression (Val)",
    )
    joblib.dump(best_lr_pipe, MODELS_DIR / "baseline_tfidf_logreg.joblib")

    svm_val_pred = best_svm_pipe.predict(val_df["text"])
    svm_metrics = save_detailed_evaluation(
        val_df["category"],
        svm_val_pred,
        labels,
        model_slug="baseline_tfidf_linearsvm",
        title_prefix="TF-IDF + Linear SVM (Val)",
    )
    joblib.dump(best_svm_pipe, MODELS_DIR / "baseline_tfidf_linearsvm.joblib")

    # Calibrated LinearSVM variant so probability confidence is available if needed
    best_svm_max_feat = None if best_svm_cfg["max_features"] == "None" else int(best_svm_cfg["max_features"])
    best_svm_cw = None if best_svm_cfg["class_weight"] == "None" else best_svm_cfg["class_weight"]
    cal_svm_pipe = _build_pipeline(
        best_svm_cfg["min_df"],
        best_svm_max_feat,
        CalibratedClassifierCV(
            estimator=LinearSVC(C=best_svm_cfg["C"], class_weight=best_svm_cw, random_state=42),
            cv=3,
            method="sigmoid",
        ),
    )
    cal_svm_pipe.fit(train_df["text"], train_df["category"])
    cal_svm_pred = cal_svm_pipe.predict(val_df["text"])
    cal_svm_metrics = compute_metrics(val_df["category"], cal_svm_pred)

    upsert_comparison_row(
        {
            "model": "TF-IDF (1-2g) + LogisticRegression",
            "split": "val",
            "params": f"C={best_lr_cfg['C']}, cw={best_lr_cfg['class_weight']}, min_df={best_lr_cfg['min_df']}, max_feat={best_lr_cfg['max_features']}",
            **lr_metrics,
        }
    )
    upsert_comparison_row(
        {
            "model": "TF-IDF (1-2g) + LinearSVM",
            "split": "val",
            "params": f"C={best_svm_cfg['C']}, cw={best_svm_cfg['class_weight']}, min_df={best_svm_cfg['min_df']}, max_feat={best_svm_cfg['max_features']}",
            **svm_metrics,
        }
    )
    comp_df = upsert_comparison_row(
        {
            "model": "TF-IDF (1-2g) + LinearSVM (Calibrated)",
            "split": "val",
            "params": f"C={best_svm_cfg['C']}, cw={best_svm_cfg['class_weight']}, cv=3 sigmoid",
            **cal_svm_metrics,
        }
    )

    print("\n=== Validation Comparison Table ===")
    print(comp_df.to_string(index=False))

    best_slug = "baseline_tfidf_linearsvm" if svm_metrics["macro_f1"] >= lr_metrics["macro_f1"] else "baseline_tfidf_logreg"
    confused = pd.read_csv(REPORT_DIR / f"{best_slug}_confused_pairs.csv").head(10)
    print(f"\n=== Top 10 Confused Pairs ({best_slug}) ===")
    print(confused.to_string(index=False))


if __name__ == "__main__":
    main()
