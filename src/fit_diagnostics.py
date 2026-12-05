"""Overfitting / underfitting diagnostics for the QueryRoute classifier.

Answers one question with evidence: does the model fit its training data too closely
(overfitting, high variance), fail to fit even the training data (underfitting, high bias),
or sit in a healthy middle?

Checks performed
  1. Train vs validation vs test accuracy / macro-F1 (the generalisation gap).
  2. Confidence vs accuracy per split (an overfit model is far more confident than correct).
  3. Stratified 5-fold cross-validation on the training split (is the score stable?).
  4. Learning curve (train / validation score as the training set grows).
  5. Regularisation sweep over C (low C -> underfit side, high C -> overfit side).
  6. Per-intent train-vs-validation recall gap.

Usage (run from the project root):
    python src/fit_diagnostics.py                  # final model: MiniLM embeddings + LogReg
    python src/fit_diagnostics.py --backend tfidf  # TF-IDF + LinearSVM baseline, no encoder needed
    python src/fit_diagnostics.py --quick          # skip cross-validation, smaller sweeps

The test split is only *reported* here (never used to choose anything).
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from eval_utils import _df_to_markdown

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Rule-of-thumb thresholds for the automatic verdict (documented in the output report).
UNDERFIT_TRAIN_ACC = 0.85   # cannot even fit its own training data
GAP_SMALL = 0.03            # train - val gap up to this is "small"
GAP_LARGE = 0.08            # above this is "large"
C_GRID = {
    "minilm": [0.05, 0.1, 0.5, 1, 2, 5, 10, 20, 50, 100],
    "tfidf": [0.01, 0.05, 0.1, 0.5, 1, 2, 5, 10],
}
LEARNING_FRACTIONS = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


# ----------------------------------------------------------------------------- data / models
def load_data(backend: str):
    """Return (X_train, X_val, X_test, y_train, y_val, y_test). X is text for tfidf, vectors for minilm."""
    tr = pd.read_csv(PROCESSED_DIR / "train.csv")
    va = pd.read_csv(PROCESSED_DIR / "val.csv")
    te = pd.read_csv(PROCESSED_DIR / "test.csv")
    y = (tr["category"].to_numpy(), va["category"].to_numpy(), te["category"].to_numpy())

    if backend == "tfidf":
        return tr["text"].to_numpy(), va["text"].to_numpy(), te["text"].to_numpy(), *y

    from sentence_transformers import SentenceTransformer  # imported lazily: not needed for tfidf

    encoder = None
    feats = []
    for name, df in (("train", tr), ("val", va), ("test", te)):
        cache = PROCESSED_DIR / f"emb_minilm_{name}.npy"
        if cache.exists() and np.load(cache).shape[0] == len(df):
            feats.append(np.load(cache))
            continue
        encoder = encoder or SentenceTransformer(EMBEDDING_MODEL_NAME)
        print(f"[encode] {name}: {len(df)} queries")
        emb = encoder.encode(df["text"].tolist(), batch_size=64, show_progress_bar=False,
                             normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)
        np.save(cache, emb)
        feats.append(emb)
    return feats[0], feats[1], feats[2], *y


def default_c(backend: str) -> float:
    """C used by the shipped model, so the diagnosis is about the model actually deployed."""
    if backend == "minilm":
        bundle = MODELS_DIR / "queryroute_final.joblib"
        if bundle.exists():
            return float(joblib.load(bundle)["hyperparams"]["C"])
        return 20.0
    return 1.0


def make_model(backend: str, c: float):
    if backend == "minilm":
        return LogisticRegression(C=c, max_iter=1000, tol=1e-3, random_state=42)
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
        ("clf", LinearSVC(C=c, random_state=42)),
    ])


def confidence(model, X) -> np.ndarray | None:
    """Max class probability, or None for margin-only models (LinearSVC margins are not probabilities)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X).max(axis=1)
    return None


def score(y_true, y_pred) -> tuple[float, float]:
    return (float(accuracy_score(y_true, y_pred)),
            float(f1_score(y_true, y_pred, average="macro", zero_division=0)))


# ----------------------------------------------------------------------------- the checks
def split_report(model, data) -> pd.DataFrame:
    Xtr, Xva, Xte, ytr, yva, yte = data
    rows = []
    for name, X, y in (("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)):
        pred = model.predict(X)
        acc, f1 = score(y, pred)
        conf = confidence(model, X)
        conf = None if conf is None else float(conf.mean())
        rows.append({"split": name, "n": len(y), "accuracy": round(acc, 4), "macro_f1": round(f1, 4),
                     "mean_confidence": "n/a" if conf is None else round(conf, 4),
                     "confidence_minus_accuracy": "n/a" if conf is None else round(conf - acc, 4)})
    return pd.DataFrame(rows)


def cross_validation(backend: str, c: float, Xtr, ytr) -> dict:
    accs = []
    for fit_idx, val_idx in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, ytr):
        m = make_model(backend, c).fit(Xtr[fit_idx], ytr[fit_idx])
        accs.append(accuracy_score(ytr[val_idx], m.predict(Xtr[val_idx])))
    return {"fold_accuracies": [round(a, 4) for a in accs],
            "mean": round(float(np.mean(accs)), 4), "std": round(float(np.std(accs)), 4)}


def learning_curve(backend: str, c: float, data) -> pd.DataFrame:
    Xtr, Xva, _, ytr, yva, _ = data
    rows = []
    for frac in LEARNING_FRACTIONS:
        if frac < 1.0:
            idx, _ = train_test_split(np.arange(len(ytr)), train_size=frac, stratify=ytr, random_state=42)
        else:
            idx = np.arange(len(ytr))
        m = make_model(backend, c).fit(Xtr[idx], ytr[idx])
        rows.append({"train_fraction": frac, "train_size": len(idx),
                     "train_accuracy": round(accuracy_score(ytr[idx], m.predict(Xtr[idx])), 4),
                     "val_accuracy": round(accuracy_score(yva, m.predict(Xva)), 4)})
    df = pd.DataFrame(rows)
    df["gap"] = (df["train_accuracy"] - df["val_accuracy"]).round(4)
    return df


def regularisation_sweep(backend: str, data) -> pd.DataFrame:
    Xtr, Xva, _, ytr, yva, _ = data
    rows = []
    for c in C_GRID[backend]:
        m = make_model(backend, c).fit(Xtr, ytr)
        tr_acc = accuracy_score(ytr, m.predict(Xtr))
        va_acc = accuracy_score(yva, m.predict(Xva))
        rows.append({"C": c, "train_accuracy": round(tr_acc, 4), "val_accuracy": round(va_acc, 4),
                     "gap": round(tr_acc - va_acc, 4)})
    return pd.DataFrame(rows)


def per_intent_gap(model, data) -> pd.DataFrame:
    Xtr, Xva, _, ytr, yva, _ = data
    ptr, pva = model.predict(Xtr), model.predict(Xva)
    rows = []
    for intent in sorted(set(ytr)):
        tr_rec = float((ptr[ytr == intent] == intent).mean())
        va_rec = float((pva[yva == intent] == intent).mean())
        rows.append({"intent": intent, "train_recall": round(tr_rec, 3), "val_recall": round(va_rec, 3),
                     "gap": round(tr_rec - va_rec, 3), "train_n": int((ytr == intent).sum()),
                     "val_n": int((yva == intent).sum())})
    return pd.DataFrame(rows).sort_values("gap", ascending=False).reset_index(drop=True)


# ----------------------------------------------------------------------------- verdict
def build_verdict(splits: pd.DataFrame, lc: pd.DataFrame, sweep: pd.DataFrame, c: float) -> dict:
    s = splits.set_index("split")
    train_acc, val_acc, test_acc = s.loc["train", "accuracy"], s.loc["val", "accuracy"], s.loc["test", "accuracy"]
    gap = round(train_acc - val_acc, 4)
    notes = []

    if train_acc < UNDERFIT_TRAIN_ACC:
        label = "UNDERFITTING (high bias)"
        notes.append(f"Training accuracy {train_acc:.1%} is below {UNDERFIT_TRAIN_ACC:.0%}: the model cannot even "
                     "fit the data it was trained on. Use richer features, less regularisation (larger C) or a more "
                     "flexible model.")
    elif gap > GAP_LARGE:
        label = "OVERFITTING (high variance), large gap"
        notes.append(f"Train-validation gap is {gap:.1%} (> {GAP_LARGE:.0%}). The model memorises training wording.")
    elif gap > GAP_SMALL:
        label = "MILD OVERFITTING, acceptable"
        notes.append(f"Train-validation gap is {gap:.1%} (between {GAP_SMALL:.0%} and {GAP_LARGE:.0%}). Training data is "
                     "fit almost perfectly while unseen data is a few points lower, which is common for a 77-class text "
                     "task with ~110 examples per class. Not a failure, but worth reporting honestly.")
    else:
        label = "GOOD FIT"
        notes.append(f"Train-validation gap is only {gap:.1%} and training accuracy is {train_acc:.1%}.")

    val_test = round(val_acc - test_acc, 4)
    notes.append(f"Validation-to-test difference is {val_test:+.1%}: "
                 + ("the tuning did not overfit the validation split." if abs(val_test) <= 0.02
                    else "larger than 2 points, so the validation split may have been over-tuned."))

    # Is more data likely to help?  Look at the last learning-curve step.
    last, prev = lc.iloc[-1], lc.iloc[-2]
    val_gain = round(last["val_accuracy"] - prev["val_accuracy"], 4)
    if val_gain > 0.005:
        notes.append(f"Learning curve: validation accuracy still rose {val_gain:+.1%} for the last "
                     f"{int((last['train_fraction'] - prev['train_fraction']) * 100)}% of data, so more training data would "
                     "probably help (variance-limited).")
    else:
        notes.append(f"Learning curve: validation accuracy gained only {val_gain:+.1%} at the last step, so it has mostly "
                     "plateaued; more of the same data will add little (limited by features / label overlap).")

    # Could stronger regularisation give the same validation accuracy with a smaller gap?
    best_val = sweep["val_accuracy"].max()
    cand = sweep[sweep["val_accuracy"] >= best_val - 0.005].sort_values("gap")
    if len(cand) and float(cand.iloc[0]["C"]) != float(c) and float(cand.iloc[0]["gap"]) < gap - 0.005:
        r = cand.iloc[0]
        notes.append(f"Regularisation: C={r['C']:g} reaches val {r['val_accuracy']:.1%} (within 0.5 pt of the best "
                     f"{best_val:.1%}) with a smaller gap of {r['gap']:.1%} (deployed C={c:g}).")
    else:
        notes.append(f"Regularisation: deployed C={c:g} is already at or near the best validation accuracy "
                     f"({best_val:.1%}); changing it would not buy a meaningfully smaller gap.")

    return {"label": label, "train_accuracy": train_acc, "val_accuracy": val_acc, "test_accuracy": test_acc,
            "train_val_gap": gap, "val_test_diff": val_test, "deployed_C": c, "notes": notes}


# ----------------------------------------------------------------------------- plots
def plot_learning_curve(lc: pd.DataFrame, backend: str) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.plot(lc["train_size"], lc["train_accuracy"], "o-", label="Training accuracy", color="#2b6cb0")
    ax.plot(lc["train_size"], lc["val_accuracy"], "s-", label="Validation accuracy", color="#c05621")
    ax.fill_between(lc["train_size"], lc["val_accuracy"], lc["train_accuracy"], alpha=0.12, color="#718096")
    ax.set_xlabel("Number of training queries")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(max(0, lc["val_accuracy"].min() - 0.1), 1.02)
    ax.set_title(f"Learning curve ({backend}): the shaded area is the generalisation gap")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fit_learning_curve_{backend}.png", dpi=180)
    plt.close(fig)


def plot_regularisation(sweep: pd.DataFrame, backend: str, c: float) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.4))
    ax.semilogx(sweep["C"], sweep["train_accuracy"], "o-", label="Training accuracy", color="#2b6cb0")
    ax.semilogx(sweep["C"], sweep["val_accuracy"], "s-", label="Validation accuracy", color="#c05621")
    ax.axvline(c, ls="--", color="#2f855a", label=f"Deployed C = {c:g}")
    ax.set_xlabel("C (larger = weaker regularisation, more flexible model)")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Regularisation sweep ({backend}): left = underfit side, right = overfit side")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"fit_regularisation_{backend}.png", dpi=180)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["minilm", "tfidf"], default="minilm")
    ap.add_argument("--quick", action="store_true", help="skip cross-validation")
    args = ap.parse_args()
    backend = args.backend

    REPORT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)
    t0 = time.perf_counter()
    data = load_data(backend)
    Xtr, _, _, ytr, _, _ = data
    c = default_c(backend)
    print(f"[{backend}] deployed C = {c:g}; fitting main model...", flush=True)

    model = make_model(backend, c).fit(Xtr, ytr)
    splits = split_report(model, data)
    print(splits.to_string(index=False), flush=True)

    cv = None if args.quick else cross_validation(backend, c, Xtr, ytr)
    lc = learning_curve(backend, c, data)
    sweep = regularisation_sweep(backend, data)
    gaps = per_intent_gap(model, data)
    verdict = build_verdict(splits, lc, sweep, c)

    plot_learning_curve(lc, backend)
    plot_regularisation(sweep, backend, c)
    lc.to_csv(REPORT_DIR / f"fit_learning_curve_{backend}.csv", index=False)
    sweep.to_csv(REPORT_DIR / f"fit_regularisation_{backend}.csv", index=False)
    gaps.to_csv(REPORT_DIR / f"fit_per_intent_gap_{backend}.csv", index=False)

    out = {"backend": backend, "verdict": verdict, "splits": splits.to_dict("records"), "cross_validation": cv}
    (REPORT_DIR / f"fit_diagnostics_{backend}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md = [f"# Overfitting / Underfitting Diagnostics ({backend})", "",
          f"**Verdict: {verdict['label']}**", ""]
    md += [f"- {n}" for n in verdict["notes"]]
    md += ["", "## 1. Train / validation / test", "", _df_to_markdown(splits), "",
           "A large positive `confidence_minus_accuracy` means the model is more sure of itself than it deserves to be "
           "(n/a for the SVM, whose margins are not probabilities).",
           ""]
    if cv:
        md += ["## 2. 5-fold cross-validation on the training split", "",
               f"Fold accuracies: {cv['fold_accuracies']}  (mean {cv['mean']:.4f}, std {cv['std']:.4f}). "
               "A small std means the result does not depend on which rows landed in validation.", ""]
    md += ["## 3. Learning curve", "", _df_to_markdown(lc), "",
           f"![learning curve](figures/fit_learning_curve_{backend}.png)", "",
           "## 4. Regularisation sweep", "", _df_to_markdown(sweep), "",
           f"![regularisation](figures/fit_regularisation_{backend}.png)", "",
           "## 5. Intents with the largest train-vs-validation recall gap", "",
           _df_to_markdown(gaps.head(10)), "",
           "## How the verdict is decided", "",
           f"- Underfitting: training accuracy < {UNDERFIT_TRAIN_ACC:.0%}.",
           f"- Overfitting: train - validation gap > {GAP_LARGE:.0%} (large) or {GAP_SMALL:.0%}-{GAP_LARGE:.0%} (mild).",
           f"- Good fit: gap <= {GAP_SMALL:.0%} and training accuracy >= {UNDERFIT_TRAIN_ACC:.0%}.",
           "- These cut-offs are practical rules of thumb, not standards. Judge them next to the learning curve.", ""]
    (REPORT_DIR / f"fit_diagnostics_{backend}.md").write_text("\n".join(md), encoding="utf-8")

    print(f"\nVERDICT: {verdict['label']}")
    for n in verdict["notes"]:
        print(" -", n)
    print(f"\nWrote report/fit_diagnostics_{backend}.md (+ json, csv, 2 figures) in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
