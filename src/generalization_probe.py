"""Question-based overfitting / underfitting probe for QueryRoute.

Where fit_diagnostics.py reasons from the dataset splits, this script asks the model *new questions*
and compares how it does on different kinds of input:

  train_sample    2 random queries per intent taken from the training split (seen wording)
  val_sample      2 random queries per intent from the validation split (unseen, same style as training)
  fresh_easy      hand-written, direct questions, one per intent  (data/probes/fresh_queries.csv)
  fresh_para      hand-written, indirectly worded questions, one per intent
  typo / caps / filler / dropout
                  the val_sample queries after light corruption (does the answer survive?)
  ood             20 off-topic questions (should NOT get a confident bank intent)

How to read the results
  * Underfitting  -> the model fails even easy questions or its own training sentences.
  * Overfitting   -> near-perfect on train_sample but clearly worse on fresh / val / perturbed questions.
  * Healthy       -> train_sample >= val_sample ~ fresh_easy, only a modest drop on paraphrases,
                     small drops under perturbation, and off-topic questions mostly flagged low-confidence.

Usage (from the project root):
    python src/generalization_probe.py                  # final model (MiniLM + LogReg), needs the encoder
    python src/generalization_probe.py --backend tfidf  # TF-IDF + LogReg baseline, no encoder needed
"""

from __future__ import annotations

import argparse
import json
import random
import re
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eval_utils import _df_to_markdown
from routing import DEFAULT_CONFIDENCE_THRESHOLD, INTENT_TO_QUEUE

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
PROBE_FILE = BASE_DIR / "data" / "probes" / "fresh_queries.csv"
MODELS_DIR = BASE_DIR / "models"
REPORT_DIR = BASE_DIR / "report"
FIGURES_DIR = REPORT_DIR / "figures"
SEED = 42

OOD_QUESTIONS = [
    "What is the weather like in Lahore tomorrow?",
    "Can you give me a recipe for chicken biryani?",
    "Who won the cricket match last night?",
    "How do I fix a flat tire on my bicycle?",
    "What is the capital of Australia?",
    "Recommend a good science fiction movie.",
    "How do I reset my Netflix password?",
    "What time does the post office close on Saturday?",
    "Explain how photosynthesis works.",
    "Translate good morning into French.",
    "My laptop screen keeps flickering, what should I do?",
    "How many calories are in a banana?",
    "Which planet is closest to the sun?",
    "Write me a poem about the sea.",
    "How do I train for a marathon?",
    "What is the best way to learn guitar?",
    "Tell me a joke about programmers.",
    "Where can I buy a second-hand car?",
    "How tall is Mount Everest?",
    "What are the symptoms of the common cold?",
]

FILLERS_PRE = ["Hello, ", "Hi there, ", "Good morning. ", "Excuse me, ", "Hey, quick question: "]
FILLERS_POST = [" Thanks in advance!", " Please help.", " Thank you.", " Regards.", " I would appreciate a quick reply."]


# ----------------------------------------------------------------------------- perturbations
def add_typos(text: str, rng: random.Random) -> str:
    out = []
    for w in text.split():
        if len(w) > 3 and rng.random() < 0.25:
            i = rng.randrange(1, len(w) - 1)
            op = rng.choice(["swap", "drop", "dup"])
            if op == "swap":
                w = w[:i] + w[i + 1] + w[i] + w[i + 2:]
            elif op == "drop":
                w = w[:i] + w[i + 1:]
            else:
                w = w[:i] + w[i] + w[i:]
        out.append(w)
    return " ".join(out)


def caps_no_punct(text: str, rng: random.Random) -> str:
    return re.sub(r"[^\w\s]", "", text).upper()


def add_filler(text: str, rng: random.Random) -> str:
    return rng.choice(FILLERS_PRE) + text + rng.choice(FILLERS_POST)


def word_dropout(text: str, rng: random.Random) -> str:
    words = text.split()
    if len(words) <= 4:
        return text
    kept = [w for w in words if rng.random() > 0.2]
    return " ".join(kept if len(kept) >= 3 else words)


PERTURBATIONS = {"typo": add_typos, "caps": caps_no_punct, "filler": add_filler, "dropout": word_dropout}


# ----------------------------------------------------------------------------- model wrapper
def load_model(backend: str):
    """Return (display_name, predict_fn) where predict_fn(list[str]) -> (labels ndarray, confidence ndarray)."""
    if backend == "minilm":
        from predictor import QueryRoutePredictor  # needs sentence-transformers + the encoder weights

        p = QueryRoutePredictor()
        from data_prep import clean_text

        def fn(texts: list[str]):
            emb = p.encoder.encode([clean_text(t) for t in texts], batch_size=64, normalize_embeddings=True,
                                   convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
            probs = p.classifier.predict_proba(emb)
            idx = probs.argmax(axis=1)
            return np.array(p.labels)[idx], probs.max(axis=1)

        return p.model_name, fn

    pipe = joblib.load(MODELS_DIR / "baseline_tfidf_logreg.joblib")

    def fn(texts: list[str]):
        probs = pipe.predict_proba([re.sub(r"\s+", " ", t.strip().lower()) for t in texts])
        return pipe.classes_[probs.argmax(axis=1)], probs.max(axis=1)

    return "TF-IDF (1-2g) + LogisticRegression (baseline)", fn


# ----------------------------------------------------------------------------- data
def norm(t: str) -> str:
    return re.sub(r"\s+", " ", t.strip().lower())


def sample_per_intent(df: pd.DataFrame, n: int = 2) -> pd.DataFrame:
    """n random rows per intent (every intent has at least 5 rows in train and val)."""
    return df.groupby("category").sample(n=n, random_state=SEED).reset_index(drop=True)


def build_sets() -> tuple[dict[str, pd.DataFrame], int]:
    tr = pd.read_csv(PROCESSED_DIR / "train.csv")
    va = pd.read_csv(PROCESSED_DIR / "val.csv")
    te = pd.read_csv(PROCESSED_DIR / "test.csv")
    seen = set(tr["text"]) | set(va["text"]) | set(te["text"])

    fresh = pd.read_csv(PROBE_FILE).rename(columns={"intent": "category", "query": "text"})
    leaked = fresh["text"].map(norm).isin(seen)
    n_leaked = int(leaked.sum())
    fresh = fresh[~leaked].reset_index(drop=True)

    train_s = sample_per_intent(tr)[["text", "category"]]
    val_s = sample_per_intent(va)[["text", "category"]]
    sets = {
        "train_sample": train_s,
        "val_sample": val_s,
        "fresh_easy": fresh[fresh["difficulty"] == "easy"][["text", "category"]].reset_index(drop=True),
        "fresh_para": fresh[fresh["difficulty"] == "paraphrase"][["text", "category"]].reset_index(drop=True),
    }
    for name, fn in PERTURBATIONS.items():
        rng = random.Random(SEED)
        d = val_s.copy()
        d["text"] = [fn(t, rng) for t in d["text"]]
        sets[name] = d
    return sets, n_leaked


# ----------------------------------------------------------------------------- evaluation
def evaluate(name: str, df: pd.DataFrame, predict) -> tuple[dict, pd.DataFrame]:
    labels, conf = predict(df["text"].tolist())
    out = df.copy()
    out["predicted"] = labels
    out["confidence"] = np.round(conf, 4)
    out["correct"] = out["predicted"] == out["category"]
    out["queue_correct"] = [INTENT_TO_QUEUE[p] == INTENT_TO_QUEUE[t] for p, t in zip(out["predicted"], out["category"])]
    out.insert(0, "set", name)
    summary = {"set": name, "n": len(out), "accuracy": round(float(out["correct"].mean()), 4),
               "queue_accuracy": round(float(out["queue_correct"].mean()), 4),
               "mean_confidence": round(float(out["confidence"].mean()), 4)}
    return summary, out


def judge(res: dict[str, dict], ood_triage: float, n: int) -> list[dict]:
    """Turn the probe numbers into explicit, checkable signals."""
    acc = {k: v["accuracy"] for k, v in res.items()}
    fresh_all = (acc["fresh_easy"] + acc["fresh_para"]) / 2
    pert_drop = np.mean([acc["val_sample"] - acc[k] for k in PERTURBATIONS])
    se = 100 * np.sqrt(0.9 * 0.1 / n)  # rough standard error in points for n queries at ~90% accuracy
    return [
        {"signal": "UNDERFIT: easy fresh questions", "value": f"{acc['fresh_easy']:.1%}", "rule": "< 85% triggers",
         "triggered": acc["fresh_easy"] < 0.85},
        {"signal": "UNDERFIT: its own training sentences", "value": f"{acc['train_sample']:.1%}", "rule": "< 85% triggers",
         "triggered": acc["train_sample"] < 0.85},
        {"signal": "OVERFIT: train_sample minus fresh (avg of easy and paraphrase)",
         "value": f"{acc['train_sample'] - fresh_all:+.1%}", "rule": "> 10 pts triggers",
         "triggered": acc["train_sample"] - fresh_all > 0.10},
        {"signal": "OVERFIT: val_sample minus paraphrase questions", "value": f"{acc['val_sample'] - acc['fresh_para']:+.1%}",
         "rule": "> 25 pts triggers (paraphrases are harder by design)", "triggered": acc["val_sample"] - acc["fresh_para"] > 0.25},
        {"signal": "OVERFIT: mean accuracy drop under perturbation", "value": f"{pert_drop:+.1%}", "rule": "> 10 pts triggers",
         "triggered": pert_drop > 0.10},
        {"signal": "OVERCONFIDENCE: off-topic questions sent to Manual Triage", "value": f"{ood_triage:.0%}",
         "rule": "< 50% triggers", "triggered": ood_triage < 0.5},
        {"signal": f"(noise guide: ±{se:.1f} pts standard error at n={n})", "value": "", "rule": "", "triggered": False},
    ]


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backend", choices=["minilm", "tfidf"], default="minilm")
    args = ap.parse_args()
    backend = args.backend
    REPORT_DIR.mkdir(exist_ok=True)
    FIGURES_DIR.mkdir(exist_ok=True)

    model_name, predict = load_model(backend)
    sets, n_leaked = build_sets()

    summaries, detail = [], []
    for name, df in sets.items():
        s, d = evaluate(name, df, predict)
        summaries.append(s)
        detail.append(d)
    res = {s["set"]: s for s in summaries}

    ood_labels, ood_conf = predict(OOD_QUESTIONS)
    ood = pd.DataFrame({"text": OOD_QUESTIONS, "predicted": ood_labels, "confidence": np.round(ood_conf, 4)})
    ood["sent_to_triage"] = ood["confidence"] < DEFAULT_CONFIDENCE_THRESHOLD
    ood_triage = float(ood["sent_to_triage"].mean())

    signals = judge(res, ood_triage, n=res["val_sample"]["n"])
    triggered = [s for s in signals if s["triggered"]]
    under = [s for s in triggered if s["signal"].startswith("UNDERFIT")]
    over = [s for s in triggered if s["signal"].startswith("OVERFIT")]
    if under:
        verdict = "UNDERFITTING signals present"
    elif over:
        verdict = "OVERFITTING signals present"
    else:
        verdict = "NO UNDERFITTING OR OVERFITTING SIGNALS (generalises as expected)"
    if not (under or over) and any(s["signal"].startswith("OVERCONFIDENCE") for s in triggered):
        verdict += ", but off-topic questions are not reliably caught by the threshold"

    all_detail = pd.concat(detail, ignore_index=True)
    all_detail.to_csv(REPORT_DIR / f"generalization_probe_{backend}.csv", index=False)
    ood.to_csv(REPORT_DIR / f"generalization_probe_ood_{backend}.csv", index=False)

    # figure
    order = ["train_sample", "val_sample", "fresh_easy", "fresh_para", "typo", "caps", "filler", "dropout"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    vals = [res[k]["accuracy"] for k in order]
    colors = ["#2b6cb0", "#2b6cb0", "#2f855a", "#2f855a", "#c05621", "#c05621", "#c05621", "#c05621"]
    ax.bar(order, vals, color=colors)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.01, f"{v:.0%}", ha="center", fontsize=9)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy (77-way intent)")
    ax.set_title(f"Question-based generalisation probe ({backend})\nblue = dataset, green = fresh questions, orange = perturbed")
    plt.setp(ax.get_xticklabels(), rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"generalization_probe_{backend}.png", dpi=180)
    plt.close(fig)

    summary_df = pd.DataFrame(summaries)
    sig_df = pd.DataFrame(signals)
    sig_df["triggered"] = sig_df["triggered"].map({True: "YES", False: "no"})
    fails = all_detail[(all_detail["set"].isin(["fresh_easy", "fresh_para"])) & (~all_detail["correct"])]
    fail_view = fails[["set", "category", "text", "predicted", "confidence", "queue_correct"]]

    md = [f"# Generalisation Probe ({backend})", "", f"Model: `{model_name}`", "",
          f"**Result: {verdict}**", "",
          f"{n_leaked} hand-written question(s) were dropped because they already appear in the dataset.", "",
          "## Accuracy by question set", "", _df_to_markdown(summary_df), "",
          f"![probe](figures/generalization_probe_{backend}.png)", "",
          "## Signals", "", _df_to_markdown(sig_df), "",
          f"## Off-topic questions: {ood_triage:.0%} sent to Manual Triage (threshold {DEFAULT_CONFIDENCE_THRESHOLD})", "",
          _df_to_markdown(ood), "",
          f"## Fresh questions the model got wrong ({len(fails)})", "", _df_to_markdown(fail_view), "",
          "Many misses are intents the dataset itself confuses (e.g. get_physical_card vs order_physical_card). "
          "Check `queue_correct`: a wrong intent in the right queue still routes the customer correctly.", ""]
    (REPORT_DIR / f"generalization_probe_{backend}.md").write_text("\n".join(md), encoding="utf-8")
    (REPORT_DIR / f"generalization_probe_{backend}.json").write_text(
        json.dumps({"model": model_name, "verdict": verdict, "sets": summaries, "ood_triage_rate": ood_triage}, indent=2),
        encoding="utf-8")

    print(summary_df.to_string(index=False))
    print(f"\nOff-topic questions sent to Manual Triage: {ood_triage:.0%}")
    print(f"\nRESULT: {verdict}")
    for s in signals:
        if s["value"]:
            print(f"  [{'!!' if s['triggered'] else 'ok'}] {s['signal']}: {s['value']} ({s['rule']})")
    print(f"\nWrote report/generalization_probe_{backend}.md")


if __name__ == "__main__":
    main()
