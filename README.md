# QueryRoute: AI-Based Banking Support Query Classification and Routing

AI2002 Artificial Intelligence, Semester Project (Fall 2026), **Path A (Software-Based)**

**Group:** Saim Hassan (24I-3159) and M. Hassan (24I-3161)

QueryRoute reads a customer banking query, predicts which of **77 intents** it expresses
(BANKING77 dataset), and routes it to one of **5 support queues**, or to **Manual Triage**
when the model is not confident (probability below 0.45). The model is
`all-MiniLM-L6-v2` sentence embeddings + multinomial Logistic Regression, served through a
**Streamlit** app.

## Results (held-out test set, 3,080 queries, used once)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| MiniLM embeddings + Logistic Regression (final) | 91.62% | 0.9162 |
| TF-IDF + Linear SVM (best baseline) | 88.64% | 0.8865 |

Queue-level routing accuracy (5 desks): **97.86%**. Manual test suite: 17 of 24 passed
(see `report/testing_evidence.md`).

## Setup

Python 3.11 is recommended. From the project root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the app

```bash
streamlit run app/app.py
```

The first launch downloads the `all-MiniLM-L6-v2` encoder from Hugging Face and caches it,
so it needs an internet connection once. After that it works offline.
The trained classifier is already included in `models/queryroute_final.joblib`.

## Reproduce training and evaluation (run from the project root)

```bash
python src/data_prep.py          # download BANKING77, clean, split into train/val/test
python src/eda.py                # exploratory analysis and figures
python src/train_baselines.py    # TF-IDF baselines (tuned on validation)
python src/train_embeddings.py   # MiniLM embeddings, model selection, single test evaluation
python src/error_analysis.py     # error analysis figures and tables
python src/run_manual_tests.py   # 24-query manual test suite
```

## Check for overfitting / underfitting

```bash
python src/fit_diagnostics.py        # train/val/test gap, learning curve, C sweep, CV  -> report/fit_diagnostics_minilm.md
python src/generalization_probe.py   # fresh, perturbed and off-topic questions          -> report/generalization_probe_minilm.md
```

Both accept `--backend tfidf` to run on the TF-IDF baseline without downloading the encoder.
The hand-written question set is `data/probes/fresh_queries.csv` (2 per intent, none copied from BANKING77).

Cached embeddings (`data/processed/*.npy`) are regenerated automatically by
`train_embeddings.py` if they are missing.

## Project structure

```
app/app.py                 Streamlit application (3 tabs)
src/data_prep.py           Download, clean, deduplicate, split, leakage check
src/eda.py                 Exploratory analysis
src/train_baselines.py     TF-IDF + Logistic Regression / Linear SVM
src/train_embeddings.py    MiniLM embeddings + classifiers, final model bundle
src/eval_utils.py          Metrics, confusion matrices, confused pairs
src/routing.py             77 intents -> 5 support queues, confidence threshold
src/predictor.py           Inference helper shared by app and tests
src/error_analysis.py      Error analysis
src/run_manual_tests.py    Manual test suite
src/test_unseen.py         Extra check with brand-new queries
src/fit_diagnostics.py     Overfitting / underfitting diagnostics (gap, learning curve, C sweep)
src/generalization_probe.py  Question-based probe: fresh, perturbed and off-topic queries
data/probes/               Hand-written fresh questions for the probe
notebooks/                 01_eda, 02_baselines, 03_main_model
models/                    Saved classifier bundle and TF-IDF baselines
data/raw, data/processed   BANKING77 files and the train/val/test splits
report/                    Project report, figures, metrics, test evidence
```

## Deliverables map

| Required item | Where |
|---|---|
| Source code | `src/`, `app/`, `notebooks/` |
| Project report | `report/QueryRoute_Report.docx` (and `.pdf`) |
| Pipeline diagram | `report/figures/pipeline_diagram.png` (also in the report) |
| Evaluation results and metrics | `report/model_comparison.md`, `report/final_model_summary.json`, `report/figures/` |
| Testing evidence | `report/testing_evidence.md`, `report/manual_test_results.csv` |
| Error analysis | `report/error_analysis.md` |
| Dataset description | `report/dataset_section.md` |

## Dataset and citation

BANKING77 by PolyAI, licensed CC-BY-4.0:
https://github.com/PolyAI-LDN/task-specific-datasets

Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020).
*Efficient Intent Detection with Dual Sentence Encoders.* Proceedings of the 2nd Workshop on
NLP for Conversational AI, ACL.

## Known limitations

Overlapping intents (for example transfer timing versus pending transfer), a few noisy
benchmark labels, English-only single-intent queries, reduced confidence on heavily
misspelled text, a hand-made intent-to-queue mapping, and 7 train/test overlapping queries
inherited from the public benchmark. Details are in the report.

**Live app:** https://queryroute.streamlit.app/
