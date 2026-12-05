# Dataset Description (Draft for Project Report)

## 1. Source and Citation
This project uses the **BANKING77** dataset (`banking_data`), originally released by PolyAI under the **CC-BY-4.0** license (`https://github.com/PolyAI-LDN/task-specific-datasets`).

* **Citation:** Casanueva, I., Temčinas, T., Gerz, D., Henderson, M., & Vulić, I. (2020). *Efficient Intent Detection with Dual Sentence Encoders*. Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI (ACL 2020).

## 2. Features and Target Variable
* **Input Feature (`text`):** Short, single-turn customer support queries written in natural English (e.g., *"Apple watch top up help, please?"*, *"Please help revert my transaction from this morning."*).
* **Target Label (`category`):** One of **77 fine-grained retail banking intent classes** covering card management, transfers, top-ups, fees, foreign exchange, identity verification (KYC), and fraud/disputes.
* **Operational Routing Layer:** To connect model predictions to a real-world customer-service workflow, each of the 77 predicted intents is mapped to one of **5 specialized banking support queues** (*Card Operations & Delivery*, *Fraud, Disputes & Security*, *Transfers, Deposits & Top-Ups*, *Fees, Refunds & FX*, and *Account, Identity & Eligibility*), with a **Manual Triage** fallback when prediction confidence falls below a configurable threshold.

## 3. Dataset Splits and Integrity Checks
| Split | Rows | Intents | Samples per Intent (Min / Max / Mean) | Purpose |
|---|---:|---:|---|---|
| Raw Train (`train.csv`) | 10,003 | 77 | — | Original training corpus |
| Processed Train (`data/processed/train.csv`) | 8,499 | 77 | 30 / 159 / 110.38 | Model training |
| Processed Validation (`data/processed/val.csv`) | 1,500 | 77 | 5 / 28 / 19.48 | Hyperparameter tuning & model selection |
| Processed Test (`data/processed/test.csv`) | 3,080 | 77 | 40 / 40 / 40.00 | Final held-out evaluation (used once) |

* **Missing & Empty Values:** `0` nulls and `0` empty strings across both raw splits.
* **Duplicate Handling:** After text normalization, `4` exact `(text, category)` duplicates were identified and removed from the full training set (`10,003 -> 9,999` rows) prior to the **85% / 15% stratified train–validation split** (`random_state=42`). The test set was kept intact (`3,080` rows, `40` samples per class).
* **Train–Test Overlap Check:** `7` normalized queries appear in both the training corpus and the official test split; this is documented as a minor dataset artifact and left unaltered in the official benchmark test set for comparability.

## 4. Exploratory Findings
* **Class Imbalance in Training Data:** Across the 9,999 deduplicated training queries, per-intent counts range from **35** (`contactless_not_working`) and **41** (`virtual_card_not_working`) up to **182** (`direct_debit_payment_not_recognised`) and **187** (`card_payment_fee_charged`), with a mean of **129.86** and median of **127.0**. The test set is strictly balanced at **40** queries per class.
* **Query Length Distribution:** Queries are concise—ranging from **2 to 79 words** in the training set, with a **median of 10.0 words**, **mean of 11.95 words**, and **95th percentile of 29.1 words** (character lengths: min 13, median 47.0, mean 59.41, max 429).
* **Visualizations:** Generated in `report/figures/class_distribution.png` and `report/figures/query_length_distribution.png`.

## 5. Preprocessing Strategy
We deliberately apply **minimal preprocessing**:
1. Strip leading/trailing whitespace and collapse repeated spaces.
2. Convert text to lowercase (`raw_text` is preserved alongside normalized `text`).

Aggressive preprocessing such as stopword removal, stemming, or punctuation stripping is **avoided** because pretrained sentence-transformer encoders (`all-MiniLM-L6-v2`) rely on natural word order, negations (e.g., *"not working"* vs *"working"*), and contextual cues.

## 6. Data Limitations
1. **Fine-Grained Semantic Overlap:** Several intent pairs are closely related (e.g., `card_arrival` vs. `card_delivery_estimate`, `declined_card_payment` vs. `card_not_working`, `pending_transfer` vs. `transfer_timing`), making classification challenging without rich semantic representations.
2. **Class Imbalance in Rare Intents:** Minority classes such as `contactless_not_working` (30 training examples after validation split) have fewer examples for models to learn lexical variations, which is why **macro-F1** is reported alongside overall accuracy.
3. **Single-Intent & English-Only Assumption:** Each query maps to exactly one intent in English; real-world customer messages may contain multiple intents, code-switching, or out-of-domain requests (handled in deployment via a low-confidence manual triage warning).
4. **Minor Train–Test Overlap:** 7 normalized strings appear in both train and official test splits.
