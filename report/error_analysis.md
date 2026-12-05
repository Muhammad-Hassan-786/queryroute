# Error Analysis (Phase 5)

## 1. Quantitative Error Breakdown (Held-Out Test Set, n = 3080)
* **Fine-Grained 77-Intent Accuracy:** **91.62%** (2822/3080 correct; **258** misclassifications).
* **Operational 5-Queue Routing Accuracy:** **97.86%** across the 5 banking support desks.
* **Error Locality:** Out of the 258 fine-grained intent errors, **192 (74.4%)** still mapped to the **same target support queue**, while only **66 (25.6%)** crossed queue boundaries.
* **Impact of Class Imbalance:** Pearson correlation between training-split sample count (`30–159`) and held-out test F1 across the 77 classes is **-0.239**. Because dense `all-MiniLM-L6-v2` embeddings generalize well even for smaller classes (such as `contactless_not_working`, `n_train=30`), the lowest-F1 classes are actually well-populated transfer and payment intents (`n_train=88–159`) that suffer from **semantic overlap** rather than data scarcity (see `report/figures/lowest_f1_intents.png`).

## 2. Most Confused Intent Pairs & Root Causes

| true_intent | predicted_intent | count | confidence | sample_query |
| --- | --- | --- | --- | --- |
| pending_transfer | transfer_timing | 5 | 0.5315 | How long can an EU transfer take? |
| balance_not_updated_after_bank_transfer | transfer_timing | 4 | 0.8634 | How long does it take for an international transfer into my account? |
| balance_not_updated_after_bank_transfer | transfer_not_received_by_recipient | 4 | 0.3526 | I made a transfer and am still waiting. |
| card_arrival | card_delivery_estimate | 4 | 0.8277 | When will I get my card? |
| get_disposable_virtual_card | getting_virtual_card | 4 | 0.8103 | how do VR cards work |
| declined_transfer | declined_card_payment | 4 | 0.1927 | Good morning. I tried to make a purchase with my credit card last night and again this morning. Both times it was declined. Can you investigate? |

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
