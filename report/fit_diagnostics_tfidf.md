# Overfitting / Underfitting Diagnostics (tfidf)

**Verdict: OVERFITTING (high variance), large gap**

- Train-validation gap is 10.7% (> 8%). The model memorises training wording.
- Validation-to-test difference is +0.6%: the tuning did not overfit the validation split.
- Learning curve: validation accuracy still rose +1.2% for the last 19% of data, so more training data would probably help (variance-limited).
- Regularisation: deployed C=1 is already at or near the best validation accuracy (89.2%); changing it would not buy a meaningfully smaller gap.

## 1. Train / validation / test

| split | n | accuracy | macro_f1 | mean_confidence | confidence_minus_accuracy |
| --- | --- | --- | --- | --- | --- |
| train | 8499 | 0.9986 | 0.9987 | n/a | n/a |
| val | 1500 | 0.892 | 0.8935 | n/a | n/a |
| test | 3080 | 0.8864 | 0.8865 | n/a | n/a |

A large positive `confidence_minus_accuracy` means the model is more sure of itself than it deserves to be (n/a for the SVM, whose margins are not probabilities).

## 2. 5-fold cross-validation on the training split

Fold accuracies: [0.8682, 0.8718, 0.8806, 0.8824, 0.8776]  (mean 0.8761, std 0.0053). A small std means the result does not depend on which rows landed in validation.

## 3. Learning curve

| train_fraction | train_size | train_accuracy | val_accuracy | gap |
| --- | --- | --- | --- | --- |
| 0.1 | 849 | 1.0 | 0.6733 | 0.3267 |
| 0.2 | 1699 | 1.0 | 0.7613 | 0.2387 |
| 0.4 | 3399 | 0.9997 | 0.8347 | 0.165 |
| 0.6 | 5099 | 0.999 | 0.8667 | 0.1323 |
| 0.8 | 6799 | 0.9993 | 0.88 | 0.1193 |
| 1.0 | 8499 | 0.9986 | 0.892 | 0.1066 |

![learning curve](figures/fit_learning_curve_tfidf.png)

## 4. Regularisation sweep

| C | train_accuracy | val_accuracy | gap |
| --- | --- | --- | --- |
| 0.01 | 0.8832 | 0.8047 | 0.0785 |
| 0.05 | 0.9438 | 0.8393 | 0.1044 |
| 0.1 | 0.9689 | 0.86 | 0.1089 |
| 0.5 | 0.9961 | 0.8887 | 0.1075 |
| 1.0 | 0.9986 | 0.892 | 0.1066 |
| 2.0 | 0.9988 | 0.8853 | 0.1135 |
| 5.0 | 0.9998 | 0.8813 | 0.1184 |
| 10.0 | 0.9999 | 0.8793 | 0.1205 |

![regularisation](figures/fit_regularisation_tfidf.png)

## 5. Intents with the largest train-vs-validation recall gap

| intent | train_recall | val_recall | gap | train_n | val_n |
| --- | --- | --- | --- | --- | --- |
| pending_cash_withdrawal | 1.0 | 0.667 | 0.333 | 122 | 21 |
| pending_top_up | 1.0 | 0.727 | 0.273 | 127 | 22 |
| top_up_failed | 0.992 | 0.727 | 0.265 | 123 | 22 |
| balance_not_updated_after_bank_transfer | 0.986 | 0.731 | 0.255 | 145 | 26 |
| pending_card_payment | 1.0 | 0.75 | 0.25 | 135 | 24 |
| direct_debit_payment_not_recognised | 0.987 | 0.741 | 0.246 | 155 | 27 |
| top_up_by_bank_transfer_charge | 1.0 | 0.765 | 0.235 | 94 | 17 |
| card_swallowed | 1.0 | 0.778 | 0.222 | 52 | 9 |
| order_physical_card | 1.0 | 0.778 | 0.222 | 102 | 18 |
| receiving_money | 1.0 | 0.786 | 0.214 | 81 | 14 |

## How the verdict is decided

- Underfitting: training accuracy < 85%.
- Overfitting: train - validation gap > 8% (large) or 3%-8% (mild).
- Good fit: gap <= 3% and training accuracy >= 85%.
- These cut-offs are practical rules of thumb, not standards. Judge them next to the learning curve.
