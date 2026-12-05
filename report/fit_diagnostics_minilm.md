# Overfitting / Underfitting Diagnostics (minilm)

**Verdict: MILD OVERFITTING, acceptable**

- Train-validation gap is 3.3% (between 3% and 8%). Training data is fit almost perfectly while unseen data is a few points lower, which is common for a 77-class text task with ~110 examples per class. Not a failure, but worth reporting honestly.
- Validation-to-test difference is +0.5%: the tuning did not overfit the validation split.
- Learning curve: validation accuracy still rose +0.7% for the last 19% of data, so more training data would probably help (variance-limited).
- Regularisation: C=5 reaches val 91.7% (within 0.5 pt of the best 92.2%) with a smaller gap of 2.5% (deployed C=20).

## 1. Train / validation / test

| split | n | accuracy | macro_f1 | mean_confidence | confidence_minus_accuracy |
| --- | --- | --- | --- | --- | --- |
| train | 8499 | 0.9539 | 0.9545 | 0.8875 | -0.0663 |
| val | 1500 | 0.9213 | 0.9235 | 0.875 | -0.0463 |
| test | 3080 | 0.9162 | 0.9162 | 0.872 | -0.0442 |

A large positive `confidence_minus_accuracy` means the model is more sure of itself than it deserves to be (n/a for the SVM, whose margins are not probabilities).

## 2. 5-fold cross-validation on the training split

Fold accuracies: [0.9182, 0.9129, 0.9147, 0.9171, 0.9076]  (mean 0.9141, std 0.0037). A small std means the result does not depend on which rows landed in validation.

## 3. Learning curve

| train_fraction | train_size | train_accuracy | val_accuracy | gap |
| --- | --- | --- | --- | --- |
| 0.1 | 849 | 0.9988 | 0.8667 | 0.1321 |
| 0.2 | 1699 | 0.99 | 0.8873 | 0.1027 |
| 0.4 | 3399 | 0.9744 | 0.9093 | 0.0651 |
| 0.6 | 5099 | 0.9618 | 0.91 | 0.0518 |
| 0.8 | 6799 | 0.9706 | 0.914 | 0.0566 |
| 1.0 | 8499 | 0.9539 | 0.9213 | 0.0326 |

![learning curve](figures/fit_learning_curve_minilm.png)

## 4. Regularisation sweep

| C | train_accuracy | val_accuracy | gap |
| --- | --- | --- | --- |
| 0.05 | 0.7726 | 0.762 | 0.0106 |
| 0.1 | 0.8279 | 0.8233 | 0.0045 |
| 0.5 | 0.8979 | 0.89 | 0.0079 |
| 1.0 | 0.9212 | 0.9027 | 0.0185 |
| 2.0 | 0.9311 | 0.912 | 0.0191 |
| 5.0 | 0.9423 | 0.9173 | 0.025 |
| 10.0 | 0.9574 | 0.922 | 0.0354 |
| 20.0 | 0.9539 | 0.9213 | 0.0325 |
| 50.0 | 0.9543 | 0.9153 | 0.039 |
| 100.0 | 0.9543 | 0.9167 | 0.0377 |

![regularisation](figures/fit_regularisation_minilm.png)

## 5. Intents with the largest train-vs-validation recall gap

| intent | train_recall | val_recall | gap | train_n | val_n |
| --- | --- | --- | --- | --- | --- |
| pending_cash_withdrawal | 0.975 | 0.714 | 0.261 | 122 | 21 |
| card_acceptance | 0.96 | 0.778 | 0.182 | 50 | 9 |
| topping_up_by_card | 0.909 | 0.733 | 0.176 | 88 | 15 |
| order_physical_card | 0.931 | 0.778 | 0.154 | 102 | 18 |
| direct_debit_payment_not_recognised | 0.948 | 0.815 | 0.134 | 155 | 27 |
| cash_withdrawal_charge | 0.98 | 0.852 | 0.128 | 150 | 27 |
| top_up_failed | 0.886 | 0.773 | 0.113 | 123 | 22 |
| supported_cards_and_currencies | 0.945 | 0.842 | 0.103 | 110 | 19 |
| verify_my_identity | 0.977 | 0.875 | 0.102 | 88 | 16 |
| declined_card_payment | 0.969 | 0.87 | 0.1 | 130 | 23 |

## How the verdict is decided

- Underfitting: training accuracy < 85%.
- Overfitting: train - validation gap > 8% (large) or 3%-8% (mild).
- Good fit: gap <= 3% and training accuracy >= 85%.
- These cut-offs are practical rules of thumb, not standards. Judge them next to the learning curve.
