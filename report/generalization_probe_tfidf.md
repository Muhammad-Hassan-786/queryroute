# Generalisation Probe (tfidf)

Model: `TF-IDF (1-2g) + LogisticRegression (baseline)`

**Result: OVERFITTING signals present**

20 hand-written question(s) were dropped because they already appear in the dataset.

## Accuracy by question set

| set | n | accuracy | queue_accuracy | mean_confidence |
| --- | --- | --- | --- | --- |
| train_sample | 154 | 1.0 | 1.0 | 0.8333 |
| val_sample | 154 | 0.9091 | 0.9675 | 0.7313 |
| fresh_easy | 57 | 1.0 | 1.0 | 0.9192 |
| fresh_para | 77 | 0.4935 | 0.7662 | 0.3195 |
| typo | 154 | 0.7922 | 0.9091 | 0.609 |
| caps | 154 | 0.9026 | 0.961 | 0.7076 |
| filler | 154 | 0.8831 | 0.9545 | 0.5868 |
| dropout | 154 | 0.8117 | 0.9351 | 0.6363 |

![probe](figures/generalization_probe_tfidf.png)

## Signals

| signal | value | rule | triggered |
| --- | --- | --- | --- |
| UNDERFIT: easy fresh questions | 100.0% | < 85% triggers | no |
| UNDERFIT: its own training sentences | 100.0% | < 85% triggers | no |
| OVERFIT: train_sample minus fresh (avg of easy and paraphrase) | +25.3% | > 10 pts triggers | YES |
| OVERFIT: val_sample minus paraphrase questions | +41.6% | > 25 pts triggers (paraphrases are harder by design) | YES |
| OVERFIT: mean accuracy drop under perturbation | +6.2% | > 10 pts triggers | no |
| OVERCONFIDENCE: off-topic questions sent to Manual Triage | 90% | < 50% triggers | no |
| (noise guide: ±2.4 pts standard error at n=154) |  |  | no |

## Off-topic questions: 90% sent to Manual Triage (threshold 0.45)

| text | predicted | confidence | sent_to_triage |
| --- | --- | --- | --- |
| What is the weather like in Lahore tomorrow? | transfer_timing | 0.0694 | True |
| Can you give me a recipe for chicken biryani? | request_refund | 0.5293 | False |
| Who won the cricket match last night? | transfer_not_received_by_recipient | 0.036 | True |
| How do I fix a flat tire on my bicycle? | compromised_card | 0.1081 | True |
| What is the capital of Australia? | top_up_by_bank_transfer_charge | 0.1634 | True |
| Recommend a good science fiction movie. | transaction_charged_twice | 0.0301 | True |
| How do I reset my Netflix password? | passcode_forgotten | 0.585 | False |
| What time does the post office close on Saturday? | pending_transfer | 0.0345 | True |
| Explain how photosynthesis works. | transfer_into_account | 0.1539 | True |
| Translate good morning into French. | cancel_transfer | 0.0708 | True |
| My laptop screen keeps flickering, what should I do? | compromised_card | 0.0977 | True |
| How many calories are in a banana? | country_support | 0.1405 | True |
| Which planet is closest to the sun? | atm_support | 0.1985 | True |
| Write me a poem about the sea. | wrong_amount_of_cash_received | 0.0463 | True |
| How do I train for a marathon? | verify_my_identity | 0.1687 | True |
| What is the best way to learn guitar? | card_arrival | 0.051 | True |
| Tell me a joke about programmers. | card_about_to_expire | 0.0709 | True |
| Where can I buy a second-hand car? | atm_support | 0.1183 | True |
| How tall is Mount Everest? | exchange_rate | 0.1305 | True |
| What are the symptoms of the common cold? | country_support | 0.0779 | True |

## Fresh questions the model got wrong (39)

| set | category | text | predicted | confidence | queue_correct |
| --- | --- | --- | --- | --- | --- |
| fresh_para | Refund_not_showing_up | I sent back a jacket three weeks ago and still no sign of the money from the shop. | reverted_card_payment? | 0.2072 | False |
| fresh_para | activate_my_card | The plastic just arrived in the post and I would like to start using it. | country_support | 0.0933 | False |
| fresh_para | apple_pay_or_google_pay | Is it possible to pay with my phone wallet instead of the plastic card? | lost_or_stolen_phone | 0.3645 | False |
| fresh_para | atm_support | Where can I find a cash machine that will accept my card? | card_acceptance | 0.6943 | True |
| fresh_para | automatic_top_up | I want my balance to refill itself whenever it gets low. | balance_not_updated_after_bank_transfer | 0.1588 | True |
| fresh_para | balance_not_updated_after_bank_transfer | My salary was wired to me from another bank on Monday but the app still shows the old amount. | receiving_money | 0.2587 | True |
| fresh_para | card_acceptance | Will shops in other countries take this card for payment? | country_support | 0.3775 | False |
| fresh_para | card_linking | I received my card but the app does not seem to know it is mine. | unable_to_verify_identity | 0.1702 | False |
| fresh_para | card_payment_not_recognised | I see a purchase from a shop I have never heard of in my transaction list. | transfer_not_received_by_recipient | 0.0902 | False |
| fresh_para | card_payment_wrong_exchange_rate | I paid for a hotel abroad and the conversion rate applied was far worse than the real one. | wrong_exchange_rate_for_cash_withdrawal | 0.2797 | True |
| fresh_para | cash_withdrawal_charge | I took money out at a cash machine and was hit with a fee I did not expect. | wrong_exchange_rate_for_cash_withdrawal | 0.3099 | True |
| fresh_para | change_pin | I would like to pick a new four digit code for my card. | getting_spare_card | 0.1066 | True |
| fresh_para | contactless_not_working | Tapping my card on the reader does nothing any more but chip and pin still works. | card_arrival | 0.1214 | True |
| fresh_para | country_support | I live abroad. Can I still open an account from where I am? | age_limit | 0.3716 | True |
| fresh_para | declined_card_payment | The shop terminal rejected my card even though there is plenty of money in my account. | cash_withdrawal_not_recognised | 0.1857 | True |
| fresh_para | declined_transfer | I tried to send money to my sister and the app said the payment was not accepted. | declined_card_payment | 0.2414 | False |
| fresh_para | direct_debit_payment_not_recognised | A company I have never signed up with has been taking monthly payments from my account. | cash_withdrawal_not_recognised | 0.0856 | True |
| fresh_para | disposable_card_limits | Is there a maximum amount I can spend with a single-use virtual card? | getting_virtual_card | 0.2136 | True |
| fresh_para | exchange_charge | Will I be charged anything when I convert pounds into euros in my account? | top_up_by_bank_transfer_charge | 0.1284 | True |
| fresh_para | exchange_via_app | Is there a way to swap my balance into another currency from my phone? | lost_or_stolen_phone | 0.302 | False |
| fresh_para | extra_charge_on_statement | My monthly statement shows an amount that is higher than what I actually spent. | wrong_amount_of_cash_received | 0.2248 | False |
| fresh_para | failed_transfer | I tried to send money yesterday and it came back saying the transaction did not complete. | transfer_not_received_by_recipient | 0.3113 | True |
| fresh_para | get_disposable_virtual_card | I want a one-time card number for buying things online safely. | transaction_charged_twice | 0.0493 | False |
| fresh_para | get_physical_card | I only have the app so far and would like an actual card to carry around. | order_physical_card | 0.3269 | True |
| fresh_para | getting_virtual_card | Can I have a digital card that lives only in the app? | card_linking | 0.6735 | True |
| fresh_para | order_physical_card | I would like to have a new bank card posted to my home. | card_about_to_expire | 0.1315 | True |
| fresh_para | pending_top_up | I added funds this morning and the app says it is being processed. | top_up_failed | 0.0801 | True |
| fresh_para | pending_transfer | The payment I sent has been stuck on processing since yesterday. | reverted_card_payment? | 0.2085 | False |
| fresh_para | top_up_by_bank_transfer_charge | Will I pay anything if I add money to my account through a wire from my bank? | balance_not_updated_after_bank_transfer | 0.207 | False |
| fresh_para | top_up_by_card_charge | Does it cost extra when I put money in using my debit card? | direct_debit_payment_not_recognised | 0.1303 | False |
| fresh_para | top_up_by_cash_or_cheque | I only have a paper cheque. Is there a way to put that money in my account? | balance_not_updated_after_cheque_or_cash_deposit | 0.4197 | True |
| fresh_para | top_up_failed | I tried to add money to my account but the attempt was unsuccessful. | topping_up_by_card | 0.1835 | True |
| fresh_para | top_up_limits | What is the most I am allowed to add to my account in one go? | beneficiary_not_allowed | 0.0834 | True |
| fresh_para | top_up_reverted | The money I added to my account disappeared a few hours later and went back to my card. | reverted_card_payment? | 0.1958 | False |
| fresh_para | topping_up_by_card | I want to put money in my account using my debit card. How does that work? | direct_debit_payment_not_recognised | 0.1854 | False |
| fresh_para | transfer_fee_charged | I sent money to a friend and the amount that left my account was more than I typed in. | transfer_not_received_by_recipient | 0.2434 | False |
| fresh_para | verify_top_up | The app asked me to confirm the money I added but I do not know how to do that. | unable_to_verify_identity | 0.0585 | False |
| fresh_para | virtual_card_not_working | The digital card number from the app keeps getting rejected on websites. | top_up_failed | 0.1382 | False |
| fresh_para | visa_or_mastercard | Which payment network do the cards you issue belong to? | order_physical_card | 0.1101 | True |

Many misses are intents the dataset itself confuses (e.g. get_physical_card vs order_physical_card). Check `queue_correct`: a wrong intent in the right queue still routes the customer correctly.
