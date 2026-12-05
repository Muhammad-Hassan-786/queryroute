# Generalisation Probe (minilm)

Model: `all-MiniLM-L6-v2 + LogisticRegression`

**Result: NO UNDERFITTING OR OVERFITTING SIGNALS (generalises as expected)**

20 hand-written question(s) were dropped because they already appear in the dataset.

## Accuracy by question set

| set | n | accuracy | queue_accuracy | mean_confidence |
| --- | --- | --- | --- | --- |
| train_sample | 154 | 0.9481 | 0.9935 | 0.8744 |
| val_sample | 154 | 0.9286 | 0.9675 | 0.8784 |
| fresh_easy | 57 | 1.0 | 1.0 | 0.9504 |
| fresh_para | 77 | 0.7013 | 0.9091 | 0.6623 |
| typo | 154 | 0.7727 | 0.8831 | 0.7568 |
| caps | 154 | 0.9221 | 0.9545 | 0.8777 |
| filler | 154 | 0.9156 | 0.961 | 0.8517 |
| dropout | 154 | 0.7987 | 0.9286 | 0.7745 |

![probe](figures/generalization_probe_minilm.png)

## Signals

| signal | value | rule | triggered |
| --- | --- | --- | --- |
| UNDERFIT: easy fresh questions | 100.0% | < 85% triggers | no |
| UNDERFIT: its own training sentences | 94.8% | < 85% triggers | no |
| OVERFIT: train_sample minus fresh (avg of easy and paraphrase) | +9.7% | > 10 pts triggers | no |
| OVERFIT: val_sample minus paraphrase questions | +22.7% | > 25 pts triggers (paraphrases are harder by design) | no |
| OVERFIT: mean accuracy drop under perturbation | +7.6% | > 10 pts triggers | no |
| OVERCONFIDENCE: off-topic questions sent to Manual Triage | 80% | < 50% triggers | no |
| (noise guide: ±2.4 pts standard error at n=154) |  |  | no |

## Off-topic questions: 80% sent to Manual Triage (threshold 0.45)

| text | predicted | confidence | sent_to_triage |
| --- | --- | --- | --- |
| What is the weather like in Lahore tomorrow? | card_delivery_estimate | 0.29339998960494995 | True |
| Can you give me a recipe for chicken biryani? | card_not_working | 0.18320000171661377 | True |
| Who won the cricket match last night? | failed_transfer | 0.1956000030040741 | True |
| How do I fix a flat tire on my bicycle? | card_not_working | 0.57669997215271 | False |
| What is the capital of Australia? | exchange_rate | 0.4871000051498413 | False |
| Recommend a good science fiction movie. | request_refund | 0.2533999979496002 | True |
| How do I reset my Netflix password? | passcode_forgotten | 0.9569000005722046 | False |
| What time does the post office close on Saturday? | card_delivery_estimate | 0.5321000218391418 | False |
| Explain how photosynthesis works. | transfer_into_account | 0.16899999976158142 | True |
| Translate good morning into French. | edit_personal_details | 0.21780000627040863 | True |
| My laptop screen keeps flickering, what should I do? | compromised_card | 0.26499998569488525 | True |
| How many calories are in a banana? | receiving_money | 0.3109000027179718 | True |
| Which planet is closest to the sun? | atm_support | 0.21320000290870667 | True |
| Write me a poem about the sea. | edit_personal_details | 0.2207999974489212 | True |
| How do I train for a marathon? | edit_personal_details | 0.1421000063419342 | True |
| What is the best way to learn guitar? | lost_or_stolen_phone | 0.10610000044107437 | True |
| Tell me a joke about programmers. | card_not_working | 0.15610000491142273 | True |
| Where can I buy a second-hand car? | atm_support | 0.2547000050544739 | True |
| How tall is Mount Everest? | top_up_limits | 0.2849999964237213 | True |
| What are the symptoms of the common cold? | exchange_rate | 0.2935999929904938 | True |

## Fresh questions the model got wrong (23)

| set | category | text | predicted | confidence | queue_correct |
| --- | --- | --- | --- | --- | --- |
| fresh_para | Refund_not_showing_up | I sent back a jacket three weeks ago and still no sign of the money from the shop. | request_refund | 0.32109999656677246 | True |
| fresh_para | activate_my_card | The plastic just arrived in the post and I would like to start using it. | pending_top_up | 0.2768000066280365 | False |
| fresh_para | apple_pay_or_google_pay | Is it possible to pay with my phone wallet instead of the plastic card? | topping_up_by_card | 0.257999986410141 | False |
| fresh_para | card_linking | I received my card but the app does not seem to know it is mine. | card_arrival | 0.3221000134944916 | True |
| fresh_para | card_payment_wrong_exchange_rate | I paid for a hotel abroad and the conversion rate applied was far worse than the real one. | wrong_exchange_rate_for_cash_withdrawal | 0.9408000111579895 | True |
| fresh_para | card_swallowed | The cash machine kept my card and the screen showed an error. | cash_withdrawal_not_recognised | 0.8246999979019165 | True |
| fresh_para | contactless_not_working | Tapping my card on the reader does nothing any more but chip and pin still works. | card_not_working | 0.8266000151634216 | True |
| fresh_para | declined_transfer | I tried to send money to my sister and the app said the payment was not accepted. | beneficiary_not_allowed | 0.385699987411499 | True |
| fresh_para | direct_debit_payment_not_recognised | A company I have never signed up with has been taking monthly payments from my account. | card_payment_not_recognised | 0.8672999739646912 | True |
| fresh_para | exchange_charge | Will I be charged anything when I convert pounds into euros in my account? | top_up_by_bank_transfer_charge | 0.35100001096725464 | True |
| fresh_para | failed_transfer | I tried to send money yesterday and it came back saying the transaction did not complete. | transfer_not_received_by_recipient | 0.5947999954223633 | True |
| fresh_para | get_disposable_virtual_card | I want a one-time card number for buying things online safely. | order_physical_card | 0.2554999887943268 | True |
| fresh_para | get_physical_card | I only have the app so far and would like an actual card to carry around. | order_physical_card | 0.4361000061035156 | True |
| fresh_para | getting_virtual_card | Can I have a digital card that lives only in the app? | card_linking | 0.7272999882698059 | True |
| fresh_para | pending_card_payment | A purchase I made two days ago still shows as in progress and has not gone through. | reverted_card_payment? | 0.5781999826431274 | True |
| fresh_para | pending_transfer | The payment I sent has been stuck on processing since yesterday. | pending_card_payment | 0.5982000231742859 | False |
| fresh_para | pin_blocked | I typed the wrong number too many times and now the card will not accept it. | card_not_working | 0.6126999855041504 | True |
| fresh_para | top_up_reverted | The money I added to my account disappeared a few hours later and went back to my card. | cash_withdrawal_not_recognised | 0.4332999885082245 | False |
| fresh_para | transfer_fee_charged | I sent money to a friend and the amount that left my account was more than I typed in. | wrong_amount_of_cash_received | 0.415800005197525 | False |
| fresh_para | transfer_timing | If I send money abroad today, when will it reach the other person? | transfer_not_received_by_recipient | 0.3734000027179718 | True |
| fresh_para | verify_top_up | The app asked me to confirm the money I added but I do not know how to do that. | cash_withdrawal_not_recognised | 0.304500013589859 | False |
| fresh_para | virtual_card_not_working | The digital card number from the app keeps getting rejected on websites. | card_not_working | 0.4056999981403351 | True |
| fresh_para | visa_or_mastercard | Which payment network do the cards you issue belong to? | supported_cards_and_currencies | 0.4699000120162964 | False |

Many misses are intents the dataset itself confuses (e.g. get_physical_card vs order_physical_card). Check `queue_correct`: a wrong intent in the right queue still routes the customer correctly.
