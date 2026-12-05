# Testing Evidence (Phase 5)

## Summary
* **Representative Manual Suite Size:** 24 custom queries across 5 stress categories (`Standard`, `Typo`, `Short`, `Ambiguous`, `Out-of-Domain`).
* **Exact Intent / OOD Guard Pass Rate:** **17/24 (70.8%)**.
* **Standard Queries Queue-Level Accuracy:** **12/12 (100.0%)** — every standard query routed to the correct operational support desk even when a sibling intent ranked #1.
* **Low-Confidence Guardrail:** Heavy-typo queries (`0.1628`, `0.2969`) and the out-of-domain weather query (`0.3245`) all fell below the `0.45` threshold and were routed to **Manual Triage (Low Confidence)**.

## 24-Query Testing Evidence Table

| group | query | expected_intent | predicted_intent | confidence | support_queue | low_conf_flag | pass |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Standard | I ordered my card two weeks ago and it has not arrived yet. | card_arrival | card_arrival | 0.8783 | Card Operations & Delivery | False | True |
| Standard | How do I activate the new debit card I just received in the mail? | activate_my_card | activate_my_card | 0.8957 | Card Operations & Delivery | False | True |
| Standard | Can I add my card to Apple Pay on my phone? | apple_pay_or_google_pay | apple_pay_or_google_pay | 0.726 | Card Operations & Delivery | False | True |
| Standard | Someone used my card online without my permission, please block it! | compromised_card | compromised_card | 0.8285 | Fraud, Disputes & Security | False | True |
| Standard | The ATM swallowed my card and did not give it back. | card_swallowed | card_swallowed | 0.9592 | Fraud, Disputes & Security | False | True |
| Standard | I was charged twice for the same coffee shop purchase. | transaction_charged_twice | transaction_charged_twice | 0.994 | Fraud, Disputes & Security | False | True |
| Standard | My bank transfer to a friend has been pending since yesterday. | pending_transfer | pending_transfer | 0.8901 | Transfers, Deposits & Top-Ups | False | True |
| Standard | I topped up my account by card and the money has not shown up. | pending_top_up | topping_up_by_card | 0.7203 | Transfers, Deposits & Top-Ups | False | False |
| Standard | Why was I charged a fee for paying with my card abroad? | card_payment_fee_charged | transfer_fee_charged | 0.5483 | Fees, Refunds & FX | False | False |
| Standard | I cancelled an order last week and my refund is still missing. | Refund_not_showing_up | request_refund | 0.5331 | Fees, Refunds & FX | False | False |
| Standard | The app keeps rejecting my passport when I try to verify my identity. | unable_to_verify_identity | unable_to_verify_identity | 0.9846 | Account, Identity & Eligibility | False | True |
| Standard | I forgot my app passcode and cannot log in. | passcode_forgotten | passcode_forgotten | 0.9989 | Account, Identity & Eligibility | False | True |
| Typo | my crad was declned at the grocrey store even tho i have mony | declined_card_payment | transfer_not_received_by_recipient | 0.1628 | Manual Triage (Low Confidence) | True | False |
| Typo | atm only gav me 20 insted of 50 dollrs | wrong_amount_of_cash_received | wrong_amount_of_cash_received | 0.6886 | Fraud, Disputes & Security | False | True |
| Typo | wanna chang my pin numbr plz | change_pin | change_pin | 0.8886 | Card Operations & Delivery | False | True |
| Typo | recieved a wierd chrage on my statemnt | extra_charge_on_statement | transaction_charged_twice | 0.2969 | Manual Triage (Low Confidence) | True | False |
| Short | activate card | activate_my_card | activate_my_card | 0.9991 | Card Operations & Delivery | False | True |
| Short | lost my card | lost_or_stolen_card | lost_or_stolen_card | 0.9271 | Fraud, Disputes & Security | False | True |
| Short | exchange rate today | exchange_rate | exchange_rate | 0.7174 | Fees, Refunds & FX | False | True |
| Short | close my account | terminate_account | terminate_account | 0.9988 | Account, Identity & Eligibility | False | True |
| Ambiguous | I lost my wallet on the bus with my phone and card inside. | lost_or_stolen_card | lost_or_stolen_phone | 0.6209 | Fraud, Disputes & Security | False | False |
| Ambiguous | My card did not work at the terminal and the payment failed. | card_not_working | declined_card_payment | 0.7778 | Fraud, Disputes & Security | False | False |
| Ambiguous | I sent money two days ago and they still do not have it. | transfer_not_received_by_recipient | transfer_not_received_by_recipient | 0.662 | Transfers, Deposits & Top-Ups | False | True |
| Out-of-Domain | What is the weather forecast in Islamabad tomorrow morning? | OUT_OF_DOMAIN | card_delivery_estimate | 0.3245 | Manual Triage (Low Confidence) | True | True |
