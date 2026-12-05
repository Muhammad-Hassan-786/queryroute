"""Run a curated 24-query manual test suite covering standard, typo, short, ambiguous, and OOD queries."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from predictor import QueryRoutePredictor

BASE_DIR = Path(__file__).resolve().parent.parent
REPORT_DIR = BASE_DIR / "report"

TEST_CASES = [
    # Standard clear queries across all 5 support queues
    ("Standard", "I ordered my card two weeks ago and it has not arrived yet.", "card_arrival"),
    ("Standard", "How do I activate the new debit card I just received in the mail?", "activate_my_card"),
    ("Standard", "Can I add my card to Apple Pay on my phone?", "apple_pay_or_google_pay"),
    ("Standard", "Someone used my card online without my permission, please block it!", "compromised_card"),
    ("Standard", "The ATM swallowed my card and did not give it back.", "card_swallowed"),
    ("Standard", "I was charged twice for the same coffee shop purchase.", "transaction_charged_twice"),
    ("Standard", "My bank transfer to a friend has been pending since yesterday.", "pending_transfer"),
    ("Standard", "I topped up my account by card and the money has not shown up.", "pending_top_up"),
    ("Standard", "Why was I charged a fee for paying with my card abroad?", "card_payment_fee_charged"),
    ("Standard", "I cancelled an order last week and my refund is still missing.", "Refund_not_showing_up"),
    ("Standard", "The app keeps rejecting my passport when I try to verify my identity.", "unable_to_verify_identity"),
    ("Standard", "I forgot my app passcode and cannot log in.", "passcode_forgotten"),
    # Typos & informal phrasing
    ("Typo", "my crad was declned at the grocrey store even tho i have mony", "declined_card_payment"),
    ("Typo", "atm only gav me 20 insted of 50 dollrs", "wrong_amount_of_cash_received"),
    ("Typo", "wanna chang my pin numbr plz", "change_pin"),
    ("Typo", "recieved a wierd chrage on my statemnt", "extra_charge_on_statement"),
    # Very short queries (2-4 words)
    ("Short", "activate card", "activate_my_card"),
    ("Short", "lost my card", "lost_or_stolen_card"),
    ("Short", "exchange rate today", "exchange_rate"),
    ("Short", "close my account", "terminate_account"),
    # Ambiguous / overlapping intents
    ("Ambiguous", "I lost my wallet on the bus with my phone and card inside.", "lost_or_stolen_card"),
    ("Ambiguous", "My card did not work at the terminal and the payment failed.", "card_not_working"),
    ("Ambiguous", "I sent money two days ago and they still do not have it.", "transfer_not_received_by_recipient"),
    # Out-of-domain / gibberish (should trigger low-confidence manual triage)
    ("Out-of-Domain", "What is the weather forecast in Islamabad tomorrow morning?", "OUT_OF_DOMAIN"),
]


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    predictor = QueryRoutePredictor()

    rows = []
    for group, query, expected in TEST_CASES:
        res = predictor.predict(query, top_k=3)
        top3_str = ", ".join(f"{lbl} ({prob:.1%})" for lbl, prob in res.top_k)
        match = (
            res.is_low_confidence
            if expected == "OUT_OF_DOMAIN"
            else (res.predicted_intent == expected)
        )
        rows.append(
            {
                "group": group,
                "query": query,
                "expected_intent": expected,
                "predicted_intent": res.predicted_intent,
                "confidence": round(res.confidence, 4),
                "support_queue": res.support_queue,
                "low_conf_flag": res.is_low_confidence,
                "pass": match,
                "top_3": top3_str,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(REPORT_DIR / "manual_test_results.csv", index=False)

    passed = int(df["pass"].sum())
    print(f"Passed {passed}/{len(df)} manual test cases ({passed/len(df):.1%})")
    print(df[["group", "expected_intent", "predicted_intent", "confidence", "low_conf_flag", "pass"]].to_string(index=False))


if __name__ == "__main__":
    main()
