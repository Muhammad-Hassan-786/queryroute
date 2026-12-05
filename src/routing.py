"""Map all 77 BANKING77 intents to operational banking support queues."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_CONFIDENCE_THRESHOLD = 0.45

INTENT_TO_QUEUE: dict[str, str] = {
    # 1. Card Operations & Delivery
    "activate_my_card": "Card Operations & Delivery",
    "apple_pay_or_google_pay": "Card Operations & Delivery",
    "atm_support": "Card Operations & Delivery",
    "card_about_to_expire": "Card Operations & Delivery",
    "card_acceptance": "Card Operations & Delivery",
    "card_arrival": "Card Operations & Delivery",
    "card_delivery_estimate": "Card Operations & Delivery",
    "card_linking": "Card Operations & Delivery",
    "card_not_working": "Card Operations & Delivery",
    "change_pin": "Card Operations & Delivery",
    "contactless_not_working": "Card Operations & Delivery",
    "disposable_card_limits": "Card Operations & Delivery",
    "get_disposable_virtual_card": "Card Operations & Delivery",
    "get_physical_card": "Card Operations & Delivery",
    "getting_spare_card": "Card Operations & Delivery",
    "getting_virtual_card": "Card Operations & Delivery",
    "order_physical_card": "Card Operations & Delivery",
    "pin_blocked": "Card Operations & Delivery",
    "virtual_card_not_working": "Card Operations & Delivery",
    "visa_or_mastercard": "Card Operations & Delivery",
    # 2. Fraud, Disputes & Urgent Security
    "card_payment_not_recognised": "Fraud, Disputes & Security",
    "card_swallowed": "Fraud, Disputes & Security",
    "cash_withdrawal_not_recognised": "Fraud, Disputes & Security",
    "compromised_card": "Fraud, Disputes & Security",
    "declined_card_payment": "Fraud, Disputes & Security",
    "declined_cash_withdrawal": "Fraud, Disputes & Security",
    "direct_debit_payment_not_recognised": "Fraud, Disputes & Security",
    "lost_or_stolen_card": "Fraud, Disputes & Security",
    "lost_or_stolen_phone": "Fraud, Disputes & Security",
    "pending_card_payment": "Fraud, Disputes & Security",
    "pending_cash_withdrawal": "Fraud, Disputes & Security",
    "reverted_card_payment?": "Fraud, Disputes & Security",
    "transaction_charged_twice": "Fraud, Disputes & Security",
    "wrong_amount_of_cash_received": "Fraud, Disputes & Security",
    # 3. Transfers, Deposits & Top-Ups
    "automatic_top_up": "Transfers, Deposits & Top-Ups",
    "balance_not_updated_after_bank_transfer": "Transfers, Deposits & Top-Ups",
    "balance_not_updated_after_cheque_or_cash_deposit": "Transfers, Deposits & Top-Ups",
    "beneficiary_not_allowed": "Transfers, Deposits & Top-Ups",
    "cancel_transfer": "Transfers, Deposits & Top-Ups",
    "declined_transfer": "Transfers, Deposits & Top-Ups",
    "failed_transfer": "Transfers, Deposits & Top-Ups",
    "pending_top_up": "Transfers, Deposits & Top-Ups",
    "pending_transfer": "Transfers, Deposits & Top-Ups",
    "receiving_money": "Transfers, Deposits & Top-Ups",
    "top_up_by_cash_or_cheque": "Transfers, Deposits & Top-Ups",
    "top_up_failed": "Transfers, Deposits & Top-Ups",
    "top_up_limits": "Transfers, Deposits & Top-Ups",
    "top_up_reverted": "Transfers, Deposits & Top-Ups",
    "topping_up_by_card": "Transfers, Deposits & Top-Ups",
    "transfer_into_account": "Transfers, Deposits & Top-Ups",
    "transfer_not_received_by_recipient": "Transfers, Deposits & Top-Ups",
    "transfer_timing": "Transfers, Deposits & Top-Ups",
    "verify_top_up": "Transfers, Deposits & Top-Ups",
    # 4. Fees, Refunds & Foreign Exchange
    "Refund_not_showing_up": "Fees, Refunds & FX",
    "card_payment_fee_charged": "Fees, Refunds & FX",
    "card_payment_wrong_exchange_rate": "Fees, Refunds & FX",
    "cash_withdrawal_charge": "Fees, Refunds & FX",
    "exchange_charge": "Fees, Refunds & FX",
    "exchange_rate": "Fees, Refunds & FX",
    "exchange_via_app": "Fees, Refunds & FX",
    "extra_charge_on_statement": "Fees, Refunds & FX",
    "fiat_currency_support": "Fees, Refunds & FX",
    "request_refund": "Fees, Refunds & FX",
    "supported_cards_and_currencies": "Fees, Refunds & FX",
    "top_up_by_bank_transfer_charge": "Fees, Refunds & FX",
    "top_up_by_card_charge": "Fees, Refunds & FX",
    "transfer_fee_charged": "Fees, Refunds & FX",
    "wrong_exchange_rate_for_cash_withdrawal": "Fees, Refunds & FX",
    # 5. Account, Identity & Eligibility (KYC)
    "age_limit": "Account, Identity & Eligibility",
    "country_support": "Account, Identity & Eligibility",
    "edit_personal_details": "Account, Identity & Eligibility",
    "passcode_forgotten": "Account, Identity & Eligibility",
    "terminate_account": "Account, Identity & Eligibility",
    "unable_to_verify_identity": "Account, Identity & Eligibility",
    "verify_my_identity": "Account, Identity & Eligibility",
    "verify_source_of_funds": "Account, Identity & Eligibility",
    "why_verify_identity": "Account, Identity & Eligibility",
}

QUEUE_SLA = {
    "Fraud, Disputes & Security": "Priority 1 (Immediate / Security Desk)",
    "Card Operations & Delivery": "Priority 2 (Card Support Desk)",
    "Transfers, Deposits & Top-Ups": "Priority 2 (Payments & Transfers Desk)",
    "Fees, Refunds & FX": "Priority 3 (Billing & FX Desk)",
    "Account, Identity & Eligibility": "Priority 3 (Account & KYC Desk)",
    "Manual Triage (Low Confidence)": "Fallback (Human Triage Agent)",
}


def route_intent(
    intent: str,
    confidence: float,
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
) -> tuple[str, str, bool]:
    """Return (support_queue, sla_priority, is_low_confidence) for a predicted intent."""
    if confidence < threshold:
        queue = "Manual Triage (Low Confidence)"
        return queue, QUEUE_SLA[queue], True

    queue = INTENT_TO_QUEUE.get(intent, "Manual Triage (Low Confidence)")
    return queue, QUEUE_SLA[queue], False


def verify_coverage() -> None:
    """Validate that INTENT_TO_QUEUE covers every category in data/raw/categories.json."""
    categories_path = Path(__file__).resolve().parent.parent / "data" / "raw" / "categories.json"
    categories = set(json.loads(categories_path.read_text(encoding="utf-8")))
    mapped = set(INTENT_TO_QUEUE.keys())
    missing = sorted(categories - mapped)
    extra = sorted(mapped - categories)
    assert not missing and not extra, f"Mismatch -> missing={missing}, extra={extra}"
    print(f"[ok] Verified all {len(categories)} BANKING77 intents mapped across {len(set(INTENT_TO_QUEUE.values()))} queues.")


if __name__ == "__main__":
    verify_coverage()
