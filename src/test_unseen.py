"""Verify brand-new, unseen queries not present anywhere in train, val, or test."""

import sys
from pathlib import Path
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from predictor import QueryRoutePredictor

train = pd.read_csv("data/processed/train.csv")
val = pd.read_csv("data/processed/val.csv")
test = pd.read_csv("data/processed/test.csv")
all_seen = set(train["text"]).union(set(val["text"])).union(set(test["text"]))

queries = [
    ("Card Swallowed", "My debit card got stuck inside the cash machine on main street and it will not eject"),
    ("Fraud / Compromised", "I noticed an unauthorized charge from a store in London that I never visited"),
    ("Google Pay", "Can I connect my bank card to Google Wallet on my Samsung Galaxy?"),
    ("Exchange Rate", "What is the current conversion rate if I want to swap USD to Euros?"),
    ("Card Activation", "I just received my physical card in the mail, how do I start using it?"),
    ("Transfer Missing", "I wire transferred money to my brother yesterday morning but he has not gotten it yet"),
    ("Fee Dispute", "Why did your service deduct an unexpected international fee from my account?"),
    ("Identity Verification", "The app is declining my driver license scan during the registration process"),
    ("Account Termination", "I want to permanently close down my bank account with you guys"),
    ("ATM Shortage", "The cash dispenser only gave me forty pounds even though I withdrew a hundred"),
    ("Typo Card", "my debet crd is not wrking at the store pos mashine"),
    ("Typo ATM", "atm did not giv me my cach"),
    ("Short Query", "block card immediately"),
    ("Short Query", "pin reset"),
    ("Short Query", "wire timing"),
    ("Ambiguous", "I dropped my purse with both my phone and wallet inside while riding the subway"),
    ("Out of Domain", "Can you tell me the recipe for making authentic Italian pasta at home?"),
    ("Out of Domain", "How do I fix a flat tire on a mountain bicycle?")
]

p = QueryRoutePredictor()
print(f"Total dataset queries in train/val/test: {len(all_seen)}")
print(f"=== Testing {len(queries)} Brand New Unseen Queries ===\n")

for label, q in queries:
    is_seen = q.strip().lower() in all_seen
    res = p.predict(q)
    top2 = [f"{lbl} ({prob:.1%})" for lbl, prob in res.top_k[:2]]
    print(f"[{label}] (In dataset? {is_seen})")
    print(f"  Input: \"{q}\"")
    print(f"  Prediction: {res.predicted_intent} ({res.confidence:.1%})")
    print(f"  Top 2: {', '.join(top2)}")
    print(f"  Queue: {res.support_queue} (Low-Conf Flag: {res.is_low_confidence})\n")
