"""Download, validate, minimally preprocess, and split the BANKING77 dataset."""

from __future__ import annotations

import re
from pathlib import Path
import pandas as pd
import requests
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DATASET_URLS = {
    "train.csv": [
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/train.csv",
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/main/banking_data/train.csv",
    ],
    "test.csv": [
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/test.csv",
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/main/banking_data/test.csv",
    ],
    "categories.json": [
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data/categories.json",
        "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/main/banking_data/categories.json",
    ],
}


def download_file(filename: str, urls: list[str], dest_dir: Path) -> Path:
    """Download a file from the first reachable URL if not already cached locally."""
    dest_path = dest_dir / filename
    if dest_path.exists() and dest_path.stat().st_size > 0:
        print(f"[skip] {dest_path.name} already exists ({dest_path.stat().st_size:,} bytes)")
        return dest_path

    for url in urls:
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            dest_path.write_bytes(response.content)
            print(f"[ok] Downloaded {filename} from {url} ({len(response.content):,} bytes)")
            return dest_path

    raise RuntimeError(f"Failed to download {filename} from all candidate URLs.")


def clean_text(text: str) -> str:
    """Apply minimal normalization suitable for both TF-IDF and transformer encoders."""
    if not isinstance(text, str):
        return ""
    return re.sub(r"\s+", " ", text.strip().lower())


def summarize_and_clean(df: pd.DataFrame, split_name: str, drop_dupes: bool = False) -> pd.DataFrame:
    """Report data quality checks and normalize text without altering original test labels."""
    nulls = int(df.isna().sum().sum())
    exact_dupes = int(df.duplicated(subset=["text", "category"]).sum())
    text_dupes = int(df.duplicated(subset=["text"]).sum())

    cleaned = df.copy()
    cleaned["raw_text"] = cleaned["text"]
    cleaned["text"] = cleaned["text"].map(clean_text)
    cleaned["category"] = cleaned["category"].astype(str).str.strip()

    empty_after_clean = int((cleaned["text"] == "").sum())
    cleaned_exact_dupes = int(cleaned.duplicated(subset=["text", "category"]).sum())

    print(
        f"[{split_name}] rows={len(cleaned)}, nulls={nulls}, empty={empty_after_clean}, "
        f"exact_dupes_raw={exact_dupes}, exact_dupes_clean={cleaned_exact_dupes}, "
        f"text_dupes_raw={text_dupes}"
    )

    if drop_dupes and cleaned_exact_dupes > 0:
        before = len(cleaned)
        cleaned = cleaned.drop_duplicates(subset=["text", "category"]).reset_index(drop=True)
        print(f"[{split_name}] dropped {before - len(cleaned)} exact duplicate rows")

    return cleaned


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    for fname, urls in DATASET_URLS.items():
        download_file(fname, urls, RAW_DIR)

    raw_train = pd.read_csv(RAW_DIR / "train.csv")
    raw_test = pd.read_csv(RAW_DIR / "test.csv")

    print(f"Raw columns (train): {list(raw_train.columns)} | shape: {raw_train.shape}")
    print(f"Raw columns (test):  {list(raw_test.columns)} | shape: {raw_test.shape}")
    print(f"Unique intents (train): {raw_train['category'].nunique()} | (test): {raw_test['category'].nunique()}")

    # Keep test set untouched in terms of row drops; normalize text consistently.
    train_clean = summarize_and_clean(raw_train, "train_full", drop_dupes=True)
    test_clean = summarize_and_clean(raw_test, "test", drop_dupes=False)

    # Check overlap between train_full and test after normalization
    overlap = set(train_clean["text"]).intersection(set(test_clean["text"]))
    print(f"[leakage check] normalized text overlap between train and test: {len(overlap)}")

    train_split, val_split = train_test_split(
        train_clean,
        test_size=0.15,
        random_state=42,
        stratify=train_clean["category"],
    )

    train_split = train_split.reset_index(drop=True)
    val_split = val_split.reset_index(drop=True)

    train_split.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_split.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_clean.to_csv(PROCESSED_DIR / "test.csv", index=False)

    print(
        f"[saved] train={len(train_split)}, val={len(val_split)}, test={len(test_clean)} "
        f"-> {PROCESSED_DIR}"
    )


if __name__ == "__main__":
    main()
