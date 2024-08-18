"""
Text preprocessing for depression NLP classification.
Handles cleaning, tokenization, and feature preparation.
"""

import re
import string
from typing import List, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)          # remove URLs
    text = re.sub(r"@\w+|#\w+", " ", text)                # remove mentions/hashtags
    text = re.sub(r"[^a-zA-Z\s']", " ", text)             # keep letters and apostrophes
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_and_split(
    csv_path: str,
    text_col: str = "text",
    label_col: str = "label",
    test_size: float = 0.2,
    val_size: float = 0.1,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(csv_path)
    df[text_col] = df[text_col].apply(clean_text)
    df = df.dropna(subset=[text_col, label_col])

    train_val, test = train_test_split(df, test_size=test_size, random_state=random_state, stratify=df[label_col])
    train, val = train_test_split(train_val, test_size=val_size / (1 - test_size), random_state=random_state, stratify=train_val[label_col])

    print(f"Train: {len(train)} | Val: {len(val)} | Test: {len(test)}")
    print(f"Class balance (train): {train[label_col].value_counts().to_dict()}")
    return train, val, test


def get_class_weights(labels: List[int]) -> dict:
    """Compute inverse-frequency class weights for imbalanced datasets."""
    from collections import Counter
    counts = Counter(labels)
    total = len(labels)
    return {cls: total / (len(counts) * count) for cls, count in counts.items()}
