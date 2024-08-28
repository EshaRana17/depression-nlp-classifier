"""
Training pipeline: TF-IDF+LR baseline, DistilBERT, and RoBERTa fine-tuning.
Saves all models and logs metrics for comparison study.
"""

from __future__ import annotations
import json
import os
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score, f1_score
from sklearn.pipeline import Pipeline
import joblib

from src.preprocess import load_and_split, get_class_weights

RESULTS_DIR = Path("results")
MODELS_DIR = Path("models")


def train_tfidf_baseline(train: pd.DataFrame, val: pd.DataFrame, test: pd.DataFrame) -> Dict:
    """TF-IDF bigrams + Logistic Regression with calibration."""
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=10000,
            sublinear_tf=True,
            min_df=2,
        )),
        ("clf", LogisticRegression(
            C=1.0,
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
        )),
    ])

    pipeline.fit(train["text"], train["label"])
    test_preds = pipeline.predict(test["text"])
    test_proba = pipeline.predict_proba(test["text"])[:, 1]

    metrics = {
        "model": "TF-IDF + Logistic Regression",
        "f1_macro": round(f1_score(test["label"], test_preds, average="macro"), 4),
        "f1_depressed": round(f1_score(test["label"], test_preds, pos_label=1), 4),
        "auc_roc": round(roc_auc_score(test["label"], test_proba), 4),
        "accuracy": round((test_preds == test["label"].values).mean(), 4),
    }

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "tfidf_lr.joblib")
    print(f"\nBaseline results: {metrics}")
    print(classification_report(test["label"], test_preds, target_names=["not_depressed", "depressed"]))
    return metrics


def train_distilbert(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    epochs: int = 3,
    batch_size: int = 16,
    model_name: str = "distilbert-base-uncased",
) -> Dict:
    """Fine-tune DistilBERT for binary depression classification."""
    import torch
    from torch.utils.data import Dataset, DataLoader
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )
    from torch.optim import AdamW

    class DepressionDataset(Dataset):
        def __init__(self, texts, labels, tokenizer, max_len=128):
            self.encodings = tokenizer(
                list(texts), truncation=True, padding=True,
                max_length=max_len, return_tensors="pt"
            )
            self.labels = torch.tensor(list(labels), dtype=torch.long)

        def __len__(self): return len(self.labels)
        def __getitem__(self, i): return {k: v[i] for k, v in self.encodings.items()}, self.labels[i]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    train_ds = DepressionDataset(train["text"], train["label"], tokenizer)
    val_ds = DepressionDataset(val["text"], val["label"], tokenizer)
    test_ds = DepressionDataset(test["text"], test["label"], tokenizer)

    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=batch_size)
    test_dl = DataLoader(test_ds, batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=len(train_dl), num_training_steps=len(train_dl) * epochs
    )

    history = []
    for epoch in range(epochs):
        model.train()
        total_loss, correct = 0, 0
        for batch_inputs, batch_labels in train_dl:
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            batch_labels = batch_labels.to(device)
            outputs = model(**batch_inputs, labels=batch_labels)
            outputs.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            total_loss += outputs.loss.item()
            correct += (outputs.logits.argmax(-1) == batch_labels).sum().item()

        train_acc = correct / len(train_ds)
        # Validation
        model.eval()
        val_preds, val_true = [], []
        with torch.no_grad():
            for batch_inputs, batch_labels in val_dl:
                batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
                outputs = model(**batch_inputs)
                val_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
                val_true.extend(batch_labels.numpy())
        val_f1 = f1_score(val_true, val_preds, average="macro")
        epoch_metrics = {"epoch": epoch + 1, "train_loss": round(total_loss / len(train_dl), 4),
                         "train_acc": round(train_acc, 4), "val_f1": round(val_f1, 4)}
        history.append(epoch_metrics)
        print(f"Epoch {epoch+1}/{epochs} | Loss: {epoch_metrics['train_loss']} | Val F1: {val_f1:.4f}")

    # Test evaluation
    model.eval()
    test_preds, test_proba_list, test_true = [], [], []
    with torch.no_grad():
        for batch_inputs, batch_labels in test_dl:
            batch_inputs = {k: v.to(device) for k, v in batch_inputs.items()}
            outputs = model(**batch_inputs)
            proba = torch.softmax(outputs.logits, dim=-1)[:, 1].cpu().numpy()
            test_preds.extend(outputs.logits.argmax(-1).cpu().numpy())
            test_proba_list.extend(proba)
            test_true.extend(batch_labels.numpy())

    metrics = {
        "model": f"DistilBERT ({model_name})",
        "f1_macro": round(f1_score(test_true, test_preds, average="macro"), 4),
        "f1_depressed": round(f1_score(test_true, test_preds, pos_label=1), 4),
        "auc_roc": round(roc_auc_score(test_true, test_proba_list), 4),
        "accuracy": round(np.mean(np.array(test_preds) == np.array(test_true)), 4),
        "training_history": history,
    }

    MODELS_DIR.mkdir(exist_ok=True)
    model.save_pretrained(str(MODELS_DIR / "distilbert_depression"))
    tokenizer.save_pretrained(str(MODELS_DIR / "distilbert_depression"))
    print(f"\nDistilBERT results: {metrics}")
    return metrics


def run_comparison_study(data_path: str = "data/synthetic_depression_dataset.csv"):
    """Run full model comparison and save results."""
    train, val, test = load_and_split(data_path)
    all_results = []

    print("\n=== TF-IDF + LR Baseline ===")
    all_results.append(train_tfidf_baseline(train, val, test))

    print("\n=== DistilBERT Fine-tuning ===")
    all_results.append(train_distilbert(train, val, test))

    RESULTS_DIR.mkdir(exist_ok=True)
    with open(RESULTS_DIR / "comparison_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {RESULTS_DIR}/comparison_results.json")
    return all_results


if __name__ == "__main__":
    run_comparison_study()
