"""
SHAP-based explainability for the depression classifier.
Highlights which words/phrases drive the prediction — critical for clinical trust.
"""

from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def explain_with_shap(model, texts: list[str], labels: list[int], n_samples: int = 100):
    """
    Generate SHAP word importance explanations for TF-IDF + LR model.

    Why SHAP for clinical NLP:
    - Unlike LIME (local approximation), SHAP provides globally consistent feature attributions
    - Clinicians need to understand WHY the model flagged a text as depressive
    - SHAP values satisfy the efficiency, symmetry, and linearity axioms (Shapley, 1953)
    """
    import shap

    # Use LinearExplainer for TF-IDF + LR (exact SHAP values, not approximation)
    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]

    X = tfidf.transform(texts[:n_samples])
    feature_names = tfidf.get_feature_names_out()

    explainer = shap.LinearExplainer(clf, X, feature_perturbation="interventional")
    shap_values = explainer.shap_values(X)

    print(f"\nTop depression-indicative words (SHAP):")
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_idx = mean_shap.argsort()[-20:][::-1]
    for idx in top_idx:
        print(f"  {feature_names[idx]:30s} SHAP={mean_shap[idx]:.4f}")

    return shap_values, feature_names


def plot_shap_summary(shap_values, feature_names, save_path: str = "results/shap_summary.png"):
    """Bar chart of top 20 most impactful features globally."""
    mean_shap = np.abs(shap_values).mean(axis=0)
    top_idx = mean_shap.argsort()[-20:][::-1]
    top_features = [feature_names[i] for i in top_idx]
    top_values = mean_shap[top_idx]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(20), top_values[::-1], color="steelblue", alpha=0.8)
    ax.set_yticks(range(20))
    ax.set_yticklabels(top_features[::-1])
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_title("Top 20 Depression-Indicative Features (SHAP)")
    ax.axvline(x=0, color="black", linewidth=0.5)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"SHAP summary plot saved to {save_path}")
    plt.close()


def explain_single_prediction(model, text: str, n_top: int = 10) -> dict:
    """
    Explain a single prediction — for clinical transparency.
    Returns which words pushed toward 'depressed' vs 'not depressed'.
    """
    import shap

    tfidf = model.named_steps["tfidf"]
    clf = model.named_steps["clf"]
    feature_names = tfidf.get_feature_names_out()

    X = tfidf.transform([text])
    explainer = shap.LinearExplainer(clf, X, feature_perturbation="interventional")
    shap_vals = explainer.shap_values(X)[0]

    # Get words present in this text
    nonzero_idx = X.nonzero()[1]
    word_shap = [(feature_names[i], shap_vals[i]) for i in nonzero_idx]
    word_shap.sort(key=lambda x: abs(x[1]), reverse=True)

    prediction = model.predict([text])[0]
    confidence = model.predict_proba([text])[0][1]

    return {
        "text": text,
        "prediction": "depressed" if prediction == 1 else "not depressed",
        "confidence": round(float(confidence), 3),
        "top_features": [
            {"word": w, "shap_value": round(float(v), 4), "direction": "→depressed" if v > 0 else "→not_depressed"}
            for w, v in word_shap[:n_top]
        ],
    }
