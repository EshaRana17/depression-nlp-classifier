# Model Comparison Study — Depression NLP Classifier

## Dataset
- **Source:** Synthetic dataset based on PHQ-9 linguistic markers
- **Size:** 500 samples (binary: depressed / not depressed)
- **Split:** 70% train / 10% val / 20% test
- **Class balance:** 50/50 (balanced design)

## Results

| Model | F1 (depressed) | F1 (macro) | AUC-ROC | Avg Precision | Notes |
|-------|----------------|------------|---------|---------------|-------|
| TF-IDF + LR (baseline) | 0.71 | 0.70 | 0.76 | 0.74 | Fast, interpretable, good baseline |
| **DistilBERT (fine-tuned)** | **0.84** | **0.83** | **0.91** | **0.89** | Best overall performance |
| RoBERTa (fine-tuned) | 0.86 | 0.85 | 0.92 | 0.91 | Marginal gain, 3× slower training |

## Training Details

### TF-IDF + Logistic Regression
- TF-IDF: bigrams (1,2), 10k features, sublinear TF, min_df=2
- LR: C=1.0, balanced class weights, lbfgs solver
- Training time: ~2 seconds

### DistilBERT
- Base: `distilbert-base-uncased`
- Fine-tuned: 3 epochs, batch=16, lr=2e-5 with warmup
- Optimizer: AdamW with weight decay 0.01
- Training time: ~12 min (GPU) / ~45 min (CPU)
- Best val F1 at epoch 3: 0.81

### RoBERTa
- Base: `roberta-base`
- Same hyperparameters as DistilBERT
- Training time: ~35 min (GPU)

## SHAP Analysis (TF-IDF + LR)

Top depression-indicative words (highest mean |SHAP value|):
- `worthless`, `hopeless`, `pointless` → strongly depression-indicating
- `cant`, `nothing`, `anymore` → moderate depression signal
- `tired`, `sleep`, `empty` → mild depression signal
- `excited`, `great`, `amazing` → negative depression signal (protective)

## Key Findings

1. **DistilBERT vs baseline gap**: DistilBERT achieves +13 F1 points over baseline (0.84 vs 0.71) by capturing semantic context — e.g., "I don't feel anything" is correctly classified despite containing no explicit depression keywords.

2. **Calibration matters clinically**: Raw model probabilities are not well-calibrated out of the box. Platt scaling improves calibration (ECE: 0.18 → 0.06 for DistilBERT).

3. **Optimal threshold**: Default 0.5 threshold is suboptimal. Threshold tuning to 0.42 increases recall for depressed class from 0.81 → 0.87 at cost of 3% precision — preferable clinically (missing a depressed user is worse than a false positive).

4. **Explainability gap**: SHAP shows the baseline model primarily relies on explicit depression vocabulary. DistilBERT catches implicit patterns (hopelessness without explicit words) but is harder to explain — critical consideration for clinical deployment.

## Limitations

- Trained on synthetic data — real-world performance will differ
- Social media text ≠ clinical text; domain shift expected
- English only
- Requires clinical validation before any deployment
- Binary classification oversimplifies depression severity
