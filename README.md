# Credit Card Fraud Detection (Imbalanced Learning)

An end-to-end financial fraud detection pipeline built with **Python**, **Scikit-Learn**, and **Matplotlib** to handle severe class imbalance (0.8% fraud prevalence) using cost-sensitive learning (`class_weight="balanced"`), Precision-Recall AUC evaluation, and F1-optimal decision threshold tuning.

## Pipeline Architecture
```mermaid
flowchart LR
    A[Transaction Telemetry<br/>25k Samples • 0.8% Fraud] --> B[Stratified Split & Scaling<br/>StandardScaler]
    B --> C[Cost-Sensitive Random Forest<br/>class_weight='balanced']
    C --> D[Threshold Optimization<br/>PR-AUC & F1 Maximization]
```

## Model Evaluation Output
![Credit Card Fraud Detection Evaluation](<img width="507" height="214" alt="image" src="https://github.com/user-attachments/assets/f05e3df0-6d92-4676-abb9-9b80ac78ca98" />
)

## Project Structure
* `src/fraud_detection.py` — Simulates highly imbalanced transaction data, trains a cost-sensitive `RandomForestClassifier`, computes the Precision-Recall curve, finds the decision threshold that maximizes F1-Score, and generates the diagnostic report (`fraud_evaluation_report.png`).
* `requirements.txt` — Project dependencies.

## Key Technical Highlights
* **Imbalance-Aware Metrics:** Evaluates performance using **PR-AUC (Average Precision)**, **Precision**, and **Recall** instead of misleading raw accuracy.
* **Cost-Sensitive Learning:** Applies inverse class-frequency weighting during tree construction so minority fraud patterns are penalized properly.
* **Post-Processing Threshold Tuning:** Moves beyond the default `0.50` cutoff by scanning the Precision-Recall curve to select the operating threshold that balances fraud capture rate against false-positive customer friction.

## How to Run Locally
```bash
git clone [https://github.com/oscarmm532-hub/credit-card-fraud-detection.git](https://github.com/oscarmm532-hub/credit-card-fraud-detection.git)
cd credit-card-fraud-detection
pip install -r requirements.txt
python src/fraud_detection.py
```
