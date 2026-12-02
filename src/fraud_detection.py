import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def generate_transaction_data(n_samples=25000):
  """Simula transacciones financieras altamente desbalanceadas (0.8% fraude)."""
  X, y = make_classification(
      n_samples=n_samples,
      n_features=12,
      n_informative=8,
      n_redundant=2,
      n_clusters_per_class=2,
      weights=[0.992, 0.008],
      flip_y=0.002,
      random_state=42,
  )

  feature_names = [
      "tx_amount_z",
      "time_since_last_tx",
      "merchant_risk_score",
      "geo_distance_km",
      "card_present_ratio",
      "night_tx_velocity",
      "cross_border_flag",
      "device_trust_score",
      "v1_pca",
      "v2_pca",
      "v3_pca",
      "v4_pca",
  ]
  df = pd.DataFrame(X, columns=feature_names)
  df["is_fraud"] = y
  return df


def run_fraud_pipeline():
  df = generate_transaction_data()
  X = df.drop(columns=["is_fraud"])
  y = df["is_fraud"]

  X_train, X_test, y_train, y_test = train_test_split(
      X, y, test_size=0.25, stratify=y, random_state=42
  )

  scaler = StandardScaler()
  X_train_scaled = scaler.fit_transform(X_train)
  X_test_scaled = scaler.transform(X_test)

  # Entrenamiento con ponderación inversa para mitigar el desbalanceo (0.8% fraude)
  model = RandomForestClassifier(
      n_estimators=200,
      max_depth=10,
      class_weight="balanced",
      random_state=42,
      n_jobs=-1,
  )
  model.fit(X_train_scaled, y_train)

  y_probs = model.predict_proba(X_test_scaled)[:, 1]
  pr_auc = average_precision_score(y_test, y_probs)

  # Optimización del umbral de decisión maximizando el F1-Score
  precisions, recalls, thresholds = precision_recall_curve(y_test, y_probs)
  f1_scores = (
      2
      * (precisions[:-1] * recalls[:-1])
      / np.maximum(precisions[:-1] + recalls[:-1], 1e-8)
  )
  best_idx = np.argmax(f1_scores)
  optimal_threshold = thresholds[best_idx]

  y_pred_opt = (y_probs >= optimal_threshold).astype(int)

  print("=== Credit Card Fraud Detection Evaluation ===")
  print(f"Fraud Prevalence in Test Set: {y_test.mean()*100:.2f}%")
  print(f"Precision-Recall AUC (PR-AUC): {pr_auc:.4f}")
  print(f"Optimal Decision Threshold: {optimal_threshold:.4f}")
  print("\nClassification Report (at Optimal Threshold):\n")
  print(classification_report(y_test, y_pred_opt, target_names=["Legitimate", "Fraud"]))

  # Generar gráfico doble: Matriz de Confusión + Curva Precision-Recall
  fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)

  # Panel izquierdo: Matriz de Confusión
  cm = confusion_matrix(y_test, y_pred_opt)
  disp = ConfusionMatrixDisplay(
      confusion_matrix=cm, display_labels=["Legitimate", "Fraud"]
  )
  disp.plot(ax=axes[0], cmap="Blues", colorbar=False)
  axes[0].set_title(
      f"Confusion Matrix (Threshold = {optimal_threshold:.2f})",
      fontsize=12,
      fontweight="bold",
  )

  # Panel derecho: Curva Precision-Recall
  axes[1].plot(
      recalls,
      precisions,
      color="#2563eb",
      linewidth=2.2,
      label=f"Random Forest (PR-AUC = {pr_auc:.3f})",
  )
  axes[1].scatter(
      recalls[best_idx],
      precisions[best_idx],
      color="#dc2626",
      s=70,
      zorder=5,
      label=f"Optimal Threshold ({optimal_threshold:.2f})",
  )
  axes[1].set_xlabel("Recall (Fraud Capture Rate)")
  axes[1].set_ylabel("Precision (Alert Accuracy)")
  axes[1].set_title(
      "Precision-Recall Curve (Imbalanced Evaluation)",
      fontsize=12,
      fontweight="bold",
  )
  axes[1].grid(True, linestyle="--", alpha=0.4)
  axes[1].legend(loc="lower left")

  plt.tight_layout()
  plt.savefig("fraud_evaluation_report.png")
  print("\nEvaluation chart saved as: fraud_evaluation_report.png")


if __name__ == "__main__":
  run_fraud_pipeline()
