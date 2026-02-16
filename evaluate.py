#!/usr/bin/env python3
"""
Evaluation script with visualizations
"""

import sys
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve,
    classification_report
)

# --------------------------------------------------------
# Setup Paths
# --------------------------------------------------------
PROJECT_ROOT = Path(__file__).parent.resolve()
SRC_PATH = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_PATH))

from data_loader import FatigueDataLoader
from feature_extraction import FeatureExtractor
from fusion.multimodal_fusion import MultimodalFusion


# --------------------------------------------------------
# Synthetic Fatigue Feature Generator (Same as Train Script)
# --------------------------------------------------------
def create_synthetic_fatigue_features(alert_features, noise_level=0.03):
    """
    Create synthetic fatigued sample by adding noise to alert features.
    Used when fatigue session is missing.
    """
    fatigued = {}

    for k, v in alert_features.items():
        try:
            v = float(v)
            noise = np.random.normal(0, abs(v) * noise_level + 1e-6)
            fatigued[k] = v + noise
        except:
            fatigued[k] = v

    return fatigued


# --------------------------------------------------------
# Plot Functions
# --------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, model_name, save_path):
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(7, 5))
    plt.imshow(cm, interpolation="nearest")
    plt.title(f"Confusion Matrix - {model_name}")
    plt.colorbar()

    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Alert", "Fatigued"])
    plt.yticks(tick_marks, ["Alert", "Fatigued"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center")

    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"✅ Saved confusion matrix: {save_path}")


def plot_roc_curve(y_true, y_proba, model_name, save_path):
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", lw=1)

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {model_name}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"✅ Saved ROC curve: {save_path}")


def plot_precision_recall(y_true, y_proba, model_name, save_path):
    precision, recall, _ = precision_recall_curve(y_true, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(recall, precision, lw=2)

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"✅ Saved Precision-Recall curve: {save_path}")


def plot_feature_importance(model, feature_names, model_name, save_path, top_n=20):
    if not hasattr(model, "feature_importances_"):
        print(f"⚠️ Feature importance not supported for {model_name}")
        return

    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]

    plt.figure(figsize=(10, 6))
    plt.bar(range(top_n), importances[indices])
    plt.xticks(range(top_n), [feature_names[i] for i in indices], rotation=90)
    plt.title(f"Top {top_n} Feature Importances - {model_name}")
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()

    print(f"✅ Saved feature importance: {save_path}")


# --------------------------------------------------------
# Load Data (Same Logic as Training)
# --------------------------------------------------------
def load_training_data():
    loader = FatigueDataLoader("data")
    extractor = FeatureExtractor()
    fusion = MultimodalFusion()

    all_features = []
    all_labels = []

    subjects = loader.get_all_subjects()

    print("\nAvailable subjects:", subjects)

    # MEFAR
    for subject in subjects.get("mefar", []):
        morning_data = loader.load_mefar_subject(subject, "morning")

        if morning_data:
            morning_features = extractor.extract_all_features(morning_data)

            # Alert sample
            all_features.append(morning_features)
            all_labels.append(0)

            # Fatigue session search
            fatigued_data = None
            for session in ["afternoon", "evening", "night"]:
                temp = loader.load_mefar_subject(subject, session)
                if temp:
                    fatigued_data = temp
                    break

            # If fatigue session exists, extract real fatigued features
            if fatigued_data:
                fatigued_features = extractor.extract_all_features(fatigued_data)
                all_features.append(fatigued_features)
                all_labels.append(1)
            else:
                # Otherwise create synthetic fatigue sample
                synthetic_fatigue = create_synthetic_fatigue_features(morning_features)
                all_features.append(synthetic_fatigue)
                all_labels.append(1)

    # Convert to DataFrame using fusion
    X = fusion.fuse_features(all_features)

    # SAFETY FIX: if fusion removed everything, don't crash
    if X is None or X.empty:
        print("⚠️ Fusion returned empty dataset. Creating DataFrame directly (fallback).")
        X = pd.DataFrame(all_features)

    # Normalize
    X = fusion.normalize(X)
    y = np.array(all_labels)

    return X, y


# --------------------------------------------------------
# Main Evaluation
# --------------------------------------------------------
def main():
    print("=" * 60)
    print("MODEL EVALUATION AND VISUALIZATION")
    print("=" * 60)

    # Fix directory creation issue
    if Path("results").exists() and Path("results").is_file():
        raise ValueError("❌ 'results' exists as a FILE. Delete/rename it and run again.")

    Path("results").mkdir(exist_ok=True)
    Path("results/figures").mkdir(parents=True, exist_ok=True)

    # Load model comparison if exists
    if Path("results/model_comparison.csv").exists():
        results = pd.read_csv("results/model_comparison.csv", index_col=0)
        print("\nModel Comparison Table:")
        print(results)

    # Load dataset
    print("\nLoading dataset again for evaluation...")
    X, y = load_training_data()

    print("\nDataset Loaded Successfully!")
    print(f"X shape: {X.shape}")
    print(f"Alert samples: {(y == 0).sum()}")
    print(f"Fatigued samples: {(y == 1).sum()}")

    # Models
    models = ["random_forest", "svm_rbf", "gradient_boosting"]

    for model_name in models:
        model_path = Path(f"models/{model_name}_model.pkl")

        if not model_path.exists():
            print(f"\n⚠️ Model not found: {model_path}")
            continue

        print(f"\n================================================")
        print(f"Evaluating model: {model_name}")
        print(f"================================================")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        # Predictions
        y_pred = model.predict(X)

        # Probabilities if available
        y_proba = None
        if hasattr(model, "predict_proba"):
            y_proba = model.predict_proba(X)[:, 1]

        # Print classification report
        print("\nClassification Report:")
        print(classification_report(y, y_pred, target_names=["Alert", "Fatigued"]))

        # Save Confusion Matrix
        plot_confusion_matrix(
            y, y_pred,
            model_name,
            f"results/figures/{model_name}_confusion_matrix.png"
        )

        # ROC & Precision Recall if proba exists
        if y_proba is not None:
            plot_roc_curve(
                y, y_proba,
                model_name,
                f"results/figures/{model_name}_roc_curve.png"
            )

            plot_precision_recall(
                y, y_proba,
                model_name,
                f"results/figures/{model_name}_precision_recall.png"
            )

        # Feature importance (only works for tree models)
        plot_feature_importance(
            model,
            X.columns.tolist(),
            model_name,
            f"results/figures/{model_name}_feature_importance.png"
        )

    print("\n================================================")
    print("✅ EVALUATION COMPLETE")
    print("All plots saved inside: results/figures/")
    print("================================================")


if __name__ == "__main__":
    main()
