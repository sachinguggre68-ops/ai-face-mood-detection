"""
Facial Expression Recognition - Model Evaluation Script
--------------------------------------------------------
Evaluates the trained model on the unseen test dataset.
Generates:
1. Overall Accuracy
2. Precision, Recall, and F1-score
3. Per-class accuracy breakdown
4. In-depth analysis of Neutral vs other expressions
5. Confusion Matrix heatmap saved to training_results/confusion_matrix.png
"""

import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from train_model import EmotionCNN

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training_results")


def evaluate():
    print("=" * 65)
    print("📊 Evaluating Trained Facial Expression Recognition Model")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation Device: {device}")

    # Load class mapping
    class_map_file = os.path.join(MODELS_DIR, "class_names.json")
    if not os.path.exists(class_map_file):
        print(f"[ERROR] Class mapping {class_map_file} not found. Please train model first.")
        return

    with open(class_map_file, "r") as f:
        class_map = json.load(f)

    class_names = [class_map[str(i)] for i in range(len(class_map))]
    print(f"Target Classes ({len(class_names)}): {class_names}")

    # Load model
    model_path = os.path.join(MODELS_DIR, "emotion_model.pt")
    if not os.path.exists(model_path):
        print(f"[ERROR] Trained weights {model_path} not found. Please run train_model.py first.")
        return

    model = EmotionCNN(num_classes=len(class_names)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    print(f"[OK] Loaded trained weights from: {model_path}")

    # Test Data Loader
    test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    test_dir = os.path.join(DATASET_DIR, "test")
    test_dataset = datasets.ImageFolder(test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False, num_workers=0)
    print(f"Evaluating across {len(test_dataset)} test images...")

    y_true = []
    y_pred = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            y_true.extend(labels.cpu().numpy())
            y_pred.extend(preds.cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # 1. Overall Metrics
    test_acc = accuracy_score(y_true, y_pred) * 100.0
    print("\n" + "=" * 65)
    print(f"🌟 Overall Test Accuracy: {test_acc:.2f}%")
    print("=" * 65)

    # 2. Classification Report
    print("\nDetailed Classification Report:")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    print(report)

    # 3. Per-Class Accuracy
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]

    print("Per-Class Accuracy Breakdown:")
    for idx, name in enumerate(class_names):
        acc = cm_norm[idx, idx] * 100.0
        print(f"  - {name:<10}: {acc:5.1f}% ({cm[idx, idx]}/{cm[idx].sum()} correct)")

    # 4. In-depth Neutral Class Diagnostic
    neutral_idx = class_names.index("Neutral") if "Neutral" in class_names else -1
    if neutral_idx != -1:
        print("\n" + "-" * 50)
        print("🔍 Diagnostic: Neutral Class Confusion Analysis")
        print("-" * 50)
        print(f"Total True Neutral Samples in Test Set: {cm[neutral_idx].sum()}")
        print(f"Correctly Classified as Neutral: {cm[neutral_idx, neutral_idx]} ({cm_norm[neutral_idx, neutral_idx]*100:.1f}%)")
        print("Common Misclassifications of Neutral:")
        for other_idx, other_name in enumerate(class_names):
            if other_idx != neutral_idx:
                cnt = cm[neutral_idx, other_idx]
                pct = cm_norm[neutral_idx, other_idx] * 100.0
                if cnt > 0:
                    print(f"  * Neutral mistaken as {other_name:<10}: {cnt:3d} times ({pct:4.1f}%)")

        print("\nOther Expressions Mistaken as Neutral:")
        for other_idx, other_name in enumerate(class_names):
            if other_idx != neutral_idx:
                cnt = cm[other_idx, neutral_idx]
                pct = cm_norm[other_idx, neutral_idx] * 100.0
                print(f"  * {other_name:<10} mistaken as Neutral: {cnt:3d} times ({pct:4.1f}%)")

    # 5. Plot & Save Confusion Matrix
    plt.figure(figsize=(8, 6.5), dpi=150)
    sns.heatmap(
        cm_norm * 100.0,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={'label': 'Percentage (%)'}
    )
    plt.title(f'Facial Expression Confusion Matrix (Test Acc: {test_acc:.1f}%)', fontweight='bold', pad=12)
    plt.xlabel('Predicted Expression', fontweight='bold')
    plt.ylabel('Actual Expression', fontweight='bold')
    plt.tight_layout()

    # 6. Save Structured Metrics JSON for Dashboard and API
    report_dict = classification_report(y_true, y_pred, target_names=class_names, digits=3, output_dict=True)
    metrics_data = {
        "test_accuracy": round(test_acc, 2),
        "macro_f1": round(report_dict['macro avg']['f1-score'] * 100.0, 2),
        "weighted_f1": round(report_dict['weighted avg']['f1-score'] * 100.0, 2),
        "total_test_samples": int(len(y_true)),
        "class_names": class_names,
        "per_class_accuracy": {name: round(float(cm_norm[i, i]) * 100.0, 2) for i, name in enumerate(class_names)},
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist(),
        "confusion_matrix_normalized": (cm_norm * 100.0).round(2).tolist()
    }

    metrics_json_path = os.path.join(RESULTS_DIR, "evaluation_metrics.json")
    with open(metrics_json_path, "w") as f:
        json.dump(metrics_data, f, indent=4)
    print(f"[OK] Saved structured evaluation metrics to: {metrics_json_path}")
    print("=" * 65)


if __name__ == '__main__':
    evaluate()

