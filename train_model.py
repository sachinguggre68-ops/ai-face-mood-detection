"""
Facial Expression Recognition - Model Training Pipeline
--------------------------------------------------------
Trains a Deep Convolutional Neural Network (CNN) on the FER-2013 dataset.
Addresses the 'Neutral-class problem' by:
1. Using balanced class weighting in CrossEntropyLoss.
2. Applying realistic facial data augmentation (horizontal flip, small rotation).
3. Enforcing consistent normalization (scale to [-1, 1]).
4. Saving training history graphs and model artifacts.
"""

import sys
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import os
import json
import time
import copy
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Paths configuration
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "training_results")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# Standardized 7 universal facial expression classes in alphabetical order
CLASSES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
DISPLAY_NAMES = {
    'angry': 'Angry',
    'disgust': 'Disgust',
    'fear': 'Fear',
    'happy': 'Happy',
    'neutral': 'Neutral',
    'sad': 'Sad',
    'surprise': 'Surprise'
}


class EmotionCNN(nn.Module):
    """
    Deep Convolutional Neural Network designed for 48x48 grayscale facial expressions.
    Contains 4 feature extraction convolutional blocks with Batch Normalization
    and Dropout to prevent overfitting, followed by a dense classification head.
    """
    def __init__(self, num_classes=7):
        super(EmotionCNN, self).__init__()
        
        # Block 1: 48x48 -> 24x24
        self.block1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.2)
        )
        
        # Block 2: 24x24 -> 12x12
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.25)
        )
        
        # Block 3: 12x12 -> 6x6
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.3)
        )
        
        # Block 4: 6x6 -> 3x3
        self.block4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(0.35)
        )
        
        # Classification Head: 256 * 3 * 3 = 2304 features
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 3 * 3, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.classifier(x)
        return x


def plot_class_distribution(train_counts, val_counts, test_counts):
    """Generates and saves the class distribution bar chart."""
    classes = [c.capitalize() for c in CLASSES]
    train_vals = [train_counts.get(c, 0) for c in CLASSES]
    val_vals = [val_counts.get(c, 0) for c in CLASSES]
    test_vals = [test_counts.get(c, 0) for c in CLASSES]

    x = np.arange(len(classes))
    width = 0.25

    plt.figure(figsize=(10, 5), dpi=150)
    plt.bar(x - width, train_vals, width, label='Train', color='#6366f1')
    plt.bar(x, val_vals, width, label='Validation', color='#06b6d4')
    plt.bar(x + width, test_vals, width, label='Test', color='#10b981')

    plt.xlabel('Facial Expression Class', fontweight='bold')
    plt.ylabel('Number of Images', fontweight='bold')
    plt.title('FER-2013 Dataset Class Distribution Across Splits', fontweight='bold', fontsize=12)
    plt.xticks(x, classes)
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.4)
    plt.tight_layout()

    out_path = os.path.join(RESULTS_DIR, "class_distribution.png")
    plt.savefig(out_path)
    plt.close()
    print(f"[OK] Saved class distribution graph to: {out_path}")


def compute_class_weights(dataset, power=0.5):
    """
    Computes smooth balanced class weights to balance representation in CrossEntropyLoss
    without creating extreme gradient instability for rare classes (e.g. Disgust).
    Uses smoothed inverse frequency: (N / (C * N_c))^0.5, normalized to mean 1.0.
    """
    targets = [sample[1] for sample in dataset.samples]
    class_counts = np.bincount(targets, minlength=len(dataset.classes))
    total_samples = len(targets)
    num_classes = len(dataset.classes)
    
    # Smoothed inverse frequency formula
    raw_weights = total_samples / (num_classes * class_counts.astype(np.float32))
    smoothed = np.power(raw_weights, power)
    normalized = smoothed / np.mean(smoothed)
    print("\nClass frequencies and smoothed loss weights:")
    for idx, (c_name, count, w) in enumerate(zip(dataset.classes, class_counts, normalized)):
        print(f"  [{idx}] {c_name.capitalize():<10} : Count = {count:<5} | Loss Weight = {w:.3f}")
    return torch.tensor(normalized, dtype=torch.float32)


def main(epochs=8, batch_size=64, learning_rate=0.001):
    print("=" * 65)
    print("🚀 Starting AI Facial Expression Recognition Model Training")
    print("=" * 65)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Hardware Compute Device: {device}")

    # 1. Data Transforms & Augmentation
    # Training transform includes resizing and realistic geometric augmentation
    train_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.RandomAffine(degrees=0, translate=(0.05, 0.05), scale=(0.95, 1.05)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])  # Scale [0, 1] to [-1, 1]
    ])

    val_test_transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((48, 48)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    train_dir = os.path.join(DATASET_DIR, "train")
    val_dir = os.path.join(DATASET_DIR, "validation")
    test_dir = os.path.join(DATASET_DIR, "test")

    # Robust ImageFolder that strictly restricts classes to the 7 standard categories
    class FilteredImageFolder(datasets.ImageFolder):
        def find_classes(self, directory):
            return CLASSES, {c: i for i, c in enumerate(CLASSES)}

    train_dataset = FilteredImageFolder(train_dir, transform=train_transform)
    val_dataset = FilteredImageFolder(val_dir, transform=val_test_transform)
    test_dataset = FilteredImageFolder(test_dir, transform=val_test_transform)

    print(f"Loaded Datasets: {len(train_dataset)} Train | {len(val_dataset)} Validation | {len(test_dataset)} Test")
    print(f"Class labels order: {train_dataset.classes}")

    # Generate and save class distribution chart
    train_counts = {c: len(os.listdir(os.path.join(train_dir, c))) for c in CLASSES}
    val_counts = {c: len(os.listdir(os.path.join(val_dir, c))) for c in CLASSES}
    test_counts = {c: len(os.listdir(os.path.join(test_dir, c))) for c in CLASSES}
    plot_class_distribution(train_counts, val_counts, test_counts)

    # Save explicit class mapping
    class_map = {str(i): DISPLAY_NAMES.get(name, name.capitalize()) for i, name in enumerate(train_dataset.classes)}
    class_map_file = os.path.join(MODELS_DIR, "class_names.json")
    with open(class_map_file, "w") as f:
        json.dump(class_map, f, indent=4)
    print(f"[OK] Saved class mapping to: {class_map_file}")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)

    # 2. Balanced Loss Function & Optimizer
    class_weights = compute_class_weights(train_dataset).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    model = EmotionCNN(num_classes=len(train_dataset.classes)).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2)

    # Training Tracking
    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

    best_val_loss = float('inf')
    best_model_weights = copy.deepcopy(model.state_dict())

    print("\n" + "=" * 65)
    print(f"Training for {epochs} Epochs (Batch Size: {batch_size}, LR: {learning_rate})")
    print("=" * 65)
    sys.stdout.flush()

    total_batches = len(train_loader)

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        # --- Training Phase ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0

        for b_idx, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += torch.sum(preds == labels.data).item()
            total_train += labels.size(0)

            if (b_idx + 1) % 50 == 0 or (b_idx + 1) == total_batches:
                cur_loss = running_loss / total_train
                cur_acc = (correct_train / total_train) * 100.0
                print(f"  Epoch [{epoch:02d}/{epochs:02d}] Batch [{b_idx+1:03d}/{total_batches:03d}] - Loss: {cur_loss:.4f} - Acc: {cur_acc:.1f}%")
                sys.stdout.flush()

        epoch_train_loss = running_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100.0

        # --- Validation Phase ---
        model.eval()
        val_running_loss = 0.0
        correct_val = 0
        total_val = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_running_loss += loss.item() * images.size(0)
                _, preds = torch.max(outputs, 1)
                correct_val += torch.sum(preds == labels.data).item()
                total_val += labels.size(0)

        epoch_val_loss = val_running_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100.0
        scheduler.step(epoch_val_loss)

        elapsed = time.time() - t0
        print(f"\n>>> Epoch [{epoch:02d}/{epochs:02d}] Summary ({elapsed:.1f}s): "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% | "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%\n")
        sys.stdout.flush()

        history['train_loss'].append(epoch_train_loss)
        history['val_loss'].append(epoch_val_loss)
        history['train_acc'].append(epoch_train_acc)
        history['val_acc'].append(epoch_val_acc)

        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            best_model_weights = copy.deepcopy(model.state_dict())
            # Save checkpoint immediately
            pt_path = os.path.join(MODELS_DIR, "emotion_model.pt")
            torch.save(best_model_weights, pt_path)
            print(f"  --> Saved new best model checkpoint (Val Loss: {best_val_loss:.4f}) to {pt_path}")
            sys.stdout.flush()

    # Load best weights
    model.load_state_dict(best_model_weights)

    # Save PyTorch Model
    pt_path = os.path.join(MODELS_DIR, "emotion_model.pt")
    torch.save(best_model_weights, pt_path)
    print(f"\n[OK] Saved best PyTorch model weights to: {pt_path}")

    # Plot Accuracy & Loss curves
    plot_training_curves(history)

    # Optional: Export to ONNX for inference if onnxscript/onnx is available
    try:
        onnx_path = os.path.join(MODELS_DIR, "emotion_model.onnx")
        dummy_input = torch.randn(1, 1, 48, 48, device=device)
        torch.onnx.export(
            model,
            dummy_input,
            onnx_path,
            export_params=True,
            opset_version=14,
            do_constant_folding=True,
            input_names=['input_face'],
            output_names=['emotion_logits'],
            dynamic_axes={'input_face': {0: 'batch_size'}, 'emotion_logits': {0: 'batch_size'}}
        )
        print(f"[OK] Exported ONNX model to: {onnx_path}")
    except Exception as onnx_err:
        print(f"[INFO] Using native PyTorch weights (ONNX export skipped: {onnx_err})")

    print("\n" + "=" * 65)
    print("🎉 MODEL TRAINING COMPLETE!")
    print("=" * 65)


def plot_training_curves(history):
    """Plots and saves accuracy and loss curves."""
    epochs_range = range(1, len(history['train_acc']) + 1)

    # 1. Accuracy Curve
    plt.figure(figsize=(7, 4.5), dpi=150)
    plt.plot(epochs_range, history['train_acc'], 'o-', label='Train Accuracy', color='#6366f1')
    plt.plot(epochs_range, history['val_acc'], 's--', label='Validation Accuracy', color='#10b981')
    plt.title('Training and Validation Accuracy', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy (%)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    acc_path = os.path.join(RESULTS_DIR, "accuracy.png")
    plt.savefig(acc_path)
    plt.close()
    print(f"[OK] Saved accuracy graph to: {acc_path}")

    # 2. Loss Curve
    plt.figure(figsize=(7, 4.5), dpi=150)
    plt.plot(epochs_range, history['train_loss'], 'o-', label='Train Loss', color='#ef4444')
    plt.plot(epochs_range, history['val_loss'], 's--', label='Validation Loss', color='#f59e0b')
    plt.title('Training and Validation Loss', fontweight='bold')
    plt.xlabel('Epoch')
    plt.ylabel('Loss (CrossEntropy)')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.tight_layout()
    loss_path = os.path.join(RESULTS_DIR, "loss.png")
    plt.savefig(loss_path)
    plt.close()
    print(f"[OK] Saved loss graph to: {loss_path}")

    # 3. Save Structured Training Metrics JSON
    training_data = {
        "final_train_acc": round(history['train_acc'][-1], 2) if history['train_acc'] else 0.0,
        "final_val_acc": round(history['val_acc'][-1], 2) if history['val_acc'] else 0.0,
        "best_val_acc": round(max(history['val_acc']), 2) if history['val_acc'] else 0.0,
        "final_train_loss": round(history['train_loss'][-1], 4) if history['train_loss'] else 0.0,
        "final_val_loss": round(history['val_loss'][-1], 4) if history['val_loss'] else 0.0,
        "best_val_loss": round(min(history['val_loss']), 4) if history['val_loss'] else 0.0,
        "total_epochs": len(history['train_acc']),
        "epochs": list(range(1, len(history['train_acc']) + 1)),
        "train_acc_history": [round(x, 2) for x in history['train_acc']],
        "val_acc_history": [round(x, 2) for x in history['val_acc']],
        "train_loss_history": [round(x, 4) for x in history['train_loss']],
        "val_loss_history": [round(x, 4) for x in history['val_loss']]
    }
    train_json_path = os.path.join(RESULTS_DIR, "training_metrics.json")
    with open(train_json_path, "w") as f:
        json.dump(training_data, f, indent=4)
    print(f"[OK] Saved structured training metrics to: {train_json_path}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description="Train AI Facial Expression Recognition CNN on FER-2013")
    parser.add_argument('--epochs', type=int, default=15, help='Number of training epochs (default: 15)')
    parser.add_argument('--batch-size', type=int, default=128, help='Batch size (default: 128)')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate (default: 0.001)')
    args = parser.parse_args()

    main(epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.lr)

