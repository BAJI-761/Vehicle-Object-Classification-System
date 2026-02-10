"""
evaluate.py — Model Evaluation, Metrics, and Visualization

Generates comprehensive evaluation metrics and plots:
    - Classification report (Accuracy, Precision, Recall, F1 per class)
    - Confusion matrices for both CNN and Transfer Learning models
    - Training vs Validation Accuracy curves
    - Training vs Validation Loss curves
    - Side-by-side model comparison bar chart
    
All plots are saved to the plots/ directory.
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)
import tensorflow as tf
from src import config


# Set plot style for professional appearance
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


def get_predictions(model, dataset):
    """
    Generate predictions and extract true labels from a dataset.
    
    Args:
        model: Trained Keras model
        dataset: tf.data.Dataset with (images, one-hot labels)
    
    Returns:
        tuple: (y_true, y_pred) — integer class indices
    """
    y_true = []
    y_pred = []
    
    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(np.argmax(labels.numpy(), axis=1))
    
    return np.array(y_true), np.array(y_pred)


def print_classification_report(y_true, y_pred, class_names, model_name):
    """
    Print a formatted classification report with per-class metrics.
    
    Args:
        y_true: True labels (integer indices)
        y_pred: Predicted labels (integer indices)
        class_names: List of class name strings
        model_name: Name of the model for display
    """
    print(f"\n{'=' * 60}")
    print(f"CLASSIFICATION REPORT: {model_name}")
    print(f"{'=' * 60}")
    
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    
    # Overall metrics
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average='weighted')
    rec = recall_score(y_true, y_pred, average='weighted')
    f1 = f1_score(y_true, y_pred, average='weighted')
    
    print(f"  Overall Accuracy:  {acc:.4f}")
    print(f"  Weighted Precision:{prec:.4f}")
    print(f"  Weighted Recall:   {rec:.4f}")
    print(f"  Weighted F1-Score: {f1:.4f}")
    print(f"{'=' * 60}\n")
    
    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def plot_confusion_matrix(y_true, y_pred, class_names, model_name, save_path):
    """
    Generate and save a confusion matrix heatmap.
    
    The confusion matrix shows:
        - Diagonal: Correct predictions (true positives)
        - Off-diagonal: Misclassifications  
        - Darker colors indicate higher counts
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        model_name: Name for plot title
        save_path: File path to save the plot
    """
    cm = confusion_matrix(y_true, y_pred)
    
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
        linewidths=0.5,
        linecolor='gray',
    )
    ax.set_title(f'Confusion Matrix — {model_name}', fontsize=14, fontweight='bold')
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Confusion matrix saved: {save_path}")


def plot_training_curves(history, model_name, save_path):
    """
    Plot Training vs Validation Accuracy and Loss curves.
    
    These curves help diagnose:
        - Overfitting: Train acc ↑, Val acc ↓ (growing gap)
        - Underfitting: Both acc low and not improving
        - Good fit: Both curves converge at high accuracy
    
    Args:
        history: Training history object with .history dict
        model_name: Model name for plot title
        save_path: File path to save the plot
    """
    hist = history.history
    epochs = range(1, len(hist['accuracy']) + 1)
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # --- Accuracy Plot ---
    ax1.plot(epochs, hist['accuracy'], 'b-o', label='Training Accuracy', markersize=3)
    ax1.plot(epochs, hist['val_accuracy'], 'r-o', label='Validation Accuracy', markersize=3)
    ax1.set_title(f'{model_name} — Accuracy', fontsize=13, fontweight='bold')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Accuracy')
    ax1.legend(loc='lower right')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim([0, 1.05])
    
    # --- Loss Plot ---
    ax2.plot(epochs, hist['loss'], 'b-o', label='Training Loss', markersize=3)
    ax2.plot(epochs, hist['val_loss'], 'r-o', label='Validation Loss', markersize=3)
    ax2.set_title(f'{model_name} — Loss', fontsize=13, fontweight='bold')
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Loss')
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Training curves saved: {save_path}")


def plot_model_comparison(cnn_metrics, tl_metrics, save_path):
    """
    Create a side-by-side bar chart comparing CNN vs Transfer Learning metrics.
    
    Compares: Accuracy, Precision, Recall, F1-Score
    
    Args:
        cnn_metrics: Dict with CNN evaluation metrics
        tl_metrics: Dict with Transfer Learning evaluation metrics
        save_path: File path to save the plot
    """
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    labels = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    
    cnn_values = [cnn_metrics[m] for m in metrics]
    tl_values = [tl_metrics[m] for m in metrics]
    
    x = np.arange(len(labels))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, cnn_values, width, label='CNN (Scratch)', 
                   color='#3498db', edgecolor='white', linewidth=0.5)
    bars2 = ax.bar(x + width/2, tl_values, width, label='MobileNetV2 (Transfer)',
                   color='#e74c3c', edgecolor='white', linewidth=0.5)
    
    # Add value labels on bars
    for bar in bars1:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    for bar in bars2:
        height = bar.get_height()
        ax.annotate(f'{height:.3f}',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3), textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax.set_title('Model Comparison: CNN vs MobileNetV2', fontsize=14, fontweight='bold')
    ax.set_ylabel('Score', fontsize=12)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.legend(fontsize=11)
    ax.set_ylim([0, 1.15])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"[INFO] Model comparison chart saved: {save_path}")


# =============================================================================
# Full Evaluation Pipeline
# =============================================================================
def run_full_evaluation(cnn_model, tl_model, cnn_history, tl_history,
                        val_ds, class_names):
    """
    Run the complete evaluation pipeline for both models.
    
    Generates:
        1. Classification reports (printed to console)
        2. Confusion matrices (saved as PNG)
        3. Training curves (saved as PNG)
        4. Model comparison bar chart (saved as PNG)
    
    Args:
        cnn_model: Trained CNN model
        tl_model: Trained Transfer Learning model
        cnn_history: CNN training history
        tl_history: Transfer model training history
        val_ds: Validation dataset
        class_names: List of class names
    """
    print("\n" + "=" * 60)
    print("RUNNING FULL EVALUATION")
    print("=" * 60)
    
    # Step 1: Get predictions
    print("\n[Eval 1/4] Generating predictions...")
    cnn_y_true, cnn_y_pred = get_predictions(cnn_model, val_ds)
    tl_y_true, tl_y_pred = get_predictions(tl_model, val_ds)
    
    # Step 2: Classification reports
    print("\n[Eval 2/4] Computing classification metrics...")
    cnn_metrics = print_classification_report(
        cnn_y_true, cnn_y_pred, class_names, "CNN from Scratch"
    )
    tl_metrics = print_classification_report(
        tl_y_true, tl_y_pred, class_names, "MobileNetV2 (Transfer Learning)"
    )
    
    # Step 3: Confusion matrices
    print("\n[Eval 3/4] Generating confusion matrices...")
    plot_confusion_matrix(
        cnn_y_true, cnn_y_pred, class_names,
        "CNN from Scratch",
        os.path.join(config.PLOT_DIR, "confusion_matrix_cnn.png")
    )
    plot_confusion_matrix(
        tl_y_true, tl_y_pred, class_names,
        "MobileNetV2 (Transfer Learning)",
        os.path.join(config.PLOT_DIR, "confusion_matrix_mobilenetv2.png")
    )
    
    # Step 4: Training curves
    print("\n[Eval 4/4] Plotting training curves...")
    plot_training_curves(
        cnn_history, "CNN from Scratch",
        os.path.join(config.PLOT_DIR, "training_curves_cnn.png")
    )
    plot_training_curves(
        tl_history, "MobileNetV2 (Transfer Learning)",
        os.path.join(config.PLOT_DIR, "training_curves_mobilenetv2.png")
    )
    
    # Model comparison
    plot_model_comparison(
        cnn_metrics, tl_metrics,
        os.path.join(config.PLOT_DIR, "model_comparison.png")
    )
    
    print("\n[INFO] All evaluation artifacts generated successfully!")
    print(f"[INFO] Plots directory: {config.PLOT_DIR}")
