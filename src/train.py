"""
train.py — Training Pipeline for Vehicle Classification Models

Orchestrates the complete training workflow:
    1. Load and preprocess the dataset
    2. Build CNN from scratch → Train → Save best
    3. Build MobileNetV2 → Phase 1 (frozen) → Phase 2 (fine-tune) → Save best
    4. Compare both models and save the overall best performer

Callbacks Used:
    - ModelCheckpoint: Saves model weights when validation accuracy improves
    - EarlyStopping: Stops training when val_loss stops improving (prevents overfitting)
    - ReduceLROnPlateau: Reduces learning rate when val_loss plateaus
"""

import os
import json
import tensorflow as tf
from src import config
from src.dataset import load_datasets, display_dataset_info
from src.cnn_model import build_cnn_model
from src.transfer_model import build_transfer_model, unfreeze_model


def get_callbacks(model_path, monitor='val_loss'):
    """
    Create a standard set of training callbacks.
    
    Args:
        model_path (str): Path to save the best model checkpoint
        monitor (str): Metric to monitor for early stopping / checkpointing
    
    Returns:
        list: List of Keras callback instances
    """
    callbacks = [
        # Save the best model based on validation loss
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor=monitor,
            save_best_only=True,
            mode='min',
            verbose=1,
        ),
        
        # Stop training if validation loss doesn't improve
        tf.keras.callbacks.EarlyStopping(
            monitor=monitor,
            patience=config.EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        
        # Reduce learning rate when validation loss plateaus
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=monitor,
            factor=config.REDUCE_LR_FACTOR,
            patience=config.REDUCE_LR_PATIENCE,
            min_lr=1e-7,
            verbose=1,
        ),
    ]
    return callbacks


def train_cnn_model(train_ds, val_ds, num_classes):
    """
    Build and train the CNN model from scratch.
    
    Args:
        train_ds: Training dataset (augmented, normalized)
        val_ds: Validation dataset (normalized)
        num_classes: Number of vehicle categories
    
    Returns:
        tuple: (trained_model, training_history)
    """
    print("\n" + "=" * 60)
    print("TRAINING: CNN FROM SCRATCH")
    print("=" * 60)
    
    # Build model
    model = build_cnn_model(num_classes)
    model.summary()
    
    # Train
    callbacks = get_callbacks(config.CNN_MODEL_PATH)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.CNN_EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )
    
    print(f"\n[INFO] CNN model saved to: {config.CNN_MODEL_PATH}")
    return model, history


def train_transfer_model(train_ds, val_ds, num_classes):
    """
    Build and train the MobileNetV2 transfer learning model in two phases.
    
    Phase 1: Feature Extraction (frozen base)
        - Train only the custom classification head
        - Standard learning rate (1e-3)
    
    Phase 2: Fine-Tuning (partially unfrozen base)
        - Unfreeze top layers of MobileNetV2
        - Very low learning rate (1e-5) to preserve pretrained features
    
    Args:
        train_ds: Training dataset
        val_ds: Validation dataset
        num_classes: Number of vehicle categories
    
    Returns:
        tuple: (trained_model, combined_history_dict)
    """
    print("\n" + "=" * 60)
    print("TRAINING: MOBILENETV2 TRANSFER LEARNING")
    print("=" * 60)
    
    # ---- Phase 1: Feature Extraction ----
    print("\n--- Phase 1: Feature Extraction (Frozen Base) ---")
    model = build_transfer_model(num_classes)
    model.summary()
    
    callbacks_p1 = get_callbacks(config.TL_MODEL_PATH)
    history_p1 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.TL_EPOCHS_FROZEN,
        callbacks=callbacks_p1,
        verbose=1,
    )
    
    # ---- Phase 2: Fine-Tuning ----
    print("\n--- Phase 2: Fine-Tuning (Unfrozen Top Layers) ---")
    model = unfreeze_model(model)
    
    callbacks_p2 = get_callbacks(config.TL_MODEL_PATH)
    history_p2 = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.TL_EPOCHS_FINETUNE,
        callbacks=callbacks_p2,
        verbose=1,
    )
    
    # Combine training histories from both phases
    combined_history = {}
    for key in history_p1.history:
        combined_history[key] = history_p1.history[key] + history_p2.history[key]
    
    print(f"\n[INFO] Transfer Learning model saved to: {config.TL_MODEL_PATH}")
    return model, type('History', (), {'history': combined_history})()


def save_best_model(cnn_model, tl_model, val_ds):
    """
    Compare both models on validation data and save the better one.
    
    Args:
        cnn_model: Trained CNN model
        tl_model: Trained Transfer Learning model
        val_ds: Validation dataset for evaluation
    
    Returns:
        str: Name of the best model ('CNN' or 'MobileNetV2')
    """
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    
    # Evaluate both models
    cnn_loss, cnn_acc = cnn_model.evaluate(val_ds, verbose=0)
    tl_loss, tl_acc = tl_model.evaluate(val_ds, verbose=0)
    
    print(f"  CNN from Scratch   — Val Accuracy: {cnn_acc:.4f}, Val Loss: {cnn_loss:.4f}")
    print(f"  MobileNetV2 (TL)   — Val Accuracy: {tl_acc:.4f}, Val Loss: {tl_loss:.4f}")
    
    # Save the best model
    if tl_acc >= cnn_acc:
        best_name = "MobileNetV2"
        tl_model.save(config.BEST_MODEL_PATH)
        print(f"\n[INFO] Best model: {best_name} (saved to {config.BEST_MODEL_PATH})")
    else:
        best_name = "CNN"
        cnn_model.save(config.BEST_MODEL_PATH)
        print(f"\n[INFO] Best model: {best_name} (saved to {config.BEST_MODEL_PATH})")
    
    return best_name


def save_training_history(cnn_history, tl_history):
    """
    Save training histories to JSON for later plotting.
    
    Args:
        cnn_history: CNN training history object
        tl_history: Transfer model training history object
    """
    history_path = os.path.join(config.MODEL_DIR, "training_history.json")
    
    data = {
        "cnn": {k: [float(v) for v in vals] for k, vals in cnn_history.history.items()},
        "transfer": {k: [float(v) for v in vals] for k, vals in tl_history.history.items()},
    }
    
    with open(history_path, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"[INFO] Training history saved to: {history_path}")


# =============================================================================
# Main Training Entry Point
# =============================================================================
def main():
    """
    Execute the complete training pipeline:
        1. Load dataset
        2. Train CNN from scratch
        3. Train MobileNetV2 with transfer learning + fine-tuning
        4. Compare and save the best model
        5. Run evaluation and generate plots
    """
    print("\n" + "=" * 60)
    print("VEHICLE TYPE CLASSIFICATION — TRAINING PIPELINE")
    print("=" * 60)
    
    # Step 1: Load dataset
    print("\n[Step 1/5] Loading dataset...")
    train_ds, val_ds, class_names = load_datasets()
    display_dataset_info(train_ds, val_ds, class_names)
    num_classes = len(class_names)
    
    # Save class names for the Streamlit app
    class_names_path = os.path.join(config.MODEL_DIR, "class_names.json")
    with open(class_names_path, 'w') as f:
        json.dump(class_names, f)
    print(f"[INFO] Class names saved to: {class_names_path}")
    
    # Step 2: Train CNN from scratch
    print("\n[Step 2/5] Training CNN from scratch...")
    cnn_model, cnn_history = train_cnn_model(train_ds, val_ds, num_classes)
    
    # Step 3: Train Transfer Learning model
    print("\n[Step 3/5] Training MobileNetV2 Transfer Learning model...")
    tl_model, tl_history = train_transfer_model(train_ds, val_ds, num_classes)
    
    # Step 4: Compare and save best model
    print("\n[Step 4/5] Comparing models and saving the best...")
    best_name = save_best_model(cnn_model, tl_model, val_ds)
    save_training_history(cnn_history, tl_history)
    
    # Step 5: Evaluate and generate plots
    print("\n[Step 5/5] Generating evaluation metrics and plots...")
    from src.evaluate import run_full_evaluation
    run_full_evaluation(cnn_model, tl_model, cnn_history, tl_history, 
                        val_ds, class_names)
    
    print("\n" + "=" * 60)
    print("TRAINING COMPLETE!")
    print(f"Best Model: {best_name}")
    print(f"Models saved in: {config.MODEL_DIR}")
    print(f"Plots saved in: {config.PLOT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
