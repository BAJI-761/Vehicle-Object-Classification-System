"""
dataset.py — Dataset Loading, Preprocessing, and Augmentation

Handles downloading the vehicle dataset from Kaggle, loading pre-split
train/val/test directories, applying preprocessing (resize, normalize),
and building a data augmentation pipeline.

Dataset Structure (marquis03/vehicle-classification):
    dataset_root/
    ├── train/
    │   ├── bus/           (140 images)
    │   ├── fire engine/   (140 images)
    │   ├── heavy truck/   (140 images)
    │   ├── jeep/          (140 images)
    │   ├── minibus/       (140 images)
    │   ├── racing car/    (140 images)
    │   ├── SUV/           (140 images)
    │   ├── taxi/          (140 images)
    │   └── truck/         (140 images)
    ├── val/
    │   └── (same 9 classes)
    └── test/
        └── (same 9 classes)
"""

import os
import tensorflow as tf
from src import config


# =============================================================================
# Data Augmentation Layer
# =============================================================================
def build_augmentation_layer():
    """
    Build a Keras Sequential augmentation pipeline.
    Applied ONLY to training data to artificially increase dataset diversity.
    
    Augmentations:
        - Random horizontal flip (mirrors vehicles left/right)
        - Random rotation (handles tilted camera angles)
        - Random zoom (simulates varying distances)
        - Random contrast (handles lighting variations)
    
    Returns:
        tf.keras.Sequential: Augmentation pipeline
    """
    aug_config = config.AUGMENTATION_CONFIG
    
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(aug_config["rotation_range"]),
        tf.keras.layers.RandomZoom(aug_config["zoom_range"]),
        tf.keras.layers.RandomContrast(aug_config["contrast_range"]),
    ], name="data_augmentation")
    
    return augmentation


# =============================================================================
# Preprocessing Function
# =============================================================================
def preprocess_image(image, label):
    """
    Normalize pixel values from [0, 255] to [0.0, 1.0].
    
    Args:
        image: Input image tensor (uint8, 0-255)
        label: Corresponding label tensor
    
    Returns:
        Tuple of (normalized_image, label)
    """
    image = tf.cast(image, tf.float32) / 255.0
    return image, label


# =============================================================================
# Dataset Download
# =============================================================================
def download_dataset():
    """
    Download vehicle classification dataset from Kaggle using kagglehub.
    
    The dataset has a pre-split structure:
        root/train/  — Training images organized by class folders
        root/val/    — Validation images organized by class folders
        root/test/   — Test images organized by class folders
    
    Returns:
        str: Path to the downloaded dataset root directory
    """
    try:
        import kagglehub
        
        # Download the vehicle type recognition dataset
        path = kagglehub.dataset_download("marquis03/vehicle-classification")
        print(f"[INFO] Dataset downloaded to: {path}")
        return path
        
    except Exception as e:
        print(f"[ERROR] Failed to download dataset: {e}")
        print("[INFO] Please ensure you have kagglehub installed and Kaggle credentials configured.")
        print("[INFO] Set KAGGLE_USERNAME and KAGGLE_KEY environment variables,")
        print("[INFO] or place kaggle.json in ~/.kaggle/")
        raise


# =============================================================================
# Load Datasets
# =============================================================================
def load_datasets(data_dir=None):
    """
    Load and prepare training and validation datasets.
    
    This dataset already comes pre-split into train/val/test directories,
    so we load train/ and val/ directly (no need for validation_split).
    
    Pipeline:
        1. Download dataset (if no path provided)
        2. Load train/ directory as training set
        3. Load val/ directory as validation set
        4. Apply preprocessing (normalization)
        5. Apply augmentation to training set only
        6. Configure dataset performance (prefetch)
    
    Args:
        data_dir: Optional path to existing dataset root directory.
                  If None, downloads from Kaggle.
    
    Returns:
        Tuple of (train_ds, val_ds, class_names):
            - train_ds: Augmented & normalized training dataset
            - val_ds: Normalized validation dataset
            - class_names: List of class names
    """
    # Step 1: Get dataset path
    if data_dir is None:
        data_dir = download_dataset()
    
    # The dataset has train/, val/, test/ subdirectories
    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    
    # Verify directories exist
    if not os.path.isdir(train_dir):
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not os.path.isdir(val_dir):
        raise FileNotFoundError(f"Validation directory not found: {val_dir}")
    
    print(f"\n[INFO] Training directory: {train_dir}")
    print(f"[INFO] Validation directory: {val_dir}")
    print(f"[INFO] Image size: {config.IMG_SIZE}")
    print(f"[INFO] Batch size: {config.BATCH_SIZE}")
    
    # List available classes
    class_dirs = sorted([d for d in os.listdir(train_dir) 
                         if os.path.isdir(os.path.join(train_dir, d))])
    print(f"[INFO] Found class directories: {class_dirs}")
    
    # Step 2: Load training dataset from train/ directory
    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",    # One-hot encoded labels
        shuffle=True,
        seed=config.SEED,
    )
    
    # Step 3: Load validation dataset from val/ directory
    val_ds = tf.keras.utils.image_dataset_from_directory(
        val_dir,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        shuffle=False,
    )
    
    # Extract class names from directory structure
    class_names = train_ds.class_names
    print(f"[INFO] Detected classes: {class_names}")
    print(f"[INFO] Number of classes: {len(class_names)}")
    
    # Count samples
    num_train = tf.data.experimental.cardinality(train_ds).numpy() * config.BATCH_SIZE
    num_val = tf.data.experimental.cardinality(val_ds).numpy() * config.BATCH_SIZE
    print(f"[INFO] Approx. training samples: {num_train}")
    print(f"[INFO] Approx. validation samples: {num_val}")
    
    # Step 4: Apply preprocessing (normalize to [0, 1])
    train_ds = train_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    val_ds = val_ds.map(preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    
    # Step 5: Apply augmentation to training set ONLY
    augmentation = build_augmentation_layer()
    train_ds = train_ds.map(
        lambda x, y: (augmentation(x, training=True), y),
        num_parallel_calls=tf.data.AUTOTUNE
    )
    
    # Step 6: Optimize pipeline performance
    train_ds = train_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    val_ds = val_ds.prefetch(buffer_size=tf.data.AUTOTUNE)
    
    return train_ds, val_ds, class_names


# =============================================================================
# Utility: Display Dataset Info
# =============================================================================
def display_dataset_info(train_ds, val_ds, class_names):
    """
    Print a summary of the loaded dataset.
    
    Args:
        train_ds: Training dataset
        val_ds: Validation dataset
        class_names: List of class names
    """
    print("\n" + "=" * 60)
    print("DATASET SUMMARY")
    print("=" * 60)
    print(f"  Classes:           {class_names}")
    print(f"  Num Classes:       {len(class_names)}")
    print(f"  Image Size:        {config.IMG_SIZE[0]}x{config.IMG_SIZE[1]}x3")
    print(f"  Batch Size:        {config.BATCH_SIZE}")
    print(f"  Train Batches:     {tf.data.experimental.cardinality(train_ds).numpy()}")
    print(f"  Validation Batches:{tf.data.experimental.cardinality(val_ds).numpy()}")
    print(f"  Augmentation:      Enabled (Flip, Rotate, Zoom, Contrast)")
    print("=" * 60 + "\n")
