"""
config.py — Central Configuration for Vehicle Type Classification System

Contains all hyperparameters, file paths, and class definitions used
across the project. Edit values here to tune the entire pipeline.
"""

import os

# =============================================================================
# Project Paths
# =============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
PLOT_DIR = os.path.join(BASE_DIR, "plots")

# Create directories if they don't exist
for _dir in [DATA_DIR, MODEL_DIR, PLOT_DIR]:
    os.makedirs(_dir, exist_ok=True)

# =============================================================================
# Dataset Configuration
# =============================================================================
CLASS_NAMES = ["bus", "fire engine", "heavy truck", "jeep", "minibus",
               "racing car", "SUV", "taxi", "truck"]  # auto-detected from dataset folders
IMG_SIZE = (224, 224)           # Input image dimensions (H, W)
BATCH_SIZE = 32                 # Training batch size
VALIDATION_SPLIT = 0.2          # 80% train, 20% validation
SEED = 42                       # Random seed for reproducibility

# =============================================================================
# Training Hyperparameters
# =============================================================================
# CNN from Scratch
CNN_EPOCHS = 25
CNN_LEARNING_RATE = 1e-3

# Transfer Learning (MobileNetV2)
TL_EPOCHS_FROZEN = 15           # Phase 1: Train with frozen base
TL_EPOCHS_FINETUNE = 10         # Phase 2: Fine-tune unfrozen layers
TL_LEARNING_RATE_FROZEN = 1e-3  # Phase 1 learning rate
TL_LEARNING_RATE_FINETUNE = 1e-5  # Phase 2 (fine-tuning) learning rate
TL_UNFREEZE_LAYERS = 30         # Number of layers to unfreeze from top

# =============================================================================
# Model Save Paths
# =============================================================================
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_scratch_best.keras")
TL_MODEL_PATH = os.path.join(MODEL_DIR, "mobilenetv2_best.keras")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_overall_model.keras")

# =============================================================================
# Data Augmentation Parameters
# =============================================================================
AUGMENTATION_CONFIG = {
    "horizontal_flip": True,
    "rotation_range": 0.15,       # ±15% of full rotation
    "zoom_range": 0.15,           # ±15% zoom
    "contrast_range": 0.2,        # ±20% contrast adjustment
}

# =============================================================================
# Callbacks Configuration
# =============================================================================
EARLY_STOPPING_PATIENCE = 5
REDUCE_LR_PATIENCE = 3
REDUCE_LR_FACTOR = 0.5
