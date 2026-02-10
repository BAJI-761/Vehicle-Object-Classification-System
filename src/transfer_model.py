"""
transfer_model.py — MobileNetV2 Transfer Learning for Vehicle Classification

Transfer Learning Strategy:
    Phase 1 (Feature Extraction):
        - Load MobileNetV2 pretrained on ImageNet (1000 classes, millions of images)
        - Freeze ALL base model layers (use as fixed feature extractor)
        - Add custom classification head for vehicle types
        - Train only the new head layers with standard learning rate
    
    Phase 2 (Fine-Tuning):
        - Unfreeze the top N layers of MobileNetV2
        - Re-train with a very low learning rate (1e-5)
        - Allows the model to adapt pretrained features to vehicle domain
        - Lower LR prevents catastrophic forgetting of learned features

Why MobileNetV2?
    - Lightweight architecture (~3.4M parameters) — fast inference
    - Inverted residual blocks with linear bottlenecks
    - Excellent accuracy-to-size ratio (ideal for deployment)
    - Well-suited for mobile/edge deployment via Streamlit
"""

import tensorflow as tf
from src import config


def build_transfer_model(num_classes, input_shape=(224, 224, 3)):
    """
    Build a MobileNetV2-based transfer learning model.
    
    Architecture:
        Input (224x224x3)
            ↓
        [MobileNetV2 Base - Frozen]
        (Pretrained on ImageNet, 155 layers)
            ↓
        GlobalAveragePooling2D
            ↓
        Dense(256) → ReLU → Dropout(0.5)
            ↓
        Dense(num_classes) → Softmax
    
    Args:
        num_classes (int): Number of vehicle categories
        input_shape (tuple): Input image shape (H, W, C)
    
    Returns:
        tf.keras.Model: Compiled transfer learning model (Phase 1 — frozen base)
    """
    # Load MobileNetV2 pretrained on ImageNet
    # include_top=False: Remove the original 1000-class classification head
    # weights='imagenet': Use weights pretrained on ImageNet dataset
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=input_shape,
        include_top=False,          # Remove original classifier
        weights='imagenet',         # Load pretrained weights
    )
    
    # Phase 1: Freeze all base model layers
    # The pretrained features (edges, textures, shapes) are already useful
    base_model.trainable = False
    
    # Build the complete model using Functional API
    inputs = tf.keras.Input(shape=input_shape, name='input_image')
    
    # Pass through the frozen MobileNetV2 base
    x = base_model(inputs, training=False)  # training=False: keep BN in inference mode
    
    # Custom classification head
    x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(x)
    x = tf.keras.layers.Dense(256, activation='relu', name='fc1')(x)
    x = tf.keras.layers.Dropout(0.5, name='dropout')(x)
    outputs = tf.keras.layers.Dense(num_classes, activation='softmax', name='output')(x)
    
    model = tf.keras.Model(inputs, outputs, name='VehicleClassifier_MobileNetV2')
    
    # Compile for Phase 1 (feature extraction)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.TL_LEARNING_RATE_FROZEN
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    
    # Print trainable layer statistics
    total_layers = len(base_model.layers)
    trainable_layers = sum(1 for layer in model.layers if layer.trainable)
    print(f"\n[INFO] MobileNetV2 Base Layers: {total_layers}")
    print(f"[INFO] Total Trainable Layers (Phase 1): {trainable_layers}")
    print(f"[INFO] Base model frozen: True")
    
    return model


def unfreeze_model(model, num_layers_to_unfreeze=None):
    """
    Fine-tune the model by unfreezing the top layers of the base model.
    
    This enables Phase 2 training where the pretrained convolutional layers
    are updated with a very low learning rate. Only the top layers are 
    unfrozen because:
        - Lower layers contain generic features (edges, colors) — universally useful
        - Higher layers contain task-specific features — benefit from domain adaptation
    
    Args:
        model: The transfer learning model
        num_layers_to_unfreeze: Number of base model layers to unfreeze from the top.
                                If None, uses config.TL_UNFREEZE_LAYERS
    
    Returns:
        tf.keras.Model: Re-compiled model with unfrozen layers
    """
    if num_layers_to_unfreeze is None:
        num_layers_to_unfreeze = config.TL_UNFREEZE_LAYERS
    
    # Get the base model (MobileNetV2) — it's the second layer in our functional model
    base_model = model.layers[1]  # layers[0] = Input, layers[1] = MobileNetV2
    
    # Unfreeze the base model
    base_model.trainable = True
    
    # Freeze all layers except the last `num_layers_to_unfreeze`
    total_layers = len(base_model.layers)
    freeze_until = total_layers - num_layers_to_unfreeze
    
    for layer in base_model.layers[:freeze_until]:
        layer.trainable = False
    
    # Re-compile with a much lower learning rate
    # Low LR prevents catastrophic forgetting of pretrained features
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.TL_LEARNING_RATE_FINETUNE
        ),
        loss='categorical_crossentropy',
        metrics=['accuracy'],
    )
    
    # Report unfrozen layer statistics
    trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
    print(f"\n[INFO] === Fine-Tuning Phase ===")
    print(f"[INFO] Total base layers: {total_layers}")
    print(f"[INFO] Unfrozen layers (top {num_layers_to_unfreeze}): {trainable_count}")
    print(f"[INFO] Frozen layers: {total_layers - trainable_count}")
    print(f"[INFO] Fine-tune learning rate: {config.TL_LEARNING_RATE_FINETUNE}")
    
    return model
