"""
cnn_model.py — Custom CNN Architecture for Vehicle Classification

Builds a Convolutional Neural Network from scratch with:
    - 4 convolutional blocks (Conv2D → BatchNorm → ReLU → MaxPool)
    - Progressively increasing filter depth (32 → 64 → 128 → 256)
    - GlobalAveragePooling2D to reduce spatial dimensions
    - Dense head with Dropout for regularization
    - Softmax output for multi-class classification

Architecture Rationale:
    - BatchNormalization: Stabilizes training by normalizing layer inputs,
      allowing higher learning rates and faster convergence.
    - GlobalAveragePooling2D: Reduces overfitting compared to Flatten + Dense
      by averaging feature maps instead of creating massive weight matrices.
    - Dropout(0.5): Randomly deactivates 50% of neurons during training,
      preventing co-adaptation and improving generalization.
"""

import tensorflow as tf
from src import config


def build_cnn_model(num_classes, input_shape=(224, 224, 3)):
    """
    Build a custom CNN model from scratch.
    
    Architecture:
        Input (224x224x3)
            ↓
        Conv2D(32) → BatchNorm → ReLU → MaxPool(2x2)
            ↓
        Conv2D(64) → BatchNorm → ReLU → MaxPool(2x2)
            ↓
        Conv2D(128) → BatchNorm → ReLU → MaxPool(2x2)
            ↓
        Conv2D(256) → BatchNorm → ReLU → MaxPool(2x2)
            ↓
        GlobalAveragePooling2D
            ↓
        Dense(256) → ReLU → Dropout(0.5)
            ↓
        Dense(num_classes) → Softmax
    
    Args:
        num_classes (int): Number of vehicle categories to classify
        input_shape (tuple): Input image dimensions (H, W, C)
    
    Returns:
        tf.keras.Model: Compiled CNN model ready for training
    """
    model = tf.keras.Sequential([
        # === Block 1 ===
        # First convolutional layer: Detects low-level features
        # (edges, corners, color gradients)
        tf.keras.layers.Conv2D(
            32, (3, 3), padding='same', 
            input_shape=input_shape,
            name='conv1'
        ),
        tf.keras.layers.BatchNormalization(name='bn1'),
        tf.keras.layers.Activation('relu', name='relu1'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool1'),
        
        # === Block 2 ===
        # Second conv layer: Combines low-level features into
        # mid-level patterns (shapes, textures, parts)
        tf.keras.layers.Conv2D(
            64, (3, 3), padding='same', name='conv2'
        ),
        tf.keras.layers.BatchNormalization(name='bn2'),
        tf.keras.layers.Activation('relu', name='relu2'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool2'),
        
        # === Block 3 ===
        # Third conv layer: Captures higher-level structures
        # (vehicle outlines, wheel patterns, windows)
        tf.keras.layers.Conv2D(
            128, (3, 3), padding='same', name='conv3'
        ),
        tf.keras.layers.BatchNormalization(name='bn3'),
        tf.keras.layers.Activation('relu', name='relu3'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool3'),
        
        # === Block 4 ===
        # Fourth conv layer: Learns abstract, class-discriminative
        # features (vehicle type-specific patterns)
        tf.keras.layers.Conv2D(
            256, (3, 3), padding='same', name='conv4'
        ),
        tf.keras.layers.BatchNormalization(name='bn4'),
        tf.keras.layers.Activation('relu', name='relu4'),
        tf.keras.layers.MaxPooling2D((2, 2), name='pool4'),
        
        # === Classification Head ===
        # GlobalAveragePooling: Averages each feature map to a single value
        # Reduces parameters dramatically vs Flatten
        tf.keras.layers.GlobalAveragePooling2D(name='gap'),
        
        # Fully connected layer for high-level reasoning
        tf.keras.layers.Dense(256, activation='relu', name='fc1'),
        
        # Dropout: Prevents overfitting by randomly dropping connections
        tf.keras.layers.Dropout(0.5, name='dropout'),
        
        # Output layer: One neuron per class with softmax activation
        # Softmax converts raw scores to probability distribution
        tf.keras.layers.Dense(num_classes, activation='softmax', name='output'),
        
    ], name="VehicleClassifier_CNN")
    
    # Compile the model
    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.CNN_LEARNING_RATE
        ),
        loss='categorical_crossentropy',   # Multi-class classification loss
        metrics=['accuracy'],               # Track accuracy during training
    )
    
    return model


def get_model_summary(model):
    """
    Print and return a formatted model summary.
    
    Args:
        model: Keras model instance
    
    Returns:
        str: Model summary as string
    """
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    summary_str = "\n".join(summary_lines)
    return summary_str
