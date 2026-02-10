# 🚗 Vehicle Type Classification System using CNN & Transfer Learning

A professional deep learning project that classifies vehicle images into **Car, Motorcycle, Truck, and Bus** categories using two approaches: a custom CNN built from scratch and a fine-tuned MobileNetV2 transfer learning model. Deployed via an interactive Streamlit web application.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.12+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

---

## 📁 Project Structure

```
Vehicle Object Classification System/
├── data/                        # Dataset (auto-downloaded from Kaggle)
├── models/                      # Saved trained models
│   ├── cnn_scratch_best.keras
│   ├── mobilenetv2_best.keras
│   ├── best_overall_model.keras
│   ├── class_names.json
│   └── training_history.json
├── plots/                       # Generated evaluation plots
│   ├── confusion_matrix_cnn.png
│   ├── confusion_matrix_mobilenetv2.png
│   ├── training_curves_cnn.png
│   ├── training_curves_mobilenetv2.png
│   └── model_comparison.png
├── src/
│   ├── __init__.py
│   ├── config.py                # Central configuration & hyperparameters
│   ├── dataset.py               # Data loading, preprocessing, augmentation
│   ├── cnn_model.py             # Custom CNN architecture
│   ├── transfer_model.py        # MobileNetV2 transfer learning model
│   ├── train.py                 # Training pipeline
│   └── evaluate.py              # Metrics, plots, confusion matrices
├── app.py                       # Streamlit deployment application
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🧠 CNN Architecture (From Scratch)

The custom CNN follows a classic deep learning pattern with progressively increasing filter depth:

```
Input (224×224×3)
    ↓
Conv2D(32, 3×3) → BatchNorm → ReLU → MaxPool(2×2)      # Low-level features (edges, corners)
    ↓
Conv2D(64, 3×3) → BatchNorm → ReLU → MaxPool(2×2)      # Mid-level patterns (shapes, textures)
    ↓
Conv2D(128, 3×3) → BatchNorm → ReLU → MaxPool(2×2)     # High-level structures (vehicle parts)
    ↓
Conv2D(256, 3×3) → BatchNorm → ReLU → MaxPool(2×2)     # Abstract features (type-specific)
    ↓
GlobalAveragePooling2D                                    # Spatial dimension reduction
    ↓
Dense(256) → ReLU → Dropout(0.5)                         # Classification with regularization
    ↓
Dense(4, softmax)                                         # Output probabilities
```

**Key design choices:**
- **BatchNormalization**: Stabilizes training, enables higher learning rates
- **GlobalAveragePooling2D**: Dramatically reduces parameters vs Flatten (prevents overfitting)
- **Dropout(0.5)**: Randomly deactivates neurons to prevent co-adaptation

---

## 🚀 Transfer Learning Concept

### What is Transfer Learning?

Transfer learning leverages knowledge from a model trained on a **large, general-purpose dataset** (ImageNet — 14M images, 1000 classes) and applies it to a **smaller, domain-specific task** (vehicle classification — 4 classes).

### Why MobileNetV2?

| Feature | Benefit |
|---------|---------|
| Pretrained on ImageNet | Already knows edges, shapes, textures, objects |
| 3.4M parameters | Lightweight, fast inference |
| Inverted residual blocks | Efficient feature extraction |
| Linear bottlenecks | Preserves information across layers |

### Two-Phase Training Strategy

**Phase 1 — Feature Extraction (Frozen Base):**
- Freeze all 155 MobileNetV2 layers
- Train only the custom classification head
- Standard learning rate (1e-3)
- The pretrained convolutional layers act as a fixed feature extractor

**Phase 2 — Fine-Tuning (Partially Unfrozen):**
- Unfreeze the top 30 layers of MobileNetV2
- Re-train with very low learning rate (1e-5)
- Lower layers (generic features) stay frozen
- Upper layers adapt to vehicle-specific patterns

---

## 📊 Why Transfer Learning Performs Better

| Factor | CNN from Scratch | MobileNetV2 (Transfer) |
|--------|-----------------|----------------------|
| **Training data needed** | Needs large datasets | Works with small datasets |
| **Feature quality** | Learns from scratch | Starts with rich ImageNet features |
| **Training time** | Long convergence | Fast convergence |
| **Overfitting risk** | High (limited data) | Low (pretrained regularization) |
| **Final accuracy** | Good | Significantly better |

The key insight: **ImageNet features transfer well** because low-level visual features (edges, textures, shapes) are universal across visual domains. The model only needs to learn the final classification mapping.

---

## 🛠️ Setup & Installation

### Prerequisites
- Python 3.9+
- pip package manager
- Kaggle account (for dataset download)

### Step 1: Clone & Install

```bash
# Navigate to project directory
cd "Vehicle Object Classification System"

# Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Configure Kaggle API

```bash
# Option 1: Environment variables
set KAGGLE_USERNAME=your_username
set KAGGLE_KEY=your_api_key

# Option 2: Place kaggle.json in ~/.kaggle/
```

### Step 3: Train Models

```bash
python -m src.train
```

This will:
1. Download the vehicle dataset from Kaggle
2. Train CNN from scratch (25 epochs)
3. Train MobileNetV2 with transfer learning (15 + 10 epochs)
4. Compare models and save the best
5. Generate all evaluation plots

### Step 4: Launch the App

```bash
streamlit run app.py
```

---

## 📈 Evaluation Metrics

Both models are evaluated on:

| Metric | Description |
|--------|-------------|
| **Accuracy** | Overall correct predictions / total predictions |
| **Precision** | True Positives / (True Positives + False Positives) per class |
| **Recall** | True Positives / (True Positives + False Negatives) per class |
| **F1-Score** | Harmonic mean of Precision and Recall |
| **Confusion Matrix** | Visual breakdown of predictions vs true labels |

Generated plots (saved in `plots/`):
- Training vs Validation Accuracy curves
- Training vs Validation Loss curves
- Confusion matrices for both models
- Side-by-side model comparison bar chart

---

## 🌍 Real-World Applications

| Application | Description |
|-------------|-------------|
| **🚦 Traffic Monitoring** | Classify vehicle types at intersections for traffic flow analysis |
| **🛣️ Toll Collection** | Automatic toll pricing based on vehicle type (truck > car) |
| **🅿️ Smart Parking** | Allocate parking spaces based on vehicle size |
| **🚗 Autonomous Driving** | Identify surrounding vehicles for decision-making |
| **📊 Urban Planning** | Analyze vehicle composition on roads for infrastructure planning |
| **🔒 Security & Surveillance** | Identify suspicious vehicles in restricted areas |
| **🏭 Fleet Management** | Track and categorize vehicles in commercial fleets |

---

## 💼 Resume-Ready Project Description

> **Vehicle Type Classification System** — Built an end-to-end deep learning image classification system that identifies 4 vehicle categories (Car, Motorcycle, Truck, Bus) from images. Implemented a custom 4-layer CNN from scratch and a MobileNetV2 transfer learning model with two-phase fine-tuning strategy. Achieved significant accuracy improvement with transfer learning over the custom CNN. Applied comprehensive data augmentation (flip, rotation, zoom, contrast) and preprocessing pipeline. Generated detailed evaluation metrics including precision, recall, confusion matrices, and training curve visualizations. Deployed the model as an interactive web application using Streamlit with real-time prediction and confidence visualization.
>
> **Technologies:** Python, TensorFlow/Keras, MobileNetV2, Streamlit, NumPy, Matplotlib, Seaborn, scikit-learn

---

## 📝 Data Augmentation Techniques

| Technique | Purpose |
|-----------|---------|
| **Random Horizontal Flip** | Handles left/right vehicle orientations |
| **Random Rotation (±15%)** | Accounts for tilted camera angles |
| **Random Zoom (±15%)** | Simulates varying distances from camera |
| **Random Contrast (±20%)** | Handles different lighting conditions |

---

## 📜 License

This project is open-source and available under the [MIT License](LICENSE).

---

## 🙏 Acknowledgments

- **Dataset**: Vehicle Classification Dataset from Kaggle
- **Pretrained Model**: MobileNetV2 (Google) — trained on ImageNet
- **Framework**: TensorFlow/Keras by Google
- **Deployment**: Streamlit
