"""
app.py — Vehicle Classification System

A professional, clean interface for vehicle classification.
Features:
    - Clean, modern design (Tech/Corporate aesthetic)
    - Real-time inference with confidence visualization
    - Responsive layout
"""

import os
import json
import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
import matplotlib.pyplot as plt

# =============================================================================
# Configuration
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
BEST_MODEL_PATH = os.path.join(MODEL_DIR, "best_overall_model.keras")
CLASS_NAMES_PATH = os.path.join(MODEL_DIR, "class_names.json")
PLOT_DIR = os.path.join(BASE_DIR, "plots")
IMG_SIZE = (224, 224)

# =============================================================================
# Page Configuration
# =============================================================================
st.set_page_config(
    page_title="Vehicle Classification System",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS for Professional UI
st.markdown("""
<style>
    /* Main Layout */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    
    /* Typography */
    h1, h2, h3 {
        font-family: 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;
        font-weight: 600;
        color: #2c3e50;
    }
    
    .main-header {
        font-size: 2.2rem;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #3498db;
        padding-bottom: 10px;
        display: inline-block;
    }
    
    .sub-header {
        font-size: 1.1rem;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    
    /* Cards */
    .card {
        background-color: white;
        border-radius: 8px;
        padding: 20px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
        margin-bottom: 20px;
        border: 1px solid #e0e0e0;
    }
    
    .prediction-title {
        color: #7f8c8d;
        font-size: 0.9rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    
    .prediction-class {
        color: #2c3e50;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
    }
    
    .confidence-score {
        font-size: 1.2rem;
        font-weight: 500;
        margin-top: 5px;
    }
    
    .high-conf { color: #27ae60; }
    .med-conf { color: #f39c12; }
    .low-conf { color: #c0392b; }
    
    /* Button Styling */
    .stButton>button {
        background-color: #3498db;
        color: white;
        border-radius: 4px;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    .stButton>button:hover {
        background-color: #2980b9;
    }

    /* Sidebar */
    .css-1d391kg {
        background-color: #f8f9fa;
    }
</style>
""", unsafe_allow_html=True)


# =============================================================================
# Load Resources
# =============================================================================
@st.cache_resource
def load_model():
    if not os.path.exists(BEST_MODEL_PATH):
        return None
    return tf.keras.models.load_model(BEST_MODEL_PATH)

@st.cache_data
def load_class_names():
    if not os.path.exists(CLASS_NAMES_PATH):
        # Fallback list if file doesn't exist yet
        return ["bus", "fire engine", "heavy truck", "jeep", "minibus",
                "racing car", "SUV", "taxi", "truck"]
    with open(CLASS_NAMES_PATH, 'r') as f:
        return json.load(f)

# =============================================================================
# Helper Functions
# =============================================================================
def preprocess_image(uploaded_file):
    image = Image.open(uploaded_file).convert('RGB')
    display_image = image.copy()
    image_resized = image.resize(IMG_SIZE)
    image_array = np.array(image_resized, dtype=np.float32) / 255.0
    image_batch = np.expand_dims(image_array, axis=0)
    return image_batch, display_image

def plot_confidence(predictions, class_names, predicted_idx):
    fig, ax = plt.subplots(figsize=(7, 3.5))
    
    # Elegant bar chart
    y_pos = np.arange(len(class_names))
    probs = predictions[0] * 100
    
    # Custom color for the predicted bar
    colors = ['#e0e0e0'] * len(class_names)
    colors[predicted_idx] = '#3498db'  # Highlight predicted class
    
    bars = ax.barh(y_pos, probs, align='center', color=colors, height=0.6)
    
    # Styling
    ax.set_yticks(y_pos)
    ax.set_yticklabels(class_names, fontsize=10, color='#2c3e50')
    ax.invert_yaxis()  # Labels read top-to-bottom
    ax.set_xlabel('Probability (%)', fontsize=9, color='#7f8c8d')
    ax.set_title('Model Confidence Distribution', fontsize=11, fontweight='600', color='#2c3e50', pad=15)
    
    # Clean up spines
    ax.spines['right'].set_visible(False)
    ax.spines['top'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.spines['bottom'].set_color('#e0e0e0')
    ax.tick_params(axis='x', colors='#7f8c8d')
    
    # Add value labels
    for i, v in enumerate(probs):
        if v > 10:  # Only show if meaningful
            ax.text(v + 1, i, f'{v:.1f}%', va='center', fontsize=9, color='#34495e')
            
    plt.tight_layout()
    return fig

# =============================================================================
# Main Application
# =============================================================================
def main():
    # Sidebar Content
    with st.sidebar:
        st.header("Project Info")
        st.markdown("**Vehicle Classification System**")
        st.caption("Deep Learning • Transfer Learning")
        
        st.markdown("---")
        
        st.subheader("Model Architecture")
        st.markdown("Powered by **MobileNetV2** (Transfer Learning) and a custom CNN.")
        
        st.subheader("Supported Classes")
        class_list = load_class_names()
        st.markdown("\n".join([f"- {c.title()}" for c in class_list]))
        
        st.markdown("---")
        st.caption("v1.0.0 | Built with Streamlit & TensorFlow")

    # Main Header
    st.markdown('<div class="main-header">Vehicle Classification System</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Automated vehicle type recognition using deep neural networks</div>', unsafe_allow_html=True)

    # Load Model
    model = load_model()
    class_names = load_class_names()

    if not model:
        st.error("Model not found. Please verify the `models/` directory or run training first.")
        st.stop()

    # Layout: Two columns
    col1, col2 = st.columns([1, 1.2], gap="large")

    with col1:
        st.markdown("### Upload Image")
        uploaded_file = st.file_uploader("", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file:
            input_batch, display_img = preprocess_image(uploaded_file)
            st.image(display_img, use_container_width=True, caption="Input Image")
            
            # Run Inference
            with st.spinner("Analyzing..."):
                preds = model.predict(input_batch, verbose=0)
                pred_idx = np.argmax(preds[0])
                pred_class = class_names[pred_idx]
                confidence = preds[0][pred_idx] * 100

    with col2:
        if uploaded_file and 'preds' in locals():
            st.markdown("### Analysis Results")
            
            # Result Card
            conf_class = "high-conf" if confidence > 85 else "med-conf" if confidence > 50 else "low-conf"
            
            st.markdown(f"""
            <div class="card">
                <div class="prediction-title">Predicted Vehicle Type</div>
                <div class="prediction-class">{pred_class.title()}</div>
                <div class="confidence-score {conf_class}">
                    Confidence: {confidence:.2f}%
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            # Charts
            st.pyplot(plot_confidence(preds, class_names, pred_idx))
            
        elif not uploaded_file:
            # Placeholder State
            st.info("Please upload an image to begin analysis.")
            st.markdown("""
            **How it works:**
            1. Upload an image of a vehicle on the left.
            2. The system analyzes features using a Convolutional Neural Network.
            3. Results appear here instantly.
            """)

    # Performance Section (Footer)
    st.markdown("---")
    st.subheader("System Performance Metrics")
    
    tab1, tab2, tab3 = st.tabs(["Training Curves", "Confusion Matrix", "Model Comparison"])
    
    with tab1:
        img_path = os.path.join(PLOT_DIR, "training_curves_mobilenetv2.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Training & Validation Accuracy/Loss")
        else:
            st.caption("Training metrics not available yet.")
            
    with tab2:
        img_path = os.path.join(PLOT_DIR, "confusion_matrix_mobilenetv2.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Confusion Matrix (MobileNetV2)")
        else:
            st.caption("Confusion matrix not available yet.")
            
    with tab3:
        img_path = os.path.join(PLOT_DIR, "model_comparison.png")
        if os.path.exists(img_path):
            st.image(img_path, caption="Performance Comparison")
        else:
            st.caption("Comparison chart not available yet.")

if __name__ == "__main__":
    main()
