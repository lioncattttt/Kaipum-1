"""
Streamlit app for Wolffia Growth Stage Classification using YOLOv8.
Run with: streamlit run app.py
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import tempfile
import os
from pathlib import Path
from ultralytics import YOLO

# ─── Page Config ───
st.set_page_config(
    page_title="Wolffia Growth Stage Classifier",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ───
st.markdown("""
<style>
    .main-header {
        text-align: center;
        padding: 1rem 0;
        background: linear-gradient(90deg, #2E7D32, #4CAF50);
        color: white;
        border-radius: 10px;
        margin-bottom: 2rem;
    }
    .class-card {
        background: #f5f5f5;
        padding: 1rem;
        border-radius: 8px;
        border-left: 4px solid #4CAF50;
        margin: 0.5rem 0;
    }
    .prediction-box {
        background: #e8f5e9;
        padding: 1.5rem;
        border-radius: 10px;
        border: 2px solid #4CAF50;
        text-align: center;
        margin: 1rem 0;
    }
    .confidence-bar {
        height: 20px;
        border-radius: 10px;
        background: #4CAF50;
        margin: 0.25rem 0;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border-radius: 8px;
        border: none;
        padding: 0.5rem 2rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #388E3C;
    }
</style>
""", unsafe_allow_html=True)

# ─── Class Definitions ───
CLASS_INFO = {
    0: {
        "name": "Acclimation & Initial Budding",
        "days": "Day 1–2",
        "description": "Wolffia fronds are adjusting to the environment. Small initial buds visible.",
        "color": "#81C784"
    },
    1: {
        "name": "Exponential Multiplication",
        "days": "Day 3–4",
        "description": "Rapid population growth. Fronds multiplying exponentially.",
        "color": "#66BB6A"
    },
    2: {
        "name": "Surface Coverage & Early Harvest",
        "days": "Day 6–9",
        "description": "Dense surface coverage. Optimal for early harvesting.",
        "color": "#4CAF50"
    },
    3: {
        "name": "Full Maturity & Peak Harvest",
        "days": "Day 10–12",
        "description": "Maximum biomass achieved. Peak harvest window.",
        "color": "#388E3C"
    }
}

# ─── Model Loading ───
@st.cache_resource
def load_model(model_path):
    """Load YOLOv8 model from path."""
    if os.path.exists(model_path):
        return YOLO(model_path)
    return None

def find_model():
    """Search for trained model in common locations."""
    search_paths = [
        "best.pt",
        "weights/best.pt",
        "runs/detect/train/weights/best.pt",
        "runs/detect/wolffia_yolov8n/weights/best.pt",
        "/content/wolffia_runs/wolffia_yolov8n/weights/best.pt",
    ]
    for path in search_paths:
        if os.path.exists(path):
            return path
    return None

# ─── Sidebar ───
with st.sidebar:
    st.markdown("## 🌱 Wolffia Classifier")
    st.markdown("---")
    
    # Model selection
    model_path = find_model()
    if model_path:
        st.success(f"✅ Model found: `{model_path}`")
        model = load_model(model_path)
    else:
        st.warning("⚠️ No trained model found. Place `best.pt` in the app directory.")
        model = None
        uploaded_model = st.file_uploader("Or upload your model (.pt)", type=["pt"])
        if uploaded_model:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pt") as tmp:
                tmp.write(uploaded_model.read())
                model = load_model(tmp.name)
                model_path = tmp.name
                st.success("✅ Model uploaded!")
    
    st.markdown("---")
    
    # Confidence threshold
    conf_threshold = st.slider(
        "Confidence Threshold",
        min_value=0.0, max_value=1.0, value=0.25, step=0.05
    )
    
    # IoU threshold
    iou_threshold = st.slider(
        "IoU Threshold",
        min_value=0.0, max_value=1.0, value=0.45, step=0.05
    )
    
    st.markdown("---")
    st.markdown("### 📚 Class Reference")
    for cid, info in CLASS_INFO.items():
        st.markdown(f"""
        <div class="class-card">
            <strong>Class {cid}: {info['name']}</strong><br>
            <small>{info['days']}</small><br>
            <em>{info['description']}</em>
        </div>
        """, unsafe_allow_html=True)

# ─── Main Content ───
st.markdown("""
<div class="main-header">
    <h1>🌱 Wolffia Growth Stage Classifier</h1>
    <p>YOLOv8-powered detection of 4 growth stages from cultivation images</p>
</div>
""", unsafe_allow_html=True)

if model is None:
    st.error("""
    ### No Model Loaded
    
    Please ensure you have a trained `best.pt` model file. You can:
    1. Train a model using the provided [Colab notebook](Wolffia_YOLOv8_Colab.ipynb)
    2. Place `best.pt` in the same directory as this app
    3. Or upload it using the sidebar
    """)
    st.stop()

# ─── Inference Function ───
def run_inference(image, model, conf, iou):
    """Run YOLOv8 inference on an image."""
    # Convert PIL to numpy for OpenCV
    img_array = np.array(image)
    
    # Run inference
    results = model(img_array, conf=conf, iou=iou, verbose=False)
    
    return results[0]

def draw_predictions(image, result):
    """Draw bounding boxes and labels on image."""
    img = np.array(image).copy()
    
    if result.boxes is not None and len(result.boxes) > 0:
        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        confidences = result.boxes.conf.cpu().numpy()
        
        for box, cls, conf in zip(boxes, classes, confidences):
            x1, y1, x2, y2 = map(int, box)
            info = CLASS_INFO.get(cls, {})
            label = f"{info.get('name', f'Class {cls}')} ({conf:.2f})"
            color_hex = info.get('color', '#4CAF50')
            # Convert hex to BGR
            color = tuple(int(color_hex[i:i+2], 16) for i in (1, 3, 5))[::-1]
            
            # Draw box
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
            
            # Draw label background
            (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(img, (x1, y1 - h - 10), (x1 + w, y1), color, -1)
            
            # Draw label text
            cv2.putText(img, label, (x1, y1 - 5), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    
    return img

# ─── Tabs for Different Modes ───
tab1, tab2, tab3 = st.tabs(["📸 Single Image", "📁 Batch Inference", "📹 Webcam"])

# ─── Tab 1: Single Image ───
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.markdown("### Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image...",
            type=["jpg", "jpeg", "png", "bmp", "webp"],
            key="single_upload"
        )
        
        if uploaded_file:
            image = Image.open(uploaded_file).convert("RGB")
            st.image(image, caption="Uploaded Image", use_container_width=True)
            
            if st.button("🔍 Classify", type="primary", use_container_width=True):
                with st.spinner("Running inference..."):
                    result = run_inference(image, model, conf_threshold, iou_threshold)
                    annotated = draw_predictions(image, result)
                    
                    # Store in session state for display in col2
                    st.session_state['result'] = result
                    st.session_state['annotated'] = annotated
    
    with col2:
        st.markdown("### Results")
        
        if 'result' in st.session_state:
            result = st.session_state['result']
            annotated = st.session_state['annotated']
            
            st.image(annotated, caption="Detection Result", use_container_width=True)
            
            # Show predictions
            if result.boxes is not None and len(result.boxes) > 0:
                st.markdown("### 🎯 Predictions")
                
                boxes = result.boxes.xyxy.cpu().numpy()
                classes = result.boxes.cls.cpu().numpy().astype(int)
                confidences = result.boxes.conf.cpu().numpy()
                
                for i, (box, cls, conf) in enumerate(zip(boxes, classes, confidences)):
                    info = CLASS_INFO.get(cls, {})
                    
                    st.markdown(f"""
                    <div class="prediction-box">
                        <h3>Detection #{i+1}</h3>
                        <h2>{info.get('name', f'Class {cls}')}</h2>
                        <p><strong>Days:</strong> {info.get('days', 'N/A')}</p>
                        <p><strong>Confidence:</strong> {conf:.2%}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Confidence bar
                    st.markdown(f"""
                    <div style="background: #e0e0e0; border-radius: 10px; height: 24px; overflow: hidden;">
                        <div class="confidence-bar" style="width: {conf*100}%; background: {info.get('color', '#4CAF50')};"></div>
                    </div>
                    """, unsafe_allow_html=True)
            else:
                st.info("No detections found. Try lowering the confidence threshold.")
        else:
            st.info("Upload an image and click **Classify** to see results.")

# ─── Tab 2: Batch Inference ───
with tab2:
    st.markdown("### Batch Process Multiple Images")
    uploaded_files = st.file_uploader(
        "Choose multiple images...",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        accept_multiple_files=True,
        key="batch_upload"
    )
    
    if uploaded_files:
        st.write(f"📁 **{len(uploaded_files)} images uploaded**")
        
        if st.button("🚀 Process All", type="primary"):
            progress_bar = st.progress(0)
            results_container = st.container()
            
            all_results = []
            
            for idx, uploaded_file in enumerate(uploaded_files):
                image = Image.open(uploaded_file).convert("RGB")
                result = run_inference(image, model, conf_threshold, iou_threshold)
                annotated = draw_predictions(image, result)
                
                all_results.append({
                    'filename': uploaded_file.name,
                    'image': image,
                    'annotated': annotated,
                    'result': result
                })
                
                progress_bar.progress((idx + 1) / len(uploaded_files))
            
            # Display results
            with results_container:
                for res in all_results:
                    with st.expander(f"📄 {res['filename']}", expanded=False):
                        col_a, col_b = st.columns(2)
                        with col_a:
                            st.image(res['annotated'], caption="Result", use_container_width=True)
                        with col_b:
                            if res['result'].boxes is not None and len(res['result'].boxes) > 0:
                                classes = res['result'].boxes.cls.cpu().numpy().astype(int)
                                confidences = res['result'].boxes.conf.cpu().numpy()
                                
                                for cls, conf in zip(classes, confidences):
                                    info = CLASS_INFO.get(cls, {})
                                    st.markdown(f"""
                                    - **{info.get('name', f'Class {cls}')}** — {conf:.2%}
                                    """)
                            else:
                                st.write("No detections")
            
            st.success(f"✅ Processed {len(uploaded_files)} images!")

# ─── Tab 3: Webcam ───
with tab3:
    st.markdown("### Real-time Webcam Inference")
    st.info("💡 Click 'Start Camera' to begin real-time classification. Works best in good lighting.")
    
    # Webcam input
    camera_input = st.camera_input("Webcam", key="webcam")
    
    if camera_input:
        image = Image.open(camera_input).convert("RGB")
        result = run_inference(image, model, conf_threshold, iou_threshold)
        annotated = draw_predictions(image, result)
        
        col_cam1, col_cam2 = st.columns(2)
        with col_cam1:
            st.image(annotated, caption="Live Detection", use_container_width=True)
        with col_cam2:
            if result.boxes is not None and len(result.boxes) > 0:
                classes = result.boxes.cls.cpu().numpy().astype(int)
                confidences = result.boxes.conf.cpu().numpy()
                
                for cls, conf in zip(classes, confidences):
                    info = CLASS_INFO.get(cls, {})
                    st.metric(
                        label=info.get('name', f'Class {cls}'),
                        value=f"{conf:.2%}",
                        delta=info.get('days', '')
                    )
            else:
                st.write("No Wolffia detected in frame")

# ─── Footer ───
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #666; padding: 1rem;">
    <p>🌱 <strong>Kaipum-1</strong> — Wolffia Growth Stage Classifier</p>
    <p>Built with <a href="https://github.com/ultralytics/ultralytics">YOLOv8</a> • 
       <a href="https://streamlit.io">Streamlit</a> • 
       <a href="https://www.kaggle.com/datasets/kanlnwza/wolffia-color">Kaggle Dataset</a></p>
</div>
""", unsafe_allow_html=True)