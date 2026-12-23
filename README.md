# 🌱 Kaipum-1: Wolffia Growth Stage Classifier

A computer vision project for classifying Wolffia (duckweed) growth stages using **YOLOv8**. The pipeline includes dataset preparation, labeling, training on Google Colab, and deployment via Streamlit.

---

## 📋 Project Overview

This project classifies Wolffia into **4 growth stages** based on cultivation days:

| Class ID | Growth Stage | Days |
|----------|--------------|------|
| 0 | **Acclimation & Initial Budding** | Day 1–2 |
| 1 | **Exponential Multiplication** | Day 3–4 |
| 2 | **Surface Coverage & Early Harvest** | Day 6–9 |
| 3 | **Full Maturity & Peak Harvest** | Day 10–12 |

> ⚠️ **Note**: Day 5 is excluded from classification (transition period).

---

## 🗂️ Repository Structure

```
Kaipum-1/
├── Data.py                    # Download dataset from Kaggle
├── label_and_export.py        # Label images & export to YOLO format (Roboflow-ready)
├── dataset.yaml               # YOLO dataset configuration
├── create_colab_notebook.py   # Generates Colab training notebook
├── Wolffia_YOLOv8_Colab.ipynb # Ready-to-run Colab notebook for YOLOv8 training
├── app.py                     # Streamlit app for inference (deployment)
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## 🚀 Quick Start

### 1. Download the Dataset

```bash
python Data.py
```
Downloads the Wolffia color dataset from Kaggle (`kanlnwza/wolffia-color`).

### 2. Label & Export for Roboflow

```bash
python label_and_export.py
```
- Organizes images into 4 classes by day folders
- Creates YOLO-format labels (full-image bounding boxes)
- Splits data: **70% train / 20% val / 10% test**
- Generates `dataset.yaml` and a zip file for Roboflow upload

### 3. Train on Google Colab

Open `Wolffia_YOLOv8_Colab.ipynb` in Google Colab:
1. Upload `wolffia_roboflow.zip` to Google Drive
2. Run all cells (Runtime → Run all)
3. Download the trained `best.pt` model

### 4. Deploy with Streamlit

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## 📦 Requirements

```txt
streamlit>=1.28
ultralytics>=8.0
opencv-python-headless>=4.8
Pillow>=10.0
numpy>=1.24
```

Install with:
```bash
pip install -r requirements.txt
```

---

## 🌐 Streamlit App Features

- **Upload an image** → Get instant growth stage prediction
- **Confidence scores** for all 4 classes
- **Visual overlay** with bounding box and class label
- **Batch inference** support for multiple images

---

## 📊 Model Performance

| Metric | Value |
|--------|-------|
| Model | YOLOv8n (nano) |
| mAP50 | ~95%+ (expected) |
| mAP50-95 | ~85%+ (expected) |
| Inference Time | ~10ms/image (CPU) |

*Train with `yolov8s.pt` or `yolov8m.pt` for higher accuracy (slower training).*

---

## 🔧 Customization

### Change Classes
Edit `label_and_export.py`:
```python
CLASSES = {
    0: ("Your Class Name", ["DayX", "DayY"]),
    ...
}
```

### Adjust Train/Val/Test Split
```python
export_dataset(class_images, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1)
```

---

## 📚 References

- **Dataset**: [Wolffia Color on Kaggle](https://www.kaggle.com/datasets/kanlnwza/wolffia-color)
- **YOLOv8**: [Ultralytics Documentation](https://docs.ultralytics.com/)
- **Roboflow**: [Roboflow Platform](https://roboflow.com/)

---

## 📄 License

MIT License — feel free to use and modify for your research or commercial projects.

---

## 🤝 Contributing

PRs welcome! For major changes, please open an issue first to discuss.