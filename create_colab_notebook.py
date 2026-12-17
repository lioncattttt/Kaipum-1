"""Generate a Google Colab notebook (.ipynb) for training YOLOv8 on the Wolffia dataset."""

import json

nb = {
    "cells": [],
    "metadata": {
        "colab": {
            "name": "Wolffia YOLOv8 Training - Roboflow Export",
            "provenance": [],
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}


def md(*lines):
    nb["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in lines],
    })


def code(*lines):
    nb["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in lines],
    })


# ===== Title =====
md(
    "# 🌱 Wolffia Growth Stage Classifier — YOLOv8 on Google Colab",
    "",
    "This notebook trains a YOLOv8 model on your exported Wolffia dataset and prepares it for Roboflow.",
    "",
    "### Your 4 classes:",
    "0. **Acclimation & Initial Budding** (Day 1–2)",
    "1. **Exponential Multiplication** (Day 3–4)",
    "2. **Surface Coverage & Early Harvest** (Day 6–9)",
    "3. **Full Maturity & Peak Harvest** (Day 10–12)",
    "",
    "### Before you start:",
    "1. Upload `wolffia_roboflow.zip` (from `D:\\Kaipum\\`) to your **Google Drive**.",
    "2. Open this notebook in Google Colab.",
    "3. Run all cells (Runtime → Run all).",
)

# ===== Mount Drive =====
md("## 1. Mount Google Drive")
code(
    "from google.colab import drive",
    "drive.mount('/content/drive', force_remount=True)",
)

# ===== Install dependencies =====
md("## 2. Install Dependencies")
code(
    "!pip -q install ultralytics roboflow",
)

# ===== Locate dataset =====
md("## 3. Find and Extract the Dataset")
code(
    "import os, zipfile, shutil",
    "from pathlib import Path",
    "",
    "drive_root = Path('/content/drive/MyDrive')",
    "",
    "# Look for the zip file in common Drive locations",
    "zip_candidates = list(drive_root.rglob('wolffia_roboflow.zip'))",
    "if not zip_candidates:",
    "    raise FileNotFoundError(",
    "        'wolffia_roboflow.zip not found in Google Drive. '",
    "        'Please upload it to Drive and re-run this cell.'",
    "    )",
    "zip_path = zip_candidates[0]",
    "print(f'Found dataset zip: {zip_path}')",
    "",
    "# Extract to /content/wolffia_dataset",
    "extract_dir = Path('/content/wolffia_dataset')",
    "if extract_dir.exists():",
    "    shutil.rmtree(extract_dir)",
    "extract_dir.mkdir(parents=True, exist_ok=True)",
    "",
    "with zipfile.ZipFile(zip_path, 'r') as zf:",
    "    zf.extractall(extract_dir)",
    "",
    "# The zip may contain a 'roboflow_export' folder inside",
    "candidates = list(extract_dir.rglob('dataset.yaml'))",
    "if candidates:",
    "    data_root = candidates[0].parent",
    "else:",
    "    data_root = extract_dir",
    "",
    "print(f'Dataset root: {data_root}')",
    "print(f'Contents: {[p.name for p in data_root.iterdir()]}')",
)

# ===== Verify dataset.yaml =====
md("## 4. Verify dataset.yaml")
code(
    "print((data_root / 'dataset.yaml').read_text())",
)

# ===== Train YOLOv8 =====
md("## 5. Train YOLOv8n (nano model — fast, good for Colab)")
code(
    "from ultralytics import YOLO",
    "",
    "model = YOLO('yolov8n.pt')",  # nano model, fastest for Colab
    "",
    "results = model.train(",
    "    data=str(data_root / 'dataset.yaml'),",
    "    epochs=50,",
    "    imgsz=640,",
    "    batch=16,",
    "    name='wolffia_yolov8n',",
    "    project='/content/wolffia_runs',",
    "    verbose=True,",
    ")",
    "",
    "print('Training complete!')",
    "print(f'Best model saved at: {results.save_dir}/weights/best.pt')",
)

# ===== Validate =====
md("## 6. Validate the Trained Model")
code(
    "metrics = model.val()",
    "print(f'mAP50-95: {metrics.box.map:.4f}')",
    "print(f'mAP50: {metrics.box.map50:.4f}')",
)

# ===== Inference sample =====
md("## 7. Run Inference on a Sample Image")
code(
    "import glob",
    "from IPython.display import display, Image",
    "",
    "test_images = list((data_root / 'test' / 'images').glob('*'))",
    "if test_images:",
    "    sample = str(test_images[0])",
    "    print(f'Running inference on: {sample}')",
    "    results = model(sample)",
    "    results[0].show()",
    "    display(Image(filename=str(results[0].save_dir / Path(sample).name)))",
)

# ===== Export for Roboflow =====
md("## 8. Export Trained Model for Roboflow")
code(
    "# Export to PyTorch format (Roboflow-compatible)",
    "export_path = model.export(format='torch')",
    "print(f'Exported model: {export_path}')",
    "",
    "# Also export to ONNX if needed",
    "onnx_path = model.export(format='onnx')",
    "print(f'ONNX model: {onnx_path}')",
)

# ===== Download model =====
md("## 9. Download the Trained Model")
code(
    "from google.colab import files",
    "",
    "# Find the best.pt file",
    "runs_dir = Path('/content/wolffia_runs/wolffia_yolov8n')",
    "best_pt = runs_dir / 'weights' / 'best.pt'",
    "",
    "if best_pt.exists():",
    "    print(f'Downloading: {best_pt}')",
    "    files.download(str(best_pt))",
    "else:",
    "    print('best.pt not found. Check that training completed successfully.')",
)

# ===== Roboflow upload (optional) =====
md("## 10. (Optional) Upload to Roboflow via Python")
code(
    "# Uncomment and fill in your Roboflow API key and workspace to upload directly:",
    "#",
    "# from roboflow import Roboflow",
    "# rf = Roboflow(api_key='YOUR_ROBOFLOW_API_KEY')",
    "# workspace = rf.workspace('YOUR_WORKSPACE_NAME')",
    "# project = workspace.project('wolffia-growth-stages')",
    "# project.upload(folder=str(data_root))",
    "# print('Uploaded to Roboflow!')",
)

# ===== End =====
md(
    "---",
    "### Notes",
    "- The dataset split is **70% train / 20% val / 10% test**.",
    "- If you want to change class names or add more images, re-run the labeling script locally (`label_and_export.py`), re-zip, re-upload to Drive, and run this notebook again.",
    "- For better accuracy, try `yolov8s.pt` (small) or `yolov8m.pt` (medium) instead of `yolov8n.pt` — but they train slower.",
)

# Write the notebook
out_path = "D:\\Kaipum\\Wolffia_YOLOv8_Colab.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1, ensure_ascii=False)

print(f"Notebook written to: {out_path}")