"""Generate a Google Colab notebook (.ipynb) for training YOLOv8 on the Wolffia dataset."""

import json
import argparse
from pathlib import Path

def build_notebook(output_path: Path):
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
        "1. Run `label_and_export.py` locally to create `wolffia_roboflow.zip`",
        "2. Upload `wolffia_roboflow.zip` to your **Google Drive** (any folder)",
        "3. Open this notebook in Google Colab (File → Upload notebook)",
        "4. Run all cells (Runtime → Run all).",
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
        "# Core ML deps",
        "!pip -q install ultralytics roboflow",
        "",
        "# Optional: for better training monitoring",
        "# !pip -q install wandb",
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
        "# The zip contains a folder (e.g., 'roboflow_export') with dataset.yaml inside",
        "candidates = list(extract_dir.rglob('dataset.yaml'))",
        "if not candidates:",
        "    raise FileNotFoundError('dataset.yaml not found in extracted zip')",
        "data_root = candidates[0].parent",
        "",
        "print(f'Dataset root: {data_root}')",
        "print(f'Contents: {[p.name for p in data_root.iterdir()]}')",
        "",
        "# Verify the expected structure exists",
        "for split in ['train', 'val', 'test']:",
        "    img_dir = data_root / split / 'images'",
        "    lbl_dir = data_root / split / 'labels'",
        "    print(f'{split}: {len(list(img_dir.glob(\"*\")))} images, {len(list(lbl_dir.glob(\"*\")))} labels')",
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
        "import torch",
        "",
        "# Model options (uncomment one):",
        "model = YOLO('yolov8n.pt')   # nano - fastest, ~3.2M params",
        "# model = YOLO('yolov8s.pt')   # small - better accuracy, ~11M params",
        "# model = YOLO('yolov8m.pt')   # medium - best accuracy, ~26M params",
        "",
        "# Auto-detect GPU",
        "device = 0 if torch.cuda.is_available() else 'cpu'",
        "print(f'Using device: {device}')",
        "",
        "results = model.train(",
        "    data=str(data_root / 'dataset.yaml'),",
        "    epochs=50,",
        "    imgsz=640,",
        "    batch=16,",
        "    name='wolffia_yolov8n',",
        "    project='/content/wolffia_runs',",
        "    verbose=True,",
        "    patience=10,          # early stopping",
        "    save_period=5,        # save checkpoint every 5 epochs",
        "    device=device,        # auto GPU/CPU",
        ")",
        "",
        "print('Training complete!')",
        "best_model = results.save_dir / 'weights' / 'best.pt'",
        "print(f'Best model saved at: {best_model}')",
    )

    # ===== Validate =====
    md("## 6. Validate on Validation Set")
    code(
        "metrics = model.val()",
        "print(f'mAP50-95: {metrics.box.map:.4f}')",
        "print(f'mAP50: {metrics.box.map50:.4f}')",
        "print(f'Precision: {metrics.box.mp:.4f}')",
        "print(f'Recall: {metrics.box.mr:.4f}')",
        "",
        "# Per-class metrics",
        "for i, name in model.names.items():",
        "    print(f'  Class {i} ({name}): mAP50={metrics.box.ap50[i]:.4f}')",
    )

    # ===== Inference sample =====
    md("## 7. Run Inference on Test Images")
    code(
        "from IPython.display import display, Image",
        "from pathlib import Path",
        "",
        "test_images = list((data_root / 'test' / 'images').glob('*'))",
        "if test_images:",
        "    print(f'Found {len(test_images)} test images')",
        "    for sample in test_images[:5]:  # Show first 5",
        "        print(f'Running inference on: {sample.name}')",
        "        results = model(str(sample))",
        "        # Save and display (no .show() - clutters Colab output)",
        "        save_path = results[0].save_dir / sample.name",
        "        if save_path.exists():",
        "            display(Image(filename=str(save_path)))",
        "else:",
        "    print('No test images found')",
    )

    # ===== Export for Roboflow =====
    md("## 8. Export Trained Model for Roboflow")
    code(
        "# Export to PyTorch format (Roboflow-compatible)",
        "export_path = model.export(format='torch')",
        "print(f'Exported model (torch): {export_path}')",
        "",
        "# Also export to ONNX for edge deployment",
        "onnx_path = model.export(format='onnx', imgsz=640)",
        "print(f'ONNX model: {onnx_path}')",
        "",
        "# Export to TensorRT (if on compatible GPU)",
        "# trt_path = model.export(format='engine', imgsz=640, device=0)",
    )

    # ===== Download model =====
    md("## 9. Download the Trained Model")
    code(
        "from google.colab import files",
        "from pathlib import Path",
        "",
        "# Find the best.pt file (works regardless of model name/run name)",
        "runs_dir = Path('/content/wolffia_runs')",
        "best_pts = list(runs_dir.rglob('weights/best.pt'))",
        "",
        "if best_pts:",
        "    # Use the most recent run",
        "    best_pt = max(best_pts, key=lambda p: p.stat().st_mtime)",
        "    print(f'Downloading: {best_pt}')",
        "    files.download(str(best_pt))",
        "else:",
        "    print('best.pt not found. Check that training completed successfully.')",
        "    print(f'Checked: {runs_dir}')",
        "    # List what's actually there",
        "    for w in runs_dir.rglob('weights/*'):",
        "        print(f'  {w}')",
    )

    # ===== Roboflow upload (optional) =====
    md("## 10. (Optional) Upload Model to Roboflow via Python")
    code(
        "# Uncomment and fill in your Roboflow API key and workspace to upload directly:",
        "#",
        "# from roboflow import Roboflow",
        "# rf = Roboflow(api_key='YOUR_ROBOFLOW_API_KEY')",
        "# workspace = rf.workspace('YOUR_WORKSPACE_NAME')",
        "# project = workspace.project('wolffia-growth-stages')",
        "#",
        "# # Upload the trained model weights",
        "# version = project.version(1)  # or create new version",
        "# version.deploy(model_type='yolov8', model_path=str(best_pt))",
        "# print('Model uploaded to Roboflow!')",
    )

    # ===== End =====
    md(
        "---",
        "### Notes",
        "- The dataset split is **70% train / 20% val / 10% test** (configured in `label_and_export.py`).",
        "- If you want to change class names or add more images, re-run the labeling script locally (`label_and_export.py`), re-zip, re-upload to Drive, and run this notebook again.",
        "- For better accuracy, try `yolov8s.pt` (small) or `yolov8m.pt` (medium) instead of `yolov8n.pt` — but they train slower.",
        "- Colab free tier gives ~12 hours GPU time. `yolov8n` 50 epochs takes ~10-15 min.",
        "- Enable GPU: Runtime → Change runtime type → GPU → T4.",
    )

    # Write the notebook
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=1, ensure_ascii=False)

    print(f"Notebook written to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Generate Colab notebook for Wolffia YOLOv8 training")
    parser.add_argument("--output", type=Path, default=Path("D:/Kaipum/Wolffia_YOLOv8_Colab.ipynb"),
                        help="Output notebook path")
    args = parser.parse_args()
    build_notebook(args.output)


if __name__ == "__main__":
    main()