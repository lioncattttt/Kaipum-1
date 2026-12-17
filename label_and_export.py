"""
Label Wolffia images and export to Roboflow-compatible YOLO format.

Classes:
  0: Acclimation & Initial Budding (Day 1-2)
  1: Exponential Multiplication (Day 3-4)
  2: Surface Coverage & Early Harvest (Day 6-9)
  3: Full Maturity & Peak Harvest (Day 10-12)

Day 5 is not in any class range and will be skipped.
Day 10 is assigned to Class 3 (Full Maturity & Peak Harvest).
"""

import os
import shutil
import random
from pathlib import Path

# Paths
SOURCE_ROOT = Path(r"C:\Users\LENOVO\.cache\kagglehub\datasets\kanlnwza\wolffia-color\versions\1\Kaipum")
OUTPUT_ROOT = Path(r"D:\Kaipum\roboflow_export")

# Class mapping: class_id -> (name, list of day folders)
CLASSES = {
    0: ("Acclimation & Initial Budding", ["Day1", "Day2"]),
    1: ("Exponential Multiplication", ["Day3", "Day4"]),
    2: ("Surface Coverage & Early Harvest", ["Day6", "Day7", "Day8", "Day9"]),
    3: ("Full Maturity & Peak Harvest", ["Day10", "Day11", "Day12"]),
}

# Roboflow works best with YOLO format. Each image gets a full-image bounding box
# because each image depicts a single growth stage (whole-image classification).
YOLO_FULL_BOX = "0.5 0.5 1.0 1.0"  # x_center y_center width height (normalized)


def collect_images():
    """Collect image paths grouped by class id."""
    class_images = {cid: [] for cid in CLASSES}
    for cid, (_, day_folders) in CLASSES.items():
        for day in day_folders:
            day_dir = SOURCE_ROOT / day
            if not day_dir.exists():
                print(f"Warning: {day_dir} not found, skipping.")
                continue
            for img in sorted(day_dir.iterdir()):
                if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
                    class_images[cid].append(img)
    return class_images


def create_yolo_label(class_id, output_dir, image_name):
    """Write a YOLO .txt label file for a full-image bounding box."""
    label_name = Path(image_name).stem + ".txt"
    label_path = output_dir / label_name
    with open(label_path, "w") as f:
        f.write(f"{class_id} {YOLO_FULL_BOX}\n")


def export_dataset(class_images, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """Split and export images + labels in YOLO format ready for Roboflow."""
    random.seed(seed)

    # Create output directory structure
    for split in ("train", "val", "test"):
        (OUTPUT_ROOT / split / "images").mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / split / "labels").mkdir(parents=True, exist_ok=True)

    all_entries = []  # (source_path, class_id, class_name)

    for cid, (cname, _) in CLASSES.items():
        for img_path in class_images[cid]:
            all_entries.append((img_path, cid, cname))

    # Shuffle and split
    random.shuffle(all_entries)
    n = len(all_entries)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    splits = {
        "train": all_entries[:n_train],
        "val": all_entries[n_train:n_train + n_val],
        "test": all_entries[n_train + n_val:],
    }

    for split, entries in splits.items():
        for src_path, class_id, cname in entries:
            # Copy image
            dst_img = OUTPUT_ROOT / split / "images" / src_path.name
            shutil.copy2(src_path, dst_img)
            # Write YOLO label
            create_yolo_label(class_id, OUTPUT_ROOT / split / "labels", src_path.name)
        print(f"{split}: {len(entries)} images")

    # Write dataset.yaml
    yaml_path = OUTPUT_ROOT / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: {OUTPUT_ROOT}\n")
        f.write(f"train: train/images\n")
        f.write(f"val: val/images\n")
        f.write(f"test: test/images\n\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write(f"names:\n")
        for cid in sorted(CLASSES):
            f.write(f"  {cid}: '{CLASSES[cid][0]}'\n")

    print(f"\nDataset exported to: {OUTPUT_ROOT}")
    print(f"dataset.yaml written to: {yaml_path}")
    return OUTPUT_ROOT


def create_roboflow_zip(output_root):
    """Zip the export for easy Roboflow upload."""
    import zipfile
    zip_path = Path(r"D:\Kaipum\wolffia_roboflow.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(output_root):
            for file in files:
                full = Path(root) / file
                arc = full.relative_to(output_root.parent)  # keep 'roboflow_export/' prefix
                zf.write(full, arc)
    print(f"Zip created: {zip_path}")
    return zip_path


def main():
    print("Collecting images by class...")
    class_images = collect_images()
    for cid in sorted(CLASSES):
        print(f"  Class {cid} ({CLASSES[cid][0]}): {len(class_images[cid])} images")

    total = sum(len(v) for v in class_images.values())
    print(f"\nTotal images to label: {total}")

    print("\nExporting dataset (YOLO format)...")
    export_root = export_dataset(class_images)

    print("\nCreating zip for Roboflow upload...")
    zip_path = create_roboflow_zip(export_root)

    print("\nDone! Next steps:")
    print(f"1. Go to app.roboflow.com and create a new dataset")
    print(f"2. Upload the zip: {zip_path}")
    print(f"3. Or upload the folder: {export_root}")
    print(f"4. Classes: {[CLASSES[c][0] for c in sorted(CLASSES)]}")


if __name__ == "__main__":
    main()