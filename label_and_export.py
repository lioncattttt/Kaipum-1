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
import argparse
import zipfile
from pathlib import Path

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


def find_source_root(explicit_path: Path | None = None) -> Path:
    """Find the Wolffia dataset root, checking common locations."""
    if explicit_path and explicit_path.exists():
        return explicit_path

    # Common Kaggle cache locations
    candidates = [
        Path.home() / ".cache" / "kagglehub" / "datasets" / "kanlnwza" / "wolffia-color" / "versions" / "1" / "Kaipum",
        Path(os.environ.get("KAGGLE_DATA_DIR", "")) / "kanlnwza" / "wolffia-color" / "versions" / "1" / "Kaipum",
        Path("D:/Kaipum"),  # Local fallback
        Path("C:/Kaipum"),
        Path("./data/Kaipum"),
    ]

    # Only check day folders that are actually used in CLASSES
    required_days = {day for _, days in CLASSES.values() for day in days}

    for c in candidates:
        if c.exists() and all((c / day).exists() for day in required_days):
            print(f"Found dataset at: {c}")
            return c

    raise FileNotFoundError(
        "Could not find Wolffia dataset. Please specify --source-root or ensure "
        "the Kaggle dataset is downloaded (run `python Data.py` first)."
    )


def collect_images(source_root: Path):
    """Collect image paths grouped by class id."""
    class_images = {cid: [] for cid in CLASSES}
    missing_days = []

    for cid, (_, day_folders) in CLASSES.items():
        for day in day_folders:
            day_dir = source_root / day
            if not day_dir.exists():
                missing_days.append(day)
                continue
            for img in sorted(day_dir.iterdir()):
                if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"):
                    class_images[cid].append(img)

    if missing_days:
        print(f"Warning: Missing day folders (skipped): {missing_days}")

    return class_images


def create_yolo_label(class_id: int, output_dir: Path, image_name: str):
    """Write a YOLO .txt label file for a full-image bounding box."""
    label_name = Path(image_name).stem + ".txt"
    label_path = output_dir / label_name
    label_path.parent.mkdir(parents=True, exist_ok=True)
    with open(label_path, "w") as f:
        f.write(f"{class_id} {YOLO_FULL_BOX}\n")


def export_dataset(class_images, output_root: Path, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """Split and export images + labels in YOLO format ready for Roboflow."""
    random.seed(seed)

    # Create output directory structure
    for split in ("train", "val", "test"):
        (output_root / split / "images").mkdir(parents=True, exist_ok=True)
        (output_root / split / "labels").mkdir(parents=True, exist_ok=True)

    all_entries = []  # (source_path, class_id, class_name)

    for cid, (cname, _) in CLASSES.items():
        for img_path in class_images[cid]:
            all_entries.append((img_path, cid, cname))

    if not all_entries:
        raise ValueError("No images found! Check your source dataset path and day folders.")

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
            dst_img = output_root / split / "images" / src_path.name
            shutil.copy2(src_path, dst_img)
            create_yolo_label(class_id, output_root / split / "labels", src_path.name)
        print(f"  {split}: {len(entries)} images")

    # Write dataset.yaml with RELATIVE paths (works in Colab)
    yaml_path = output_root / "dataset.yaml"
    with open(yaml_path, "w") as f:
        f.write(f"path: .\n")  # Relative path - works anywhere
        f.write(f"train: train/images\n")
        f.write(f"val: val/images\n")
        f.write(f"test: test/images\n\n")
        f.write(f"nc: {len(CLASSES)}\n")
        f.write(f"names:\n")
        for cid in sorted(CLASSES):
            f.write(f"  {cid}: '{CLASSES[cid][0]}'\n")

    print(f"\nDataset exported to: {output_root}")
    print(f"dataset.yaml written to: {yaml_path}")
    return output_root


def create_roboflow_zip(output_root: Path, zip_path: Path | None = None):
    """Zip the export for easy Roboflow upload."""
    if zip_path is None:
        zip_path = output_root.parent / f"{output_root.name}_roboflow.zip"

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for root, _, files in os.walk(output_root):
            for file in files:
                full = Path(root) / file
                # Archive with 'roboflow_export/' prefix for Roboflow compatibility
                arc = Path(output_root.name) / full.relative_to(output_root)
                zf.write(full, arc)
    print(f"Zip created: {zip_path}")
    return zip_path


def main():
    parser = argparse.ArgumentParser(description="Export Wolffia dataset to YOLO/ROBOFLOW format")
    parser.add_argument("--source-root", type=Path, help="Path to Kaipum dataset root (with Day1-Day12 folders)")
    parser.add_argument("--output-root", type=Path, default=Path("D:/Kaipum/roboflow_export"), help="Output directory")
    parser.add_argument("--zip-path", type=Path, help="Custom zip output path")
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Validate split ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 1e-6:
        print(f"ERROR: Split ratios must sum to 1.0 (got {total_ratio:.3f})")
        return 1

    print("Finding dataset...")
    source_root = find_source_root(args.source_root)

    print("Collecting images by class...")
    class_images = collect_images(source_root)
    for cid in sorted(CLASSES):
        print(f"  Class {cid} ({CLASSES[cid][0]}): {len(class_images[cid])} images")

    total = sum(len(v) for v in class_images.values())
    if total == 0:
        print("ERROR: No images collected. Check your dataset path.")
        return 1
    print(f"\nTotal images to label: {total}")

    print("\nExporting dataset (YOLO format)...")
    export_root = export_dataset(
        class_images,
        args.output_root,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        seed=args.seed,
    )

    print("\nCreating zip for Roboflow upload...")
    zip_path = create_roboflow_zip(export_root, args.zip_path)

    print("\nDone! Next steps:")
    print(f"1. Go to app.roboflow.com and create a new dataset")
    print(f"2. Upload the zip: {zip_path}")
    print(f"   Or upload the folder: {export_root}")
    print(f"3. Classes: {[CLASSES[c][0] for c in sorted(CLASSES)]}")
    print(f"4. For Colab: upload the zip to Google Drive, then run the notebook")
    return 0


if __name__ == "__main__":
    exit(main())