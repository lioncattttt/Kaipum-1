"""Test the Wolffia workflow end-to-end (dry run without actual files)."""

import tempfile
import shutil
from pathlib import Path
from label_and_export import CLASSES, collect_images, export_dataset, create_roboflow_zip, find_source_root


def create_mock_dataset(tmpdir: Path):
    """Create a mock dataset structure for testing."""
    source = tmpdir / "Kaipum"
    for cid, (_, days) in CLASSES.items():
        for day in days:
            day_dir = source / day
            day_dir.mkdir(parents=True)
            # Create 3 dummy images per day
            for i in range(3):
                (day_dir / f"img_{day}_{i}.jpg").write_bytes(b"fake")
    return source


def test_workflow():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        print(f"Testing in: {tmp}")

        # Create mock dataset
        source = create_mock_dataset(tmp)
        print(f"Mock dataset at: {source}")

        # Test collection
        output = tmp / "roboflow_export"
        found = find_source_root(source)
        print(f"Found source: {found}")

        class_images = collect_images(found)
        for cid in sorted(CLASSES):
            print(f"  Class {cid}: {len(class_images[cid])} images")

        # Test export
        export_root = export_dataset(class_images, output)
        print(f"Exported to: {export_root}")

        # Verify structure
        total_images = 0
        for split in ["train", "val", "test"]:
            imgs = list((export_root / split / "images").glob("*"))
            lbls = list((export_root / split / "labels").glob("*"))
            print(f"  {split}: {len(imgs)} images, {len(lbls)} labels")
            total_images += len(imgs)
            # Assert images == labels for each split
            assert len(imgs) == len(lbls), f"{split}: image/label count mismatch"

        # Verify total matches expected (33 images: 11 days * 3 images/day)
        expected_total = sum(3 for _ in range(11))  # 11 day folders used * 3 images
        assert total_images == expected_total, f"Expected {expected_total} total, got {total_images}"

        # Verify dataset.yaml
        yaml_content = (export_root / "dataset.yaml").read_text()
        print(f"\ndataset.yaml:\n{yaml_content}")
        assert "path: ." in yaml_content, "dataset.yaml should use relative paths"

        # Test zip
        zip_path = create_roboflow_zip(export_root, tmp / "test.zip")
        print(f"Zip created: {zip_path} ({zip_path.stat().st_size} bytes)")
        assert zip_path.exists() and zip_path.stat().st_size > 0, "Zip file should exist and be non-empty"

        print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_workflow()