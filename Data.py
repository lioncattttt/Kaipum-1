"""Download Wolffia dataset from Kaggle and locate it for labeling."""

import kagglehub
from pathlib import Path
import shutil

def download_dataset() -> Path:
    """Download the Wolffia dataset from Kaggle and return the path to the Kaipum folder."""
    print("Downloading Wolffia dataset from Kaggle...")
    try:
        path = kagglehub.dataset_download("kanlnwza/wolffia-color")
    except Exception as e:
        raise RuntimeError(
            f"Kaggle download failed: {e}\n"
            "Ensure kaggle.json is at ~/.kaggle/kaggle.json (Linux/Mac) or "
            "%USERPROFILE%\\.kaggle\\kaggle.json (Windows). "
            "Get it from kaggle.com/settings/account"
        )
    dataset_root = Path(path)
    print(f"Dataset downloaded to: {dataset_root}")

    # Find the Kaipum folder (may be nested in versions/X/)
    kaipum_candidates = list(dataset_root.rglob("Kaipum"))
    if not kaipum_candidates:
        raise FileNotFoundError("Kaipum folder not found in downloaded dataset")

    # Pick the latest version if multiple exist
    def version_key(p: Path):
        parts = p.parts
        for i, part in enumerate(parts):
            if part == "versions" and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
        return 0

    kaipum_path = max(kaipum_candidates, key=version_key)
    print(f"Found Kaipum at: {kaipum_path} (version {version_key(kaipum_path)})")

    # Verify day folders exist
    day_folders = [d for d in kaipum_path.iterdir() if d.is_dir() and d.name.startswith("Day")]
    print(f"Found day folders: {sorted([d.name for d in day_folders])}")

    return kaipum_path


def copy_to_local(kaipum_path: Path, local_dir: Path = Path("D:/Kaipum/data")) -> Path:
    """Copy dataset to a local working directory for easier access."""
    local_dir.mkdir(parents=True, exist_ok=True)
    target = local_dir / "Kaipum"

    if target.exists():
        print(f"Removing existing: {target}")
        shutil.rmtree(target)

    print(f"Copying to {target}...")
    shutil.copytree(kaipum_path, target)
    print(f"Done. Local dataset at: {target}")
    return target


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Download Wolffia dataset from Kaggle")
    parser.add_argument("--copy-to", type=Path, default=Path("D:/Kaipum/data"),
                        help="Local directory to copy dataset for easy access")
    parser.add_argument("--no-copy", action="store_true", help="Skip copying to local dir")
    args = parser.parse_args()

    kaipum_path = download_dataset()

    if not args.no_copy:
        copy_to_local(kaipum_path, args.copy_to)
        print(f"\nNow run labeling with:")
        print(f"  python label_and_export.py --source-root {args.copy_to / 'Kaipum'}")
    else:
        print(f"\nNow run labeling with:")
        print(f"  python label_and_export.py --source-root {kaipum_path}")


if __name__ == "__main__":
    main()