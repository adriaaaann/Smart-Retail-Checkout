from pathlib import Path
import yaml

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def count_images(folder: Path):
    if not folder.exists():
        return 0
    return len([f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXTENSIONS])


def count_labels(folder: Path):
    if not folder.exists():
        return 0
    return len(list(folder.glob("*.txt")))


def main():
    project_root = Path(__file__).resolve().parent.parent
    dataset_dir = project_root / "dataset"
    yaml_path = dataset_dir / "data.yaml"

    print("\nChecking dataset structure...\n")

    splits = ["train", "valid", "test"]

    for split in splits:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"

        if img_dir.exists():
            print(f"[OK] Found: {img_dir}")
        else:
            print(f"[MISSING] {img_dir}")

        if lbl_dir.exists():
            print(f"[OK] Found: {lbl_dir}")
        else:
            print(f"[MISSING] {lbl_dir}")

    print()

    if yaml_path.exists():
        print(f"[OK] Found: {yaml_path}")
        with open(yaml_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        print("\nDataset YAML contents:")
        print(data)

    else:
        print(f"[MISSING] {yaml_path}")

    print("\nFile counts:\n")

    for split in splits:
        img_dir = dataset_dir / split / "images"
        lbl_dir = dataset_dir / split / "labels"

        img_count = count_images(img_dir)
        lbl_count = count_labels(lbl_dir)

        print(f"{split}: {img_count} images, {lbl_count} labels")

        if img_count != lbl_count:
            print(f"⚠ WARNING: mismatch in {split} images vs labels")

    print("\nDataset check complete.\n")


if __name__ == "__main__":
    main()