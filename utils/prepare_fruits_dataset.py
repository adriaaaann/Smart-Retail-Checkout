from pathlib import Path
import shutil
import random

random.seed(42)

project_root = Path(__file__).resolve().parent.parent
dataset_dir = project_root / "dataset"
raw_root = dataset_dir / "fruits_dataset"

source_trainval = raw_root / "obj (1)" / "obj"
source_test = raw_root / "test" / "test"

target_train_images = dataset_dir / "train" / "images"
target_train_labels = dataset_dir / "train" / "labels"
target_valid_images = dataset_dir / "valid" / "images"
target_valid_labels = dataset_dir / "valid" / "labels"
target_test_images = dataset_dir / "test" / "images"
target_test_labels = dataset_dir / "test" / "labels"

for folder in [
    target_train_images, target_train_labels,
    target_valid_images, target_valid_labels,
    target_test_images, target_test_labels
]:
    folder.mkdir(parents=True, exist_ok=True)

image_exts = {".jpg", ".jpeg", ".png"}

def collect_pairs(folder: Path):
    pairs = []
    for img in folder.iterdir():
        if img.is_file() and img.suffix.lower() in image_exts:
            lbl = folder / f"{img.stem}.txt"
            if lbl.exists():
                pairs.append((img, lbl))
    return pairs

# collect train/valid source pairs
trainval_pairs = collect_pairs(source_trainval)
random.shuffle(trainval_pairs)

n = len(trainval_pairs)
n_train = int(n * 0.8)
train_pairs = trainval_pairs[:n_train]
valid_pairs = trainval_pairs[n_train:]

# collect test pairs
test_pairs = collect_pairs(source_test)

def copy_pairs(pairs, images_dir: Path, labels_dir: Path, split_name: str):
    for img, lbl in pairs:
        shutil.copy2(img, images_dir / img.name)
        shutil.copy2(lbl, labels_dir / lbl.name)
    print(f"{split_name}: copied {len(pairs)} image-label pairs")

copy_pairs(train_pairs, target_train_images, target_train_labels, "train")
copy_pairs(valid_pairs, target_valid_images, target_valid_labels, "valid")
copy_pairs(test_pairs, target_test_images, target_test_labels, "test")

# create data.yaml
yaml_path = dataset_dir / "data.yaml"
yaml_text = """train: train/images
val: valid/images
test: test/images

nc: 14

names:
  0: apple
  1: apple-bag
  2: banana
  3: banana-bag
  4: grapes
  5: grapes-bag
  6: lemon
  7: lemon-bag
  8: orange
  9: orange-bag
  10: potato
  11: potato-bag
  12: tomato
  13: tomato-bag
"""
yaml_path.write_text(yaml_text, encoding="utf-8")

print("\nDataset conversion complete.")
print(f"data.yaml created at: {yaml_path}")