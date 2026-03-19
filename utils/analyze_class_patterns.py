from pathlib import Path
from collections import defaultdict, Counter

project_root = Path(__file__).resolve().parent.parent
raw_root = project_root / "dataset" / "fruits_dataset"

raw_dirs = [
    raw_root / "obj (1)" / "obj",
    raw_root / "test" / "test",
]

image_exts = {".jpg", ".jpeg", ".png"}

class_examples = defaultdict(list)
class_tokens = defaultdict(Counter)

for folder in raw_dirs:
    if not folder.exists():
        print(f"Missing folder: {folder}")
        continue

    for img in folder.iterdir():
        if img.is_file() and img.suffix.lower() in image_exts:
            lbl = folder / f"{img.stem}.txt"
            if not lbl.exists():
                continue

            text = lbl.read_text(encoding="utf-8").strip()
            if not text:
                continue

            class_id = int(text.split()[0])

            parts = img.stem.lower().split("_")
            class_examples[class_id].append(img.stem)

            for p in parts:
                class_tokens[class_id][p] += 1

print("\n=== CLASS PATTERN ANALYSIS ===\n")

for cid in sorted(class_examples):
    print(f"Class {cid}")
    print("Top tokens:")
    for token, count in class_tokens[cid].most_common(10):
        print(f"  {token}: {count}")

    print("Sample filenames:")
    for example in class_examples[cid][:10]:
        print(f"  {example}")

    print("-" * 40)