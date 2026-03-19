from pathlib import Path
from collections import defaultdict, Counter
import re

project_root = Path(__file__).resolve().parent.parent
raw_root = project_root / "dataset" / "fruits_dataset"

# adjust these if your raw folders differ
raw_dirs = [
    raw_root / "obj (1)" / "obj",
    raw_root / "test" / "test",
]

image_exts = {".jpg", ".jpeg", ".png"}

# collect keyword counts per class id
name_counts = defaultdict(Counter)

def extract_name(stem: str) -> str:
    # Example stem: 247_2_chilli_wb_11
    parts = stem.split("_")

    # remove numeric prefixes/suffixes and wb/wob markers
    cleaned = []
    for p in parts:
        low = p.lower()
        if low.isdigit():
            continue
        if low in {"wb", "wob"}:
            continue
        if re.fullmatch(r"\d+", low):
            continue
        cleaned.append(low)

    # usually the product name is the middle semantic token(s)
    # remove obvious leading numeric ids that survived oddly
    cleaned = [c for c in cleaned if not c.isdigit()]

    # common pattern: [name]
    if cleaned:
        return "-".join(cleaned)
    return stem.lower()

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
            guessed_name = extract_name(img.stem)
            name_counts[class_id][guessed_name] += 1

print("\nRecovered class-name candidates:\n")
for class_id in sorted(name_counts):
    print(f"Class {class_id}:")
    for name, count in name_counts[class_id].most_common(10):
        print(f"  {name} -> {count}")
    print()