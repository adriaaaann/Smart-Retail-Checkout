from pathlib import Path
from ultralytics import YOLO

# IMPORTANT: keep this in sync with dataset/data.yaml
CLASS_NAMES = {
    0: "banana",
    1: "banana_variant_2",
    2: "blackberries",
    3: "raspberry",
    4: "lemon",
    5: "lemon_variant_2",
    6: "grapes",
    7: "grapes_variant_2",
    8: "tomato",
    9: "tomato_variant_2",
    10: "apple",
    11: "apple_variant_2",
    12: "chilli",
    13: "chilli_variant_2",
}

def get_true_class(label_path: Path):
    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return None
    class_id = int(text.split()[0])
    return class_id, CLASS_NAMES.get(class_id, f"class_{class_id}")

def main():
    project_root = Path(__file__).resolve().parent.parent
    test_images = project_root / "dataset" / "test" / "images"
    test_labels = project_root / "dataset" / "test" / "labels"

    model = YOLO(r"C:\Users\adria\runs\detect\train4\weights\best.pt")

    image_files = sorted([p for p in test_images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])[:30]

    correct = 0
    total = 0

    for img_path in image_files:
        lbl_path = test_labels / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        true_info = get_true_class(lbl_path)
        if true_info is None:
            continue

        true_id, true_name = true_info

        results = model.predict(
            source=str(img_path),
            conf=0.25,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            pred_name = "NO_DETECTION"
            pred_id = None
            conf = 0.0
        else:
            top_idx = int(boxes.conf.argmax().item())
            pred_id = int(boxes.cls[top_idx].item())
            conf = float(boxes.conf[top_idx].item())
            pred_name = CLASS_NAMES.get(pred_id, f"class_{pred_id}")

        match = pred_id == true_id
        if match:
            correct += 1
        total += 1

        print(f"{img_path.name}")
        print(f"  TRUE: {true_id} -> {true_name}")
        print(f"  PRED: {pred_id} -> {pred_name} (conf={conf:.3f})")
        print(f"  MATCH: {match}\n")

    if total > 0:
        print(f"Spot-check accuracy: {correct}/{total} = {correct/total:.2%}")
    else:
        print("No samples checked.")

if __name__ == "__main__":
    main()