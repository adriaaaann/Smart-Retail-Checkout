from pathlib import Path
from ultralytics import YOLO
import yaml


def main():
    project_root = Path(__file__).resolve().parent.parent

    test_images = project_root / "dataset" / "test" / "images"
    data_yaml = project_root / "dataset" / "data.yaml"

    model_path = r"C:\Users\adria\runs\detect\train4\weights\best.pt"
    model = YOLO(model_path)

    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    # Fix: assign names to underlying model
    model.model.names = data["names"]

    print("Loaded class names:", model.model.names)

    model.predict(
        source=str(test_images),
        imgsz=416,
        conf=0.5,
        device="cpu",
        save=True,
        verbose=True
    )

    print("Image inference complete.")


if __name__ == "__main__":
    main()