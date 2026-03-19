from pathlib import Path
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_yaml = project_root / "dataset" / "data.yaml"

    print("Starting fast practical YOLOv8 training...")

    model = YOLO("C:/Users/adria/runs/detect/train2/weights/best.pt")
    model.train(
        data=str(data_yaml),
        epochs=8,
        imgsz=416,
        batch=8,
        device="cpu",
        workers=2,

        # augmentation
        degrees=8,
        translate=0.1,
        scale=0.2,
        fliplr=0.5,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,

        patience=5,
        pretrained=True,
        optimizer="auto",
        verbose=True
    )

    print("Fast YOLOv8 training complete.")


if __name__ == "__main__":
    main()