#quick test to see if database is fit for trainiong
from pathlib import Path
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parent.parent
    data_yaml = project_root / "dataset" / "data.yaml"

    print(f"Using dataset config: {data_yaml}")

    model = YOLO("yolov8n.pt")

    model.train(
        data=str(data_yaml),
        epochs=1,
        imgsz=640,
        batch=4,
        device="cpu",
        workers=0
    )

    print("Dataset sanity training complete.")


if __name__ == "__main__":
    main()