from pathlib import Path
import cv2
import yaml
from ultralytics import YOLO


def main():
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "retail_detector.pt"
    data_yaml = project_root / "dataset" / "data.yaml"

    # Load model
    model = YOLO(str(model_path))

    # Load correct class names from data.yaml
    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    model.model.names = data["names"]

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Live detection started. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        results = model.predict(
            source=frame,
            conf=0.5,
            imgsz=416,
            device="cpu",
            verbose=False
        )

        annotated_frame = results[0].plot()
        cv2.imshow("Smart Retail Live Detection", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()