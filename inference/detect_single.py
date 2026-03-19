from pathlib import Path
from ultralytics import YOLO
import yaml


def load_model():
    project_root = Path(__file__).resolve().parent.parent
    model_path = project_root / "models" / "retail_detector.pt"
    data_yaml = project_root / "dataset" / "data.yaml"

    model = YOLO(str(model_path))

    with open(data_yaml, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    model.model.names = data["names"]
    return model


def detect_image(image_path, conf=0.5):
    model = load_model()

    results = model.predict(
        source=str(image_path),
        conf=conf,
        imgsz=416,
        device="cpu",
        verbose=False
    )

    detections = []

    if results and results[0].boxes is not None:
        boxes = results[0].boxes
        for i in range(len(boxes)):
            class_id = int(boxes.cls[i].item())
            confidence = float(boxes.conf[i].item())
            class_name = model.model.names[class_id]

            detections.append({
                "class_id": class_id,
                "detected_class": class_name,
                "confidence": confidence
            })

    return detections, results