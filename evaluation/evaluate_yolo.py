import sys
import json
import time
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from ultralytics import YOLO


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def main():
    yolo_weights = project_root / "models" / "retail_detector.pt"
    data_yaml = project_root / "dataset" / "data.yaml"

    output_dir = project_root / "logs"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_json = output_dir / "yolov8_eval_metrics.json"

    imgsz = 416
    conf = 0.25
    iou = 0.50
    split = "val"

    print(f"Loading YOLO model from: {yolo_weights}")
    model = YOLO(str(yolo_weights))

    print("Running YOLO validation...")
    start = time.perf_counter()

    metrics = model.val(
        data=str(data_yaml),
        imgsz=imgsz,
        conf=conf,
        iou=iou,
        split=split,
        plots=True,
        save_json=False,
        verbose=True
    )

    end = time.perf_counter()
    total_eval_time = end - start

    results_dict = metrics.results_dict

    precision = safe_float(results_dict.get("metrics/precision(B)"))
    recall = safe_float(results_dict.get("metrics/recall(B)"))
    map50 = safe_float(results_dict.get("metrics/mAP50(B)"))
    map5095 = safe_float(results_dict.get("metrics/mAP50-95(B)"))

    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None

    speed_info = getattr(metrics, "speed", {})
    preprocess_ms = safe_float(speed_info.get("preprocess")) if isinstance(speed_info, dict) else None
    inference_ms = safe_float(speed_info.get("inference")) if isinstance(speed_info, dict) else None
    postprocess_ms = safe_float(speed_info.get("postprocess")) if isinstance(speed_info, dict) else None

    model_size_mb = yolo_weights.stat().st_size / (1024 * 1024)

    summary = {
        "model": "YOLOv8",
        "weights": str(yolo_weights),
        "data": str(data_yaml),
        "split": split,
        "imgsz": imgsz,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "map50": map50,
        "map50_95": map5095,
        "speed_ms": {
            "preprocess": preprocess_ms,
            "inference": inference_ms,
            "postprocess": postprocess_ms
        },
        "total_eval_time_sec": total_eval_time,
        "model_size_mb": model_size_mb
    }

    with open(results_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nYOLO Evaluation Summary")
    print("-" * 40)
    print(json.dumps(summary, indent=2))
    print(f"\nSaved metrics to: {results_json}")


if __name__ == "__main__":
    main()