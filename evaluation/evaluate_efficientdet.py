import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from effdet import get_efficientdet_config, EfficientDet, DetBenchPredict
from effdet.efficientdet import HeadNet

# -----------------------------
# Config
# -----------------------------
NUM_CLASSES = 14
IMAGE_SIZE = 416
IOU_THRESHOLD = 0.5
CONF_THRESHOLDS = np.linspace(0.0, 0.99, 50)
MAX_IMAGES = None  # None = full validation set, 100 = quick test

CLASS_NAMES = [
    "apple", "apple-bag", "banana", "banana-bag",
    "grapes", "grapes-bag", "lemon", "lemon-bag",
    "orange", "orange-bag", "potato", "potato-bag",
    "tomato", "tomato-bag"
]


# -----------------------------
# Utility functions
# -----------------------------
def compute_iou(box1, box2):
    xA = max(box1[0], box2[0])
    yA = max(box1[1], box2[1])
    xB = min(box1[2], box2[2])
    yB = min(box1[3], box2[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h

    box1_area = max(0, box1[2] - box1[0]) * max(0, box1[3] - box1[1])
    box2_area = max(0, box2[2] - box2[0]) * max(0, box2[3] - box2[1])

    union = box1_area + box2_area - inter_area
    if union <= 0:
        return 0.0

    return inter_area / union


def load_model(checkpoint_path, device):
    config = get_efficientdet_config("tf_efficientdet_d0")
    config.num_classes = NUM_CLASSES
    config.image_size = (IMAGE_SIZE, IMAGE_SIZE)

    net = EfficientDet(config, pretrained_backbone=False)
    net.class_net = HeadNet(config, num_outputs=NUM_CLASSES)

    model = DetBenchPredict(net)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint, strict=False)
    model.to(device)
    model.eval()

    return model


def build_gt_from_label_file(label_path):
    gt = []
    if not label_path.exists():
        return gt

    text = label_path.read_text(encoding="utf-8").strip()
    if not text:
        return gt

    lines = text.splitlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) != 5:
            continue

        cls_id = int(parts[0])
        x_center = float(parts[1])
        y_center = float(parts[2])
        width = float(parts[3])
        height = float(parts[4])

        x1 = (x_center - width / 2.0) * IMAGE_SIZE
        y1 = (y_center - height / 2.0) * IMAGE_SIZE
        x2 = (x_center + width / 2.0) * IMAGE_SIZE
        y2 = (y_center + height / 2.0) * IMAGE_SIZE

        gt.append({
            "class": cls_id,
            "box": [x1, y1, x2, y2]
        })

    return gt


def run_inference(model, image_path, device):
    with Image.open(image_path) as img:
        image = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))

    image_np = np.array(image, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_np).permute(2, 0, 1).unsqueeze(0).to(device)

    start = time.perf_counter()
    with torch.no_grad():
        outputs = model(image_tensor)
    end = time.perf_counter()

    inference_time = end - start

    detections = outputs[0].detach().cpu().numpy()

    preds = []
    for det in detections:
        x1, y1, x2, y2, score, cls_id = det[:6]

        if score <= 0:
            continue

        # Convert EfficientDet class back to original dataset class id
        cls_id = int(cls_id) - 1

        if cls_id < 0 or cls_id >= NUM_CLASSES:
            continue

        preds.append({
            "class": cls_id,
            "score": float(score),
            "box": [float(x1), float(y1), float(x2), float(y2)]
        })

    return preds, inference_time


def match_predictions_to_ground_truth(preds, gts, conf_threshold=0.25, iou_threshold=0.5):
    preds = [p for p in preds if p["score"] >= conf_threshold]
    preds = sorted(preds, key=lambda x: x["score"], reverse=True)

    matched_gt = set()
    tp = 0
    fp = 0

    y_true = []
    y_pred = []

    for pred in preds:
        best_iou = 0.0
        best_gt_idx = -1

        for gt_idx, gt in enumerate(gts):
            if gt_idx in matched_gt:
                continue
            if pred["class"] != gt["class"]:
                continue

            iou = compute_iou(pred["box"], gt["box"])
            if iou > best_iou:
                best_iou = iou
                best_gt_idx = gt_idx

        if best_gt_idx >= 0 and best_iou >= iou_threshold:
            tp += 1
            matched_gt.add(best_gt_idx)
            y_true.append(gts[best_gt_idx]["class"])
            y_pred.append(pred["class"])
        else:
            fp += 1

    fn = len(gts) - len(matched_gt)
    return tp, fp, fn, y_true, y_pred


def compute_metrics_over_thresholds(all_predictions, all_ground_truths):
    precisions = []
    recalls = []
    f1_scores = []

    for conf_thr in CONF_THRESHOLDS:
        total_tp = 0
        total_fp = 0
        total_fn = 0

        for image_id in all_ground_truths.keys():
            preds = all_predictions.get(image_id, [])
            gts = all_ground_truths.get(image_id, [])

            tp, fp, fn, _, _ = match_predictions_to_ground_truth(
                preds,
                gts,
                conf_threshold=conf_thr,
                iou_threshold=IOU_THRESHOLD
            )

            total_tp += tp
            total_fp += fp
            total_fn += fn

        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return np.array(precisions), np.array(recalls), np.array(f1_scores)


def approximate_ap(recalls, precisions):
    order = np.argsort(recalls)
    recalls = recalls[order]
    precisions = precisions[order]
    return np.trapezoid(precisions, recalls)


def save_curve(x, y, xlabel, ylabel, title, output_path):
    plt.figure(figsize=(8, 6))
    plt.plot(x, y, linewidth=2)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def save_confusion_matrix_plot(y_true, y_pred, labels, output_path, normalize=False):
    if len(y_true) == 0 or len(y_pred) == 0:
        print(f"Skipping confusion matrix for {output_path}, no matched predictions.")
        return

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(labels))),
        normalize="true" if normalize else None
    )

    fig, ax = plt.subplots(figsize=(10, 8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", xticks_rotation=90, colorbar=True)
    plt.title("EfficientDet Confusion Matrix Normalized" if normalize else "EfficientDet Confusion Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def draw_sample_predictions(image_path, preds, output_path, conf_threshold=0.25):
    with Image.open(image_path) as img:
        image = img.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))

    draw = ImageDraw.Draw(image)

    for pred in preds:
        if pred["score"] < conf_threshold:
            continue

        x1, y1, x2, y2 = pred["box"]
        cls_name = CLASS_NAMES[pred["class"]]
        text = f"{cls_name} {pred['score']:.2f}"

        draw.rectangle([x1, y1, x2, y2], outline="red", width=2)
        draw.text((x1, max(0, y1 - 12)), text, fill="red")

    image.save(output_path)


def save_training_history_plot(history_csv_path, output_path):
    import csv

    epochs = []
    train_losses = []
    val_losses = []

    with open(history_csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs.append(int(row["epoch"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    plt.figure(figsize=(8, 6))
    plt.plot(epochs, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs, val_losses, marker="o", label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("EfficientDet Training History")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    checkpoint_path = project_root / "models" / "efficientdet_d0_best_8epochs.pth"
    valid_images_dir = project_root / "dataset" / "valid" / "images"
    valid_labels_dir = project_root / "dataset" / "valid" / "labels"
    history_csv_path = project_root / "logs" / "efficientdet_d0_history_8epochs.csv"

    output_dir = project_root / "logs" / "efficientdet_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    sample_dir = output_dir / "sample_predictions"
    sample_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Loading EfficientDet model from: {checkpoint_path}")

    model = load_model(checkpoint_path, device)

    image_files = sorted(
        [p for p in valid_images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    )

    if MAX_IMAGES is not None:
        image_files = image_files[:MAX_IMAGES]

    all_predictions = {}
    all_ground_truths = {}
    total_inference_time = 0.0

    confusion_y_true = []
    confusion_y_pred = []

    print("Running EfficientDet inference on validation set...")

    for idx, image_path in enumerate(image_files):
        label_path = valid_labels_dir / f"{image_path.stem}.txt"

        preds, inference_time = run_inference(model, image_path, device)
        gts = build_gt_from_label_file(label_path)

        total_inference_time += inference_time
        all_predictions[image_path.name] = preds
        all_ground_truths[image_path.name] = gts

        _, _, _, y_true_img, y_pred_img = match_predictions_to_ground_truth(
            preds,
            gts,
            conf_threshold=0.25,
            iou_threshold=IOU_THRESHOLD
        )
        confusion_y_true.extend(y_true_img)
        confusion_y_pred.extend(y_pred_img)

        if idx < 10:
            sample_path = sample_dir / f"{image_path.stem}_pred.jpg"
            draw_sample_predictions(image_path, preds, sample_path, conf_threshold=0.25)

        if (idx + 1) % 20 == 0 or (idx + 1) == len(image_files):
            print(f"Processed {idx + 1}/{len(image_files)} images")

    precisions, recalls, f1_scores = compute_metrics_over_thresholds(all_predictions, all_ground_truths)
    ap50 = approximate_ap(recalls, precisions)

    best_idx = int(np.argmax(f1_scores))
    best_conf = float(CONF_THRESHOLDS[best_idx])
    best_precision = float(precisions[best_idx])
    best_recall = float(recalls[best_idx])
    best_f1 = float(f1_scores[best_idx])

    avg_inference_time_ms = (total_inference_time / len(image_files)) * 1000 if image_files else 0.0
    fps = 1000.0 / avg_inference_time_ms if avg_inference_time_ms > 0 else 0.0
    model_size_mb = checkpoint_path.stat().st_size / (1024 * 1024)

    save_curve(
        recalls,
        precisions,
        xlabel="Recall",
        ylabel="Precision",
        title=f"EfficientDet Precision-Recall Curve (AP@0.5 ≈ {ap50:.3f})",
        output_path=output_dir / "efficientdet_pr_curve.png"
    )

    save_curve(
        CONF_THRESHOLDS,
        precisions,
        xlabel="Confidence",
        ylabel="Precision",
        title="EfficientDet Precision-Confidence Curve",
        output_path=output_dir / "efficientdet_precision_confidence_curve.png"
    )

    save_curve(
        CONF_THRESHOLDS,
        recalls,
        xlabel="Confidence",
        ylabel="Recall",
        title="EfficientDet Recall-Confidence Curve",
        output_path=output_dir / "efficientdet_recall_confidence_curve.png"
    )

    save_curve(
        CONF_THRESHOLDS,
        f1_scores,
        xlabel="Confidence",
        ylabel="F1",
        title=f"EfficientDet F1-Confidence Curve (best {best_f1:.3f} at {best_conf:.3f})",
        output_path=output_dir / "efficientdet_f1_confidence_curve.png"
    )

    save_confusion_matrix_plot(
        confusion_y_true,
        confusion_y_pred,
        labels=CLASS_NAMES,
        output_path=output_dir / "efficientdet_confusion_matrix.png",
        normalize=False
    )

    save_confusion_matrix_plot(
        confusion_y_true,
        confusion_y_pred,
        labels=CLASS_NAMES,
        output_path=output_dir / "efficientdet_confusion_matrix_normalized.png",
        normalize=True
    )

    if history_csv_path.exists():
        save_training_history_plot(
            history_csv_path,
            output_dir / "efficientdet_training_history.png"
        )

    metrics = {
        "model": "EfficientDet-D0",
        "weights": str(checkpoint_path),
        "num_validation_images": len(image_files),
        "iou_threshold": IOU_THRESHOLD,
        "best_confidence_threshold": best_conf,
        "precision": best_precision,
        "recall": best_recall,
        "f1_score": best_f1,
        "approx_map50": float(ap50),
        "avg_inference_time_ms": avg_inference_time_ms,
        "fps": fps,
        "model_size_mb": model_size_mb
    }

    metrics_path = output_dir / "efficientdet_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("\nEfficientDet Evaluation Summary")
    print("-" * 40)
    print(json.dumps(metrics, indent=2))
    print(f"\nSaved evaluation outputs to: {output_dir}")


if __name__ == "__main__":
    main()