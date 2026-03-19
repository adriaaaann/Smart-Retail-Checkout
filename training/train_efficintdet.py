import sys
from pathlib import Path

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

import json
import csv
import time

import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW

from effdet import get_efficientdet_config, EfficientDet, DetBenchTrain
from effdet.efficientdet import HeadNet

from utils.efficientdet_dataset import EfficientDetFruitDataset, collate_fn


def save_history_csv(history, csv_path):
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss"])
        for i, (train_loss, val_loss) in enumerate(zip(history["train_loss"], history["val_loss"]), start=1):
            writer.writerow([i, train_loss, val_loss])


def main():
    train_images = project_root / "dataset" / "train" / "images"
    train_labels = project_root / "dataset" / "train" / "labels"

    valid_images = project_root / "dataset" / "valid" / "images"
    valid_labels = project_root / "dataset" / "valid" / "labels"

    models_dir = project_root / "models"
    logs_dir = project_root / "logs"
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    model_out = models_dir / "efficientdet_d0_best_8epochs.pth"
    history_json = logs_dir / "efficientdet_d0_history_8epochs.json"
    history_csv = logs_dir / "efficientdet_d0_history_8epochs.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    num_classes = 14
    image_size = 416
    batch_size = 2
    epochs = 8
    learning_rate = 1e-4
    weight_decay = 1e-4

    print("Creating datasets...")
    train_dataset = EfficientDetFruitDataset(train_images, train_labels, image_size=image_size)
    valid_dataset = EfficientDetFruitDataset(valid_images, valid_labels, image_size=image_size)

    print(f"Train samples: {len(train_dataset)}")
    print(f"Valid samples: {len(valid_dataset)}")

    print("Creating dataloaders...")
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn
    )

    valid_loader = DataLoader(
        valid_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn
    )

    print("Building EfficientDet model...")
    config = get_efficientdet_config("tf_efficientdet_d0")
    config.num_classes = num_classes
    config.image_size = (image_size, image_size)

    net = EfficientDet(config, pretrained_backbone=True)
    net.class_net = HeadNet(config, num_outputs=num_classes)

    model = DetBenchTrain(net, config)
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    best_val_loss = float("inf")
    history = {
        "train_loss": [],
        "val_loss": []
    }

    print("Starting EfficientDet-D0 training for 8 epochs...")

    for epoch in range(epochs):
        epoch_start = time.time()

        model.train()
        train_loss_total = 0.0

        for batch_idx, (images, targets) in enumerate(train_loader):
            images = images.to(device)
            targets = {k: v.to(device) for k, v in targets.items()}

            optimizer.zero_grad()
            output = model(images, targets)
            loss = output["loss"]
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()

            if (batch_idx + 1) % 50 == 0 or (batch_idx + 1) == len(train_loader):
                print(
                    f"[Epoch {epoch + 1}/{epochs}] "
                    f"Train batch {batch_idx + 1}/{len(train_loader)} "
                    f"Loss: {loss.item():.4f}"
                )

        avg_train_loss = train_loss_total / len(train_loader)
        history["train_loss"].append(avg_train_loss)

        model.eval()
        val_loss_total = 0.0

        with torch.no_grad():
            for images, targets in valid_loader:
                images = images.to(device)
                targets = {k: v.to(device) for k, v in targets.items()}

                output = model(images, targets)
                loss = output["loss"]
                val_loss_total += loss.item()

        avg_val_loss = val_loss_total / len(valid_loader)
        history["val_loss"].append(avg_val_loss)

        epoch_time = time.time() - epoch_start

        print("=" * 60)
        print(
            f"Epoch {epoch + 1}/{epochs} completed in {epoch_time:.1f}s | "
            f"Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}"
        )
        print("=" * 60)

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), model_out)
            print(f"Saved best model to: {model_out}")

        with open(history_json, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        save_history_csv(history, history_csv)

    print("EfficientDet 8-epoch training complete.")
    print(f"Best validation loss: {best_val_loss:.4f}")
    print(f"Best model saved at: {model_out}")


if __name__ == "__main__":
    main()