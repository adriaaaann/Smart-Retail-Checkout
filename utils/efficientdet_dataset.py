from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
import numpy as np


class EfficientDetFruitDataset(Dataset):
    def __init__(self, images_dir, labels_dir, image_size=416):
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.image_size = image_size

        self.image_files = sorted(
            [p for p in self.images_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
        )

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        image_path = self.image_files[idx]
        label_path = self.labels_dir / f"{image_path.stem}.txt"

        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.image_size, self.image_size))
        image_np = np.array(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_np).permute(2, 0, 1)

        boxes = []
        labels = []

        if label_path.exists():
            lines = label_path.read_text(encoding="utf-8").strip().splitlines()

            for line in lines:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue

                cls_id = int(parts[0])
                x_center = float(parts[1])
                y_center = float(parts[2])
                width = float(parts[3])
                height = float(parts[4])

                x1 = (x_center - width / 2.0) * self.image_size
                y1 = (y_center - height / 2.0) * self.image_size
                x2 = (x_center + width / 2.0) * self.image_size
                y2 = (y_center + height / 2.0) * self.image_size

                boxes.append([x1, y1, x2, y2])

                # EfficientDet foreground classes start at 1
                labels.append(cls_id + 1)

        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)

        target = {
            "bbox": boxes,
            "cls": labels,
            "img_size": torch.tensor([self.image_size, self.image_size], dtype=torch.float32),
            "img_scale": torch.tensor([1.0], dtype=torch.float32),
        }

        return image_tensor, target


def collate_fn(batch):
    images, targets = zip(*batch)
    images = torch.stack(images, dim=0)

    max_instances = max(t["bbox"].shape[0] for t in targets)

    batch_size = len(targets)

    bbox_tensor = torch.zeros((batch_size, max_instances, 4), dtype=torch.float32)
    cls_tensor = torch.zeros((batch_size, max_instances), dtype=torch.int64)
    img_size_tensor = torch.stack([t["img_size"] for t in targets], dim=0)
    img_scale_tensor = torch.stack([t["img_scale"] for t in targets], dim=0)

    for i, t in enumerate(targets):
        n = t["bbox"].shape[0]
        if n > 0:
            bbox_tensor[i, :n] = t["bbox"]
            cls_tensor[i, :n] = t["cls"]

    target_dict = {
        "bbox": bbox_tensor,
        "cls": cls_tensor,
        "img_size": img_size_tensor,
        "img_scale": img_scale_tensor,
    }

    return images, target_dict