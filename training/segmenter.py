"""Mask R-CNN instance segmentation on a YOLO-seg formatted folder.

Only the ``train`` split folder is used; it is randomly split into
training and validation subsets.

YOLO-seg layout expected under DATA_ROOT::

    DATA_ROOT/
        images/   (.jpg / .jpeg / .png)
        labels/   (.txt, one per image: "<cls> x1 y1 x2 y2 ...", normalized)

Usage:
    python segmenter.py
"""

# ---------------------------------------------------------------------------
# Hyper-parameters and configuration (edit these)
# ---------------------------------------------------------------------------
DATA_ROOT = "data/roboflow/train"   # YOLO-seg folder with images/ + labels/
NUM_CLASSES = 2                     # background + leaf (YOLO nc=1 -> +1)
VAL_RATIO = 0.15
BATCH_SIZE = 4
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4
PATIENCE = 5                        # early-stopping patience (val-loss epochs)
NUM_WORKERS = 4
SEED = 42
DEVICE = None                       # None -> auto (cuda if available)
BEST_MODEL_PATH = "maskrcnn_best.pth"
HISTORY_CSV_PATH = "training_history.csv"
HISTORY_JSON_PATH = "training_history.json"

# ---------------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------------
import csv
import json
import os
import random

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, random_split
from tqdm.auto import tqdm  # notebook-friendly: widgets in Jupyter, plain bar in terminal

import torchvision
from torchvision.models.detection import maskrcnn_resnet50_fpn
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.transforms.functional import to_tensor


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")


class YoloSegDataset(Dataset):
    """Reads YOLO-seg labels and rasterizes polygons into instance masks."""

    def __init__(self, root):
        self.img_dir = os.path.join(root, "images")
        self.lbl_dir = os.path.join(root, "labels")
        self.files = sorted(
            f for f in os.listdir(self.img_dir)
            if f.lower().endswith(IMAGE_EXTS)
        )
        if not self.files:
            raise RuntimeError(f"No images found in {self.img_dir}")

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        name = self.files[idx]
        img_path = os.path.join(self.img_dir, name)
        lbl_path = os.path.join(
            self.lbl_dir, os.path.splitext(name)[0] + ".txt")

        img = Image.open(img_path).convert("RGB")
        w, h = img.size

        boxes, labels, masks = [], [], []
        if os.path.exists(lbl_path):
            with open(lbl_path) as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 7:  # need cls + >=3 points
                        continue
                    cls = int(float(parts[0]))
                    coords = np.array(parts[1:], dtype=np.float32)
                    xs = coords[0::2] * w
                    ys = coords[1::2] * h
                    poly = np.stack([xs, ys], axis=1).astype(np.int32)

                    x_min, y_min = poly.min(axis=0)
                    x_max, y_max = poly.max(axis=0)
                    if x_max <= x_min or y_max <= y_min:
                        continue

                    mask = np.zeros((h, w), dtype=np.uint8)
                    cv2.fillPoly(mask, [poly], 1)
                    if mask.sum() == 0:
                        continue

                    boxes.append([x_min, y_min, x_max, y_max])
                    labels.append(cls + 1)  # 0 reserved for background
                    masks.append(mask)

        if boxes:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.stack(masks), dtype=torch.uint8)
        else:  # background-only image
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, h, w), dtype=torch.uint8)

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
        }
        return to_tensor(img), target


def collate_fn(batch):
    return tuple(zip(*batch))


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def build_model(num_classes):
    model = maskrcnn_resnet50_fpn(weights="DEFAULT")
    in_f = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_f, num_classes)
    in_fm = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_fm, 256, num_classes)
    return model


# ---------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------
def run_epoch(model, loader, optimizer, device, train, desc=""):
    if train:
        model.train()
    else:
        model.train()  # train mode so forward() returns losses, not preds
    total = 0.0
    n = 0
    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        bar = tqdm(loader, desc=desc, leave=False)
        for images, targets in bar:
            images = [im.to(device) for im in images]
            targets = [{k: v.to(device) for k, v in t.items()}
                       for t in targets]
            if train:
                optimizer.zero_grad()
            loss_dict = model(images, targets)
            loss = sum(loss_dict.values())
            if train:
                loss.backward()
                optimizer.step()
            total += loss.item()
            n += 1
            bar.set_postfix(loss=f"{total / n:.4f}")
    return total / max(n, 1)


def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    device = DEVICE or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device} (torchvision {torchvision.__version__})")

    full = YoloSegDataset(DATA_ROOT)
    n_val = max(1, int(len(full) * VAL_RATIO))
    n_train = len(full) - n_val
    gen = torch.Generator().manual_seed(SEED)
    train_set, val_set = random_split(full, [n_train, n_val], generator=gen)
    print(f"Train images: {len(train_set)}, val images: {len(val_set)}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, collate_fn=collate_fn)
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, collate_fn=collate_fn)

    model = build_model(NUM_CLASSES).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    history = []
    best_val = float("inf")
    best_epoch = -1
    bad_epochs = 0

    pbar = tqdm(range(1, NUM_EPOCHS + 1), desc="Epochs")
    for epoch in pbar:
        train_loss = run_epoch(model, train_loader, optimizer, device,
                               True, desc=f"Epoch {epoch} [train]")
        val_loss = run_epoch(model, val_loader, optimizer, device,
                             False, desc=f"Epoch {epoch} [val]")
        improved = val_loss < best_val

        if improved:
            best_val = val_loss
            best_epoch = epoch
            bad_epochs = 0
            torch.save(model.state_dict(), BEST_MODEL_PATH)
            status = f"val improved -> saved {BEST_MODEL_PATH}"
        else:
            bad_epochs += 1
            status = f"no improvement ({bad_epochs}/{PATIENCE})"

        history.append({"epoch": epoch, "train_loss": train_loss,
                        "val_loss": val_loss})
        pbar.set_postfix(train=f"{train_loss:.4f}", val=f"{val_loss:.4f}",
                         best=f"{best_val:.4f}")
        pbar.write(f"Epoch {epoch}/{NUM_EPOCHS} "
                   f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                   f"{status}")

        if bad_epochs >= PATIENCE:
            pbar.write(f"Early stopping after epoch {epoch} "
                       f"(patience={PATIENCE}).")
            break

    # Report + save history
    print("\nEpoch-by-epoch metrics:")
    print(f"{'epoch':>5} {'train_loss':>12} {'val_loss':>10}  best")
    for row in history:
        mark = " <-- best" if row["epoch"] == best_epoch else ""
        print(f"{row['epoch']:>5} {row['train_loss']:>12.4f} "
              f"{row['val_loss']:>10.4f}{mark}")
    print(f"\nBest val_loss={best_val:.4f} at epoch {best_epoch} "
          f"-> {BEST_MODEL_PATH}")

    with open(HISTORY_JSON_PATH, "w") as f:
        json.dump(history, f, indent=2)
    with open(HISTORY_CSV_PATH, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss",
                                               "val_loss"])
        writer.writeheader()
        writer.writerows(history)
    print(f"Saved history to {HISTORY_CSV_PATH} and {HISTORY_JSON_PATH}")


if __name__ == "__main__":
    main()
